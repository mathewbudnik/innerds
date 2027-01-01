// What every piece of the interface shares: the name of the atlas, how names are written, icons, a short way to make elements,
// the lists that stand beside the pages, what is kept in the browser, and copying to the clipboard.

export const NAME = 'Innerds'; // the one place where the name stands
// For the owner to fill in, here and nowhere else; then: node tools/build_pages.mjs. As long as one is empty, the pages do without it.
export const OWNER = 'Mathew Budnik'; // who runs the atlas: a name or a pen name
export const REPORTS = 'https://github.com/mathewbudnik/innerds/issues'; // where to write about an error: a mail address or a web address
export const MAIL = 'hello@innerds.org'; // where a message reaches the owner; forwarded by Cloudflare
export const SITE = 'https://innerds.org/'; // where the atlas lies on the web, with a slash at its end
export const HOME = new URL('../', import.meta.url).href; // the page that lists all models
export const ABOUT = new URL('../about/', import.meta.url).href;
export const LICENCES = new URL('../licences/', import.meta.url).href; // made by tools/build_release.mjs
/** What a part's "status" is called on the page. */
export const STATUS = { survives: 'Survives', reconstruction: 'Reconstruction', schematic: 'Schematic', approximate: 'Approximate', partial: 'Adjusted shape', 'false-colour': 'False color' };

/** The color of each body system (hue.css), and of the pages of its organs: eleven that nobody should mix up. The quiz and the sports have those of their fields on the home page. */
const HUES = {
  bone: 'skeletal knee', orange: 'muscular muscle', mint: 'nervous brain ear eye', sky: 'circulatory heart', royal: 'respiratory lungs', butter: 'digestive stomach liver body',
  violet: 'urinary kidney', magenta: 'endocrine pancreas', leaf: 'lymphatic lymph-node', pink: 'reproductive female female-pelvis male', tan: 'skin', cobalt: 'quiz', peach: 'sports sport',
};
const hues = new Map(Object.entries(HUES).flatMap(([hue, ids]) => ids.split(' ').map((id) => [id, hue])));
/** The first of these pages or systems that has a color says it. */
export const hueOf = (...ids) => hues.get(ids.find((id) => hues.has(id))) ?? 'butter';
/** The one there is most of; of equals the first: a group has the color of most of its parts. */
export const most = (list) => list.reduce((best, x) => (list.filter((y) => y === x).length > list.filter((y) => y === best).length ? x : best));
/** A name as it stands in the middle of a sentence; the Z of a Z line stays. */
export const lower = (name) => name.replace(/^[A-Z][a-z]/, (x) => x.toLowerCase());
/** A date as it is written on the page; the manifests hold it as 2026-12-23. */
export const day = (date) => new Date(typeof date === 'string' ? `${date}T12:00` : date).toLocaleDateString('en-US', { day: 'numeric', month: 'long', year: 'numeric' });
/** The word that the search has led to a part by, when it is only a piece of it: { id, word }. The next sheet of a part takes it; an organ opened from the body shares it. */
export const sought = { id: null, word: '' };
/** The id of a part without its side: what a pair has in common. */
export const stem = (id) => id.replace(/(^|-)(left|right)-/, '$1');

/* From Tabler Icons 3.64.0 (MIT, Paweł Kuna; vendor/tabler/LICENSE), unchanged. New ones come from there too. */
const ICON = {
  layers: '<path d="M12 4l-8 4l8 4l8 -4l-8 -4"/><path d="M4 12l8 4l8 -4"/><path d="M4 16l8 4l8 -4"/>',
  apart: '<path d="M3 12l3 3l3 -3l-3 -3l-3 3"/><path d="M15 12l3 3l3 -3l-3 -3l-3 3"/><path d="M9 6l3 3l3 -3l-3 -3l-3 3"/><path d="M9 18l3 3l3 -3l-3 -3l-3 3"/>',
  quiz: '<path d="M3 12a9 9 0 1 0 18 0a9 9 0 0 0 -18 0"/><path d="M12 16v.01"/><path d="M12 13a2 2 0 0 0 .914 -3.782a1.98 1.98 0 0 0 -2.414 .483"/>',
  home: '<path d="M5 12l-2 0l9 -9l9 9l-2 0"/><path d="M5 12v7a2 2 0 0 0 2 2h10a2 2 0 0 0 2 -2v-7"/><path d="M9 21v-6a2 2 0 0 1 2 -2h2a2 2 0 0 1 2 2v6"/>',
  search: '<path d="M3 10a7 7 0 1 0 14 0a7 7 0 1 0 -14 0"/><path d="M21 21l-6 -6"/>',
  more: '<path d="M4 12a1 1 0 1 0 2 0a1 1 0 1 0 -2 0"/><path d="M11 12a1 1 0 1 0 2 0a1 1 0 1 0 -2 0"/><path d="M18 12a1 1 0 1 0 2 0a1 1 0 1 0 -2 0"/>',
  close: '<path d="M18 6l-12 12"/><path d="M6 6l12 12"/>',
  back: '<path d="M15 6l-6 6l6 6"/>',
  into: '<path d="M9 6l6 6l-6 6"/>',
  plus: '<path d="M12 5l0 14"/><path d="M5 12l14 0"/>',
  minus: '<path d="M5 12l14 0"/>',
  body: '<path d="M10 16v5"/><path d="M14 16v5"/><path d="M9 9h6l-1 7h-4l-1 -7"/><path d="M5 11c1.333 -1.333 2.667 -2 4 -2"/><path d="M19 11c-1.333 -1.333 -2.667 -2 -4 -2"/><path d="M10 4a2 2 0 1 0 4 0a2 2 0 1 0 -4 0"/>',
  eye: '<path d="M10 12a2 2 0 1 0 4 0a2 2 0 0 0 -4 0"/><path d="M21 12c-2.4 4 -5.4 6 -9 6c-3.6 0 -6.6 -2 -9 -6c2.4 -4 5.4 -6 9 -6c3.6 0 6.6 2 9 6"/>',
  'eye-off': '<path d="M10.585 10.587a2 2 0 0 0 2.829 2.828"/><path d="M16.681 16.673a8.717 8.717 0 0 1 -4.681 1.327c-3.6 0 -6.6 -2 -9 -6c1.272 -2.12 2.712 -3.678 4.32 -4.674m2.86 -1.146a9.055 9.055 0 0 1 1.82 -.18c3.6 0 6.6 2 9 6c-.666 1.11 -1.379 2.067 -2.138 2.87"/><path d="M3 3l18 18"/>',
  tick: '<path d="M5 12l5 5l10 -10"/>',
  running: '<path d="M11.007 5a2 2 0 1 0 4 0a2 2 0 1 0 -4 0"/><path d="M4 17l5 1l.75 -1.5"/><path d="M15 21v-4l-4 -3l1 -6"/><path d="M7 12v-3l5 -1l3 3l3 1"/>',
  soccer: '<path d="M3 12a9 9 0 1 0 18 0a9 9 0 1 0 -18 0"/><path d="M12 7l4.76 3.45l-1.76 5.55h-6l-1.76 -5.55l4.76 -3.45"/><path d="M12 7v-4m3 13l2.5 3m-.74 -8.55l3.74 -1.45m-11.44 7.05l-2.56 2.95m.74 -8.55l-3.74 -1.45"/>',
  basketball: '<path d="M3 12a9 9 0 1 0 18 0a9 9 0 1 0 -18 0"/><path d="M5.65 5.65l12.7 12.7"/><path d="M5.65 18.35l12.7 -12.7"/><path d="M12 3a9 9 0 0 0 9 9"/><path d="M3 12a9 9 0 0 1 9 9"/>',
  swimming: '<path d="M14 8a2 2 0 1 0 4 0a2 2 0 1 0 -4 0"/><path d="M6 11l4 -2l3.5 3l-1.5 2"/><path d="M3 16.75a2.4 2.4 0 0 0 1 .25a2.4 2.4 0 0 0 2 -1a2.4 2.4 0 0 1 2 -1a2.4 2.4 0 0 1 2 1a2.4 2.4 0 0 0 2 1a2.4 2.4 0 0 0 2 -1a2.4 2.4 0 0 1 2 -1a2.4 2.4 0 0 1 2 1a2.4 2.4 0 0 0 2 1a2.4 2.4 0 0 0 1 -.25"/>',
  info: '<path d="M3 12a9 9 0 1 0 18 0a9 9 0 0 0 -18 0"/><path d="M12 9h.01"/><path d="M11 12h1v4h1"/>',
  share: '<path d="M3 12a3 3 0 1 0 6 0a3 3 0 1 0 -6 0"/><path d="M15 6a3 3 0 1 0 6 0a3 3 0 1 0 -6 0"/><path d="M15 18a3 3 0 1 0 6 0a3 3 0 1 0 -6 0"/><path d="M8.7 10.7l6.6 -3.4"/><path d="M8.7 13.3l6.6 3.4"/>',
  link: '<path d="M9 15l6 -6"/><path d="M11 6l.463 -.536a5 5 0 0 1 7.071 7.072l-.534 .464"/><path d="M13 18l-.397 .534a5.068 5.068 0 0 1 -7.127 0a4.972 4.972 0 0 1 0 -7.071l.524 -.463"/>',
  install: '<path d="M12.5 21h-4.5a2 2 0 0 1 -2 -2v-14a2 2 0 0 1 2 -2h8a2 2 0 0 1 2 2v7"/><path d="M11 4h2"/><path d="M12 17v.01"/><path d="M19 16v6"/><path d="M22 19l-3 3l-3 -3"/>',
  external: '<path d="M12 6h-6a2 2 0 0 0 -2 2v10a2 2 0 0 0 2 2h10a2 2 0 0 0 2 -2v-6"/><path d="M11 13l9 -9"/><path d="M15 4h5v5"/>',
  report: '<path d="M18 4a3 3 0 0 1 3 3v8a3 3 0 0 1 -3 3h-5l-5 3v-3h-2a3 3 0 0 1 -3 -3v-8a3 3 0 0 1 3 -3h12"/><path d="M12 8v3"/><path d="M12 14v.01"/>',
};
/** An icon by its name, or from markup of one's own ("<path .../>", drawn in a square of 24). */
export const icon = (name) => {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  for (const [k, v] of Object.entries({ viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', 'stroke-width': '2', 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true' })) svg.setAttribute(k, v);
  svg.innerHTML = ICON[name] ?? name; // our own static markup only
  return svg;
};

export function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) node.append(kid);
  return node;
}

/** One of the lists beside the pages (search.json, study.json, quiz.json), asked for once; after a failure, again the next time. */
const lists = new Map();
export function read(file) {
  if (!lists.has(file)) {
    const list = fetch(new URL(`../${file}`, import.meta.url)).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${r.status} for ${file}`))));
    list.catch(() => lists.delete(file));
    lists.set(file, list);
  }
  return lists.get(file);
}

/** What is kept in this browser: one entry, { hint: true, quiz: {...} }. Refused by the browser, it lasts as long as the page. */
const KEY = 'atlas.v1';
let kept = {};
let written = null; // what "kept" was read from
export const store = {
  refused: false,
  /** Looks again each time, for the atlas may be open in another tab too. To change a value, get it, change it and set it at one go. */
  get(name) {
    try {
      const text = localStorage.getItem(KEY);
      if (text !== written) [written, kept] = [text, JSON.parse(text) ?? {}];
    } catch (e) {
      store.refused = !(e instanceof SyntaxError);
    }
    return kept[name];
  },
  set(name, value) {
    store.get(name);
    kept[name] = value; // undefined takes it out
    try {
      localStorage.setItem(KEY, (written = JSON.stringify(kept)));
    } catch {
      store.refused = true;
    }
  },
};
store.get();

/** Put a text on the clipboard; true once it is there. */
export async function copy(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // Without https there is no clipboard to write to: copy it from a field, as pages did before.
    const field = el('textarea', { readonly: true, style: 'position:fixed;opacity:0' });
    field.value = text;
    const back = document.activeElement;
    document.body.append(field);
    field.select();
    const done = document.execCommand('copy');
    field.remove();
    back?.focus?.({ preventScroll: true });
    return done;
  }
}
