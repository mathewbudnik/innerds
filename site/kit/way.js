// The address and the way back. The address follows what is on show, so that a copied link shows the same again; the browser's
// back button closes what is open, one thing at a time, and leads back through the links tapped in a sheet, before it leaves the page.

/** The words of the address that say what is on show. All others (m, still, bare, az, el, in) are left as they are. */
const WORDS = ['on', 'off', 'part', 'hide', 'only', 'view', 'group', 'apart', 'quiz', 'lens', 'option', 'system', 'explode', 'sheet', 'sport', 'count', 'area', 'open'];
/** Only those words of an address, or only the others. */
export const stateIn = (params, yes) => new URLSearchParams([...params].filter(([word]) => WORDS.includes(word) === yes));

const STILL = 50; // looks, 20 ms apart, until a step that should be taken back is no longer waited for
const PAUSE = 250; // ms: browsers allow only so many changes of the address in a while

export function mountWay(atlas) {
  const { state, whole, steps, inside, signal } = atlas;
  // Over another model, the inner one has the address ("in" stands in it), and the outer one leaves it alone.
  const mine = () => !signal.aborted && new URLSearchParams(location.search).has('in') === Boolean(inside);

  const words = () => {
    const { part } = state.only ?? {};
    const now = {
      on: state.on.size === 1 && state.on.has(whole) ? null : [...state.on].join(),
      off: [...state.off].join(),
      part: state.selected ?? atlas.early(),
      hide: [...state.hidden].join(),
      only: part ? (part === state.selected ? '1' : part) : state.only?.list?.join(),
      view: atlas.viewWords(),
      lens: state.selected ? null : state.lens?.lens.id,
      option: state.selected ? null : state.lens?.option?.id,
    };
    for (const [word, value] of Object.entries(atlas.address)) now[word] = value();
    return Object.entries(now).filter(([, value]) => value);
  };
  let written = null; // what the address says of what is on show
  let timer = 0;
  const write = () => {
    clearTimeout(timer);
    const now = words();
    if (!mine() || String(now) === written) return;
    written = String(now);
    const all = [...stateIn(new URLSearchParams(location.search), false), ...now];
    const text = all.map(([word, value]) => (value === '' || value === true ? word : `${word}=${encodeURIComponent(value).replaceAll('%2C', ',')}`)).join('&');
    history.replaceState(history.state, '', location.pathname + (text ? `?${text}` : ''));
  };

  // For each thing that is open one more step stands in the browser's history, for the back button to use up. Closed another way, its step
  // is taken back. They are set as things open, not on the way back: browsers pass over steps that no tap has led to.
  let dropping = false;
  const taken = () => Number(history.state?.step ?? 0);
  const open = () => Object.values(steps).reduce((n, s) => n + (s.open() ? (s.depth?.() ?? 1) : 0), 0);
  const step = () => {
    if (!mine() || dropping) return;
    const most = open();
    for (let n = taken() + 1; n <= most; n++) history.pushState({ ...history.state, step: n }, '');
    if (most < taken()) {
      dropping = true;
      history.go(most - taken());
    }
  };
  let begun = false; // the model is here, and what the address asks for is on show
  const fresh = !taken(); // not a page loaded again with something open: there the steps wait for what the address opens
  atlas.on('ready', () => {
    begun = true;
    const told = new URLSearchParams(location.search).get('part'); // a part may have been chosen, or its sheet closed, before the model was here
    written = told === state.selected ? String(words()) : null;
  });
  atlas.on('change', () => {
    if (begun || fresh) step();
    if (!begun) return;
    clearTimeout(timer);
    timer = setTimeout(write, PAUSE);
  });

  atlas.on('turned', () => {
    if (!begun) return;
    clearTimeout(timer);
    timer = setTimeout(write, 4 * PAUSE); // once it has stopped gliding
  });

  /** Take a word that leads nowhere out of the address. */
  atlas.unsay = (word) => {
    const url = new URL(location.href);
    url.searchParams.delete(word);
    history.replaceState(history.state, '', url);
  };

  /** A link to what is on show now. */
  atlas.link = () => {
    write();
    return location.href;
  };
  return {
    /** Waits until the step of what has just closed is taken back: one may leave only after that. */
    async still() {
      let n = 0;
      do await new Promise((done) => setTimeout(done, 20));
      while (dropping && ++n < STILL);
      dropping = false;
    },
    /** The browser has gone back or on by a step within this explorer. */
    stepped() {
      written = null; // the address is that of an earlier moment
      if (dropping) dropping = false;
      else for (let n = open() - taken(); n > 0; n--) atlas.stepBack();
      atlas.changed();
    },
  };
}
