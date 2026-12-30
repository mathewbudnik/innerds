// The view: a small figure that turns along with the model and says which side faces the viewer, nearer and farther,
// the pad with the standard sides that opens from it, and the keys while the model has the focus.
import { el, icon } from './atlas.js';

const SIDES = [['Front', 0, 0], ['Back', 180, 0], ['Left side', 90, 0], ['Right side', -90, 0]];
const ABOVE = ['Above', 0, 88]; // on organ pages; short of straight down, so that up stays up
const ROUND = ['Front', 'Left side', 'Back', 'Right side']; // in the order one meets them, a quarter of a turn each
const TURN = 30; // degrees one arrow turns or tilts
const REPEAT = 120; // ms at least between two steps while a key is held down
const LOOSE = ['skin', 'lymph-node']; // models of a piece from no one place in the body: left and right are only the model's
const arrow = (turn) => icon(`<path transform="rotate(${turn} 12 12)" d="M5 12h14M5 12l6 6M5 12l6-6"/>`);

export function mountView(atlas) {
  const { root, slots, steps, state, manifest, signal } = atlas;
  let heard = true; // false: turned without looking, by key or arrow, and the side has not been told yet
  const turn = (azimuth, elevation) => {
    heard = false;
    atlas.turnBy(azimuth * TURN, elevation * TURN);
  };
  // The model follows an arrow as it follows the finger: right turns its front to the right, up shows it from below.
  const ways = { ArrowLeft: ['Turn left', 0, 1, 0], ArrowRight: ['Turn right', 180, -1, 0], ArrowUp: ['Tilt up', 90, 0, -1], ArrowDown: ['Tilt down', -90, 0, 1] };

  // ---------------------------------------------------------------- the pad
  const sides = manifest.id === 'body' ? SIDES : [...SIDES.slice(0, 2), ABOVE, ...SIDES.slice(2)];
  const sideButtons = sides.map(([name, azimuth, elevation]) => el('button', { type: 'button', onclick: () => {
    if (!atlas.wide()) show(false); // there it lies over what one wants to see
    atlas.turnTo(azimuth, elevation);
  } }, name));
  const pad = el(
    'div',
    { class: 'ex-box ex-pad', id: `ex-pad${atlas.inside ? '-inside' : ''}`, role: 'group', 'aria-label': 'View', 'data-off': '' },
    el('p', {}, LOOSE.includes(manifest.id) ? 'The sides of the model' : "The body's own left and right"),
    el('div', { 'data-three': sides.length > 4 }, sideButtons),
    el('div', {}, Object.values(ways).map(([name, angle, ...by]) => el('button', { type: 'button', 'aria-label': name, onclick: () => turn(...by) }, arrow(angle)))),
  );
  pad.inert = true;
  const show = (yes) => {
    const inHand = pad.contains(document.activeElement);
    pad.inert = !yes;
    pad.toggleAttribute('data-off', !yes);
    figure.setAttribute('aria-expanded', String(yes));
    if (inHand && !yes) figure.focus({ preventScroll: true });
    atlas.changed();
  };
  steps.pad = { open: () => !pad.inert, close: () => show(false) };
  atlas.on('change', () => steps.search.open() && !pad.inert && show(false));

  // ---------------------------------------------------------------- the block
  const name = el('span');
  const compass = icon('<circle r="2.7"/><path/>');
  const figure = el('button', { type: 'button', 'aria-controls': pad.id, 'aria-expanded': 'false', onclick: (e) => {
    show(pad.inert);
    if (!pad.inert && !e.detail) (sideButtons.find((b) => b.ariaPressed === 'true') ?? sideButtons[0]).focus(); // opened by key
  } }, compass, name);
  slots.view.append(
    figure,
    el('button', { type: 'button', 'aria-label': 'Zoom in', onclick: () => atlas.zoom(1) }, icon('plus')),
    el('button', { type: 'button', 'aria-label': 'Zoom out', onclick: () => atlas.zoom(-1) }, icon('minus')),
  );
  slots.view.after(pad);

  /** A small standing body seen from where the viewer stands: x its own left, y its back, z up, in the square of 24 of an icon. */
  const draw = (azimuth, elevation) => {
    const [a, e] = [azimuth, elevation].map((d) => (d * Math.PI) / 180);
    const [ca, sa, ce, se] = [Math.cos(a), Math.sin(a), Math.cos(e), Math.sin(e)];
    const at = (x, y, z) => [12 + x * ca + y * sa, 12 - z * ce - (y * ca - x * sa) * se].map((v) => v.toFixed(1));
    const line = (...points) => `M${points.map((p) => at(...p)).join('L')}`;
    const [head, limbs] = compass.children;
    const [cx, cy] = at(0, 0, 7.6);
    head.setAttribute('cx', cx);
    head.setAttribute('cy', cy);
    const behind = ca * ce < -0.3; // the nose is
    const top = Math.abs(elevation) > 60; // seen from right above or below, the body is all head and arms
    head.setAttribute('fill', behind || top ? 'currentColor' : 'none'); // full where there is no face to see
    limbs.setAttribute('d', [
      line([-5.5, -2.5, 0.5], [0, 0, 2.5], [5.5, -2.5, 0.5]),
      behind ? '' : line([0, -2.7, 7.6], [0, -4.4, 7.6]),
      top ? '' : line([0, 0, 4], [0, 0, -2]),
      ...(top ? [] : [-1, 1].map((s) => line([0, 0, -2], [s * 3, s * 2.4, -9.5], [s * 3.2, s * 2.4 - 1.6, -9.5]))), // in mid step
    ].join(''));
  };
  let drawn = '';
  const tell = () => {
    const { azimuth, elevation } = atlas.side();
    const now = `${Math.round(azimuth)} ${Math.round(elevation)}`;
    if (now === drawn) return;
    drawn = now;
    draw(azimuth, elevation);
    const word = elevation > 45 ? 'Above' : elevation < -45 ? 'Below' : ROUND[((Math.round(azimuth / 90) % 4) + 4) % 4];
    if (name.textContent === word) return;
    name.textContent = word;
    figure.setAttribute('aria-label', `View: ${word}`);
    for (const b of sideButtons) b.setAttribute('aria-pressed', String(b.textContent === word));
  };
  atlas.on('frame', tell);
  tell();
  let told = name.textContent;
  atlas.on('rest', () => {
    if (!heard && told !== name.textContent) atlas.say(name.textContent);
    told = name.textContent;
    heard = true;
  });

  // ---------------------------------------------------------------- the keys
  const nearer = () => atlas.zoom(1);
  const moves = { '+': nearer, '=': nearer, '-': () => atlas.zoom(-1) };
  for (const [key, [, , ...by]] of Object.entries(ways)) moves[key] = () => turn(...by);
  const acts = { h: () => atlas.hide(), a: () => (state.selected || state.only) && atlas.alone(), u: () => atlas.undo(), 0: () => atlas.reset() }; // not in a quiz
  let last = 0;
  atlas.on('ready', () => {
    const stage = atlas.three.renderer.domElement;
    stage.tabIndex = 0;
    stage.setAttribute('role', 'application'); // so that a screen reader hands the keys on
    stage.setAttribute('aria-label', `${stage.getAttribute('aria-label')} Arrows turn it, plus and minus zoom.`);
    stage.addEventListener('keydown', (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const move = moves[e.key];
      const act = move ?? (state.quiet ? null : acts[e.key.toLowerCase()]);
      if (!act) return;
      e.preventDefault();
      if (e.repeat && (!move || e.timeStamp - last < REPEAT)) return;
      last = e.timeStamp;
      act();
    });
  });
  addEventListener('keydown', (e) => {
    if (e.key.toLowerCase() !== 'z' || !(e.ctrlKey || e.metaKey) || e.shiftKey || root.inert || state.quiet || e.target.closest?.('input, textarea')) return;
    e.preventDefault();
    atlas.undo();
  }, { signal });
}
