#!/usr/bin/env node
// Can a first visitor do the five tasks of research/students/SPEC.md (section 1), in the number of steps it gives? Each is done on
// the body's page at 390 by 844 and at 1440 by 900, in three ways: with the mouse, with single taps only, with the keyboard only,
// every time in a new browser that has never seen the page. Then links are copied, opened, and must show the same again.
//   node tools/check_tasks.mjs [--body <folder>] [--only <words>]      a folder under web, default body; the server of tools/serve.mjs must run
//
// A step is one tap, one click, one text typed, or one control reached with Tab and pressed. The keyboard cannot tap a part of
// the model, so there a part is chosen through the field: the three steps of the first task take the place of that one tap.
// A control on the way must lie on top, and on the phone measure 44 px each way. Ends with 1 if anything fails.
import { chromium } from 'playwright-core';

const option = (name, or) => (process.argv.includes(name) ? process.argv[process.argv.indexOf(name) + 1] : or);
const url = `http://localhost:4173/${option('--body', 'body')}/?test`;
const only = option('--only', ''); // a word in the name of what to run
const SIZES = { phone: [390, 844], computer: [1440, 900] };
const TOUCH = 44;
const MUSCLE = 'left-rectus-femoris';

const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
let failed = 0;
const must = (yes, what) => {
  if (!yes) throw new Error(what);
};

/** A person at the page: `way` is mouse, taps or keys. Counts the steps. */
async function visit(size, way, address = url) {
  const [width, height] = SIZES[size];
  const phone = size === 'phone';
  const context = await browser.newContext({ viewport: { width, height }, hasTouch: way === 'taps', isMobile: phone && way === 'taps' });
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  const page = await context.newPage();
  const errors = [];
  page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(address);
  const me = { page, phone, errors, steps: 0, tabs: 0 };
  me.state = () => page.evaluate(() => window.__explorer.state());
  me.settled = async () => {
    await page.waitForTimeout(100);
    await page.waitForFunction(() => window.__explorer?.state().settled, null, { timeout: 60000 });
  };
  const press = (x, y) => (way === 'taps' ? page.touchscreen.tap(x, y) : page.mouse.click(x, y));
  /** Use a control: `find` is a selector, `text` what it says. */
  me.use = async (find, text) => {
    me.steps++;
    const control = page.locator(find).filter({ hasText: text ?? '', visible: true }).first();
    await control.waitFor({ timeout: 5000 });
    if (way === 'keys') {
      const reached = () => control.evaluate((node) => node === document.activeElement);
      for (let n = 0; !(await reached()); n++) {
        must(n < 60, `Tab does not reach ${text ?? find}`);
        await page.keyboard.press('Tab');
        me.tabs++;
      }
      must(await control.evaluate((node) => getComputedStyle(node).outlineStyle !== 'none'), `${text ?? find} does not show that it has the focus`);
      await page.keyboard.press('Enter');
    } else {
      await page.waitForTimeout(400); // the sheet it lies in has come to rest
      await control.evaluate((node) => node.scrollIntoView({ block: 'nearest' }));
      const box = await control.boundingBox();
      const [x, y] = await control.evaluate((node) => [node.getClientRects()[0]].map((r) => [r.x + r.width / 2, r.y + r.height / 2])[0]); // of a link that runs over two lines the first line
      must(await control.evaluate((node, at) => node.contains(document.elementFromPoint(...at)), [x, y]), `${text ?? find} is covered`);
      must(!phone || Math.min(box.width, box.height) >= TOUCH, `${text ?? find} is only ${Math.round(box.width)} by ${Math.round(box.height)} px`);
      await press(x, y);
    }
    await me.settled();
  };
  me.type = async (text) => {
    me.steps++;
    await page.keyboard.type(text);
    await page.waitForFunction(() => document.querySelector('.ex-hit'), null, { timeout: 5000 });
  };
  me.find = async (text) => {
    if (way === 'keys') {
      me.steps++;
      await page.keyboard.press('/');
    } else await me.use('.ex-field');
    await me.type(text);
    if (way !== 'keys') return me.use('.ex-hit-name');
    me.steps++;
    await page.keyboard.press('Enter'); // the first row
    await me.settled();
  };
  /** Choose a part on the model where it is to be seen. */
  me.tapPart = async (id, name) => {
    if (way === 'keys') return me.find(name);
    me.steps++;
    const at = await page.evaluate((part) => {
      const [x, y] = window.__explorer.screenOf(part);
      for (let r = 0; r < 40; r += 4) for (let k = 0; k < 12; k++) {
        const spot = [x + r * Math.cos((k * Math.PI) / 6), y + r * Math.sin((k * Math.PI) / 6)];
        if (window.__explorer.pickAt(...spot) === part && document.elementFromPoint(...spot)?.tagName === 'CANVAS') return spot;
      }
      return null;
    }, id);
    must(at, `${id} is nowhere to be tapped`);
    await press(...at);
    await me.settled();
    return at;
  };
  me.sheet = () => page.locator('.ex-sheet').innerText();
  await me.settled();
  return me;
}

/** The tasks: what one does, what must be there then, and the steps the specification gives (phone, computer). */
const TASKS = {
  'Find the femoral nerve': {
    steps: { hand: [3, 3], keys: [3, 3] },
    async run(me) {
      await me.find('femoral nerve');
      const { selected, on } = await me.state();
      must(/^(left|right)-femoral-nerve$/.test(selected), `chosen is ${selected}`);
      must(on.includes('nervous') || on.includes('whole'), 'its system is not on');
      must(/femoral nerve/i.test(await me.sheet()), 'its sheet is not open');
      const [x, y] = await me.page.evaluate((id) => window.__explorer.screenOf(id), selected);
      must(await me.page.evaluate((at) => document.elementFromPoint(...at)?.tagName === 'CANVAS', [x, y]), 'it is not in the free part of the picture');
    },
  },
  'See the skeletal system': {
    steps: { hand: [2, 1], keys: [2, 1] },
    async run(me) {
      if (me.phone) await me.use('.ex-bar-systems');
      await me.use('.ex-sys-name', 'Skeletal');
      const { system, sheet } = await me.state();
      must(system === 'skeletal' && !sheet, `on show is ${system}, open is ${sheet}`);
    },
  },
  'Look underneath a muscle': {
    steps: { hand: [2, 2], keys: [4, 4] },
    async run(me, way) {
      await me.tapPart(MUSCLE, 'left rectus femoris');
      await me.use('.ex-act', 'Hide');
      const { hidden, sheet } = await me.state();
      must(hidden.join() === MUSCLE && !sheet, `hidden is ${hidden}, open is ${sheet}`);
      must(/Rectus femoris hidden\s+Undo\s+Show all/.test(await me.page.locator('.ex-strip').innerText()), 'the strip does not say so');
      const under = await me.page.evaluate((id) => window.__explorer.pickAt(...window.__explorer.screenOf(id)), MUSCLE);
      must(under && under !== MUSCLE, 'nothing under it can be tapped');
      const { steps } = me;
      if (way !== 'keys') {
        await me.tapPart(under);
        must((await me.state()).selected === under, `${under} lies under it, but a tap does not choose it`);
      }
      me.steps = steps; // that was only to see
    },
  },
  'Read the facts of a muscle': {
    steps: { hand: [1, 1], keys: [3, 3] },
    async run(me) {
      await me.tapPart(MUSCLE, 'left rectus femoris');
      const rows = await me.page.locator('.ex-fact').filter({ visible: true }).evaluateAll((nodes) =>
        nodes.filter((n) => n.getBoundingClientRect().bottom <= innerHeight).map((n) => [n.firstChild.firstChild.textContent, n.lastChild.innerText, n.querySelector('sup')?.textContent]),
      );
      must(rows.map(([name]) => name).join().startsWith('Origin,Insertion,Action'), `the rows in sight are ${rows.map(([name]) => name)}`);
      must(rows.every(([name, text, source]) => text.length > 5 && (source || ['Group', 'Injuries'].includes(name))), 'a row has no text or no source'); // these two are only links
    },
  },
  'Start a quiz': {
    steps: { hand: [2, 2], keys: [2, 2] },
    async run(me) {
      await me.use('.ex-bar-quiz');
      await me.use('.ex-act', 'Start 10 questions');
      must(/^1 of 10\s+((?:Tap|Click) |What is this\?)/.test(await me.page.locator('.ex-quiz-side').innerText()), 'there is no question');
    },
  },
};

const report = async (name, run) => {
  if (!name.includes(only)) return;
  try {
    console.log(`ok    ${name}: ${await run()}`);
  } catch (e) {
    failed++;
    console.log(`FAIL  ${name}: ${String(e.message ?? e).split('\n')[0]}`);
  }
};
for (const [column, size] of Object.keys(SIZES).entries()) {
  for (const way of ['mouse', 'taps', 'keys']) {
    for (const [name, task] of Object.entries(TASKS)) {
      await report(`${size}, ${way}: ${name}`, async () => {
        const me = await visit(size, way);
        try {
          await task.run(me, way);
          const most = task.steps[way === 'keys' ? 'keys' : 'hand'][column];
          must(me.steps === most, `${me.steps} steps, not ${most}`);
          must(!me.errors.length, me.errors[0]);
          return `${me.steps} ${me.steps > 1 ? 'steps' : 'step'}${me.tabs ? `, Tab pressed ${me.tabs} times` : ''}`;
        } finally {
          await me.page.context().close();
        }
      });
    }
  }
}

/** What to have on show when the link is copied; each ends where the button for it is in reach. */
const LINKS = {
  'two systems, a part hidden, another chosen': async (me) => {
    if (me.phone) await me.use('.ex-bar-systems');
    await me.use('.ex-sys-name', 'Skeletal');
    if (me.phone) await me.use('.ex-bar-systems');
    await me.use('.ex-eye[aria-label="Show Nervous"]');
    if (me.phone) await me.use('.ex-sheet .ex-round');
    await me.find('left patella');
    await me.use('.ex-act', 'Hide');
    await me.find('left tibia');
    await me.use('.ex-unfold');
    await me.use('.ex-act', 'Copy link');
  },
  'one part alone': async (me) => {
    await me.find('left gastrocnemius');
    await me.use('.ex-act', 'Alone');
    await me.use('.ex-sheet .ex-round');
    await me.use('.ex-more');
    await me.use('.ex-row', 'Copy link to this view');
    await me.use('.ex-sheet .ex-round');
  },
  'one system pulled apart': async (me) => {
    if (me.phone) await me.use('.ex-bar-systems');
    await me.use('.ex-sys-name', 'Skeletal');
    await me.use('.ex-bar-apart');
    await me.use('.ex-more');
    await me.use('.ex-row', 'Copy link to this view');
    await me.use('.ex-sheet .ex-round');
  },
  'a word group': async (me) => {
    await me.find('rotator cuff');
    await me.use('.ex-act', 'Copy link');
  },
  'the bones and ligaments of one joint': async (me) => {
    await me.find('left hip joint');
    await me.use('.ex-name', 'Show only');
    await me.use('.ex-unfold');
    await me.use('.ex-act', 'Copy link');
  },
  'a word group pulled apart': async (me) => {
    await me.find('rotator cuff');
    await me.use('.ex-sheet .ex-round');
    await me.use('.ex-bar-apart');
    await me.use('.ex-more');
    await me.use('.ex-row', 'Copy link to this view');
    await me.use('.ex-sheet .ex-round');
  },
};
/** Everything that a visitor sees of it, in words. */
const seen = (me) =>
  me.page.evaluate(() => {
    const { selected, explode, sheet, system, on, off, hidden, only, glass } = window.__explorer.state();
    const { atlas } = window.__explorer;
    const text = (find) => [...document.querySelectorAll(find)].filter((n) => n.checkVisibility({ visibilityProperty: true })).map((n) => n.innerText.replace(/\s+/g, ' '));
    const { azimuth, elevation } = atlas.side();
    return {
      selected, explode, sheet, system, on: on.sort(), off: off.sort(), hidden, only, glass: glass.sort(),
      solid: [...atlas.parts.values()].filter(atlas.solid).map((p) => p.id).join(),
      title: text('.ex-sheet:not([inert]) h2'), strip: text('.ex-strip'), side: [Math.round(azimuth + 360) % 360, Math.round(elevation)], // where one looks from
    };
  });
for (const size of Object.keys(SIZES)) {
  for (const [name, prepare] of Object.entries(LINKS)) {
    await report(`${size}, link: ${name}`, async () => {
      const me = await visit(size, 'mouse');
      let other;
      try {
        await me.use('.ex-strip .ex-word', 'OK'); // the first tip, which a new browser shows again
        await prepare(me);
        const link = await me.page.evaluate(() => navigator.clipboard.readText());
        const was = await seen(me);
        other = await visit(size, 'mouse', link);
        if (await other.page.locator('.ex-strip .ex-word', { hasText: 'OK' }).isVisible()) await other.use('.ex-strip .ex-word', 'OK');
        await other.settled();
        const is = await seen(other);
        const differs = Object.keys(was).filter((key) => String(was[key]) !== String(is[key]));
        must(!differs.length, differs.map((key) => `${key} was ${String(was[key]).slice(0, 80)}, is ${String(is[key]).slice(0, 80)}`).join('; '));
        must(!me.errors.length && !other.errors.length, [...me.errors, ...other.errors][0]);
        return link.split('?')[1];
      } finally {
        await me.page.context().close();
        await other?.page.context().close();
      }
    });
  }
}
/** What must not get lost on the way: a joint keeps its bones, going back leads to the sheet a link was tapped in, a group stays alone when it is put back, the focus, whoever follows an old link, and the way back while the model loads. */
const WAYS = {
  'a joint has all its bones, a space what it holds': async (me) => {
    const solid = (ids) => me.page.evaluate((list) => list.filter((id) => !window.__explorer.atlas.solid(window.__explorer.atlas.parts.get(id))), ids);
    await me.find('left knee joint');
    must(!(await solid(['left-femur', 'left-tibia', 'left-patella'])).length, 'a bone of the knee joint is not there');
    await me.use('.ex-sheet .ex-round');
    await me.find('left popliteal fossa');
    must(!(await solid(['left-popliteal-artery', 'left-tibial-nerve'])).length, 'the popliteal fossa is empty');
  },
  'back to the sheet a link was tapped in': async (me) => {
    await me.find('left hip joint');
    const was = await seen(me);
    await me.use('.ex-name', 'coxal bone');
    must((await me.state()).selected === 'left-hip-bone', 'the link does not lead to the coxal bone');
    await me.page.goBack();
    await me.settled();
    const is = await seen(me);
    const differs = Object.keys(was).filter((key) => String(was[key]) !== String(is[key]));
    must(!differs.length, `${differs} differ`);
    await me.page.goBack();
    await me.settled();
    must(!(await me.state()).sheet, 'the second step back does not close the sheet');
  },
  'a word group pulled apart and put back': async (me) => {
    await me.find('rotator cuff');
    await me.use('.ex-sheet .ex-round');
    const was = await seen(me);
    await me.use('.ex-bar-apart');
    const { explode, solid } = await seen(me);
    must(explode === 1 && solid === was.solid, 'it is not the group that is pulled apart');
    await me.use('.ex-bar-apart');
    const is = await seen(me);
    must(is.explode === 0 && is.solid === was.solid && is.strip.join() === was.strip.join(), 'the group is not alone any more');
  },
  'the focus is kept, and what a sheet hides cannot be reached': async (me) => {
    const { page } = me;
    const at = () => page.evaluate(() => document.activeElement.tagName);
    for (const [act, word] of [['Hide', 'Undo'], ['Alone', 'Show the rest']]) {
      await me.find('left patella');
      await me.use('.ex-act', act);
      if (act === 'Alone') await me.use('.ex-sheet .ex-round');
      await page.locator('.ex-strip .ex-word', { hasText: word }).focus();
      await page.keyboard.press('Enter');
      await me.settled();
      must((await at()) === 'CANVAS', `after ${word} the focus is on ${await at()}`);
    }
    await page.setViewportSize({ width: 720, height: 450 }); // a computer's window at 200 percent
    await me.find('left patella');
    await me.use('.ex-unfold');
    must(await page.waitForFunction(() => [...document.querySelectorAll('.ex-bar button')].every((b) => b.closest('[inert]') || !b.checkVisibility()), null, { timeout: 2000 }).catch(() => false), 'the bar under the sheet can be reached'); // the sheet takes a moment to unfold
  },
  'a link to a part of another model, and a wrong one': async (me) => {
    const { page } = me;
    await page.goto(url.replace('?test', '?test&part=Mitral-Valve.'));
    await page.waitForFunction(() => window.__explorer?.state().selected === 'mitral-valve', null, { timeout: 60000 });
    await page.goto(url.replace('?test', '?test&part=nonsense'));
    await me.settled();
    must(/not here/.test(await page.locator('.ex-strip').innerText()) && !page.url().includes('nonsense'), 'nothing says that the link is wrong');
  },
  'Esc and Back while the model loads': async (me) => {
    const { page } = me;
    let go;
    const held = new Promise((done) => (go = done));
    await page.route('**/model.glb*', async (route) => {
      await held;
      await route.continue();
    });
    await page.reload();
    for (const way of ['Escape', 'Back']) {
      await page.locator('.ex-more svg').click();
      await page.waitForSelector('.ex[data-sheet]');
      await (way === 'Back' ? page.goBack() : page.keyboard.press('Escape'));
      await page.waitForSelector('.ex:not([data-sheet])', { timeout: 3000 });
      await page.waitForTimeout(200);
    }
    go();
    await me.settled();
  },
};
for (const size of Object.keys(SIZES)) {
  for (const [name, run] of Object.entries(WAYS)) {
    await report(`${size}, way: ${name}`, async () => {
      const me = await visit(size, 'mouse');
      try {
        await run(me);
        must(!me.errors.length, me.errors[0]);
        return 'as it should be';
      } finally {
        await me.page.context().close();
      }
    });
  }
}
await browser.close();
console.log(failed ? `${failed} failed` : 'All tasks can be done.');
process.exit(failed ? 1 : 0);
