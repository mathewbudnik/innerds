#!/usr/bin/env node
// The sports on the body page, on a phone and on a computer: does every sport, count, area, injury and row of muscles open by a press, does
// exactly what it names stand lit, do the numbered discs lie clear of one another, is no text cut off, does the address lead back to the same
// view, does the search find all by name, and is the body afterwards as it was? The server of tools/serve.mjs must run.
//   node tools/check_sports.mjs
import { chromium } from 'playwright-core';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = (file) => JSON.parse(fs.readFileSync(path.join(root, file), 'utf8'));
const data = read('web/sports.json');
const groups = new Map(read('web/study.json').groups.filter((g) => (g.page ?? 'body') === 'body').map((g) => [g.id, g.ids]));
const SIZES = { phone: [[390, 844], [320, 568], [844, 390]], computer: [[1440, 900], [1280, 680], [768, 1024]] };
const slug = (area) => area.toLowerCase().replaceAll(' ', '-');
const lines = (id) => [data.facts[id].text, ...(data.facts[id].list ?? [])];
const factIds = (facts) => facts.flatMap((f) => data.facts[f].ids);
let failed = 0;
let tried = 0;

const run = async (device) => {
  const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
  const [[width, height]] = SIZES[device];
  const touch = device === 'phone';
  const context = await browser.newContext({ viewport: { width, height }, isMobile: touch, hasTouch: touch, reducedMotion: 'reduce' });
  const page = await context.newPage();
  const must = (yes, text) => {
    tried++;
    if (yes) return;
    failed++;
    console.log(`FAIL  ${device}: ${text}`);
  };
  page.on('pageerror', (e) => must(false, `page error: ${e.message}`));
  const settled = async () => {
    await page.evaluate(() => new Promise((done) => setTimeout(done, 60)));
    await page.waitForFunction(() => window.__explorer?.atlas.three.scene && window.__explorer.state().settled, null, { timeout: 30000 });
  };
  const load = async (words) => {
    await page.goto(`http://localhost:4173/body/?still&off=skin${words}`);
    await settled();
  };
  const press = async (selector) => {
    await page.locator(selector).first()[touch ? 'tap' : 'click']();
    await settled();
  };
  /** What is on show, to compare. */
  const now = () => page.evaluate(() => {
    const { state, sheet } = { state: window.__explorer.atlas.state, sheet: document.querySelector('.ex-sheet') };
    const open = sheet.querySelector('[data-fold][aria-expanded="true"]')?.dataset.fold ?? null;
    return { kind: state.sheet, title: sheet.querySelector('h2')?.textContent, count: sheet.querySelector('.ex-sports-tabs [aria-pressed="true"]')?.textContent ?? null, open, lit: [...(state.only?.ids ?? [])].sort().join(), blue: [...(state.paint?.keys() ?? [])].sort().join() };
  });
  /** The body and the view of it, rounded. */
  const body = () => page.evaluate(() => {
    const { state, bound } = window.__explorer.atlas;
    const { target, distance, azimuth, elevation } = bound();
    return JSON.stringify([[...state.on], [...state.off].sort(), [...state.hidden], [...(state.only?.ids ?? [])].length, state.only?.group ?? null, state.selected, [...target.toArray(), distance, azimuth < -179.99 ? azimuth + 360 : azimuth, elevation].map((v) => Math.round(v * 100) / 100 + 0)]);
  });
  const partsOf = (ids) => page.evaluate((ids) => [...new Set(ids.flatMap((id) => window.__explorer.atlas.membersOf([id])).map((p) => p.id))].sort().join(), ids.flatMap((id) => groups.get(id) ?? [id]));
  /** Exactly these are lit, and every single id of them stands for something to be seen. */
  const lit = async (ids, where, blue = false, beside = []) => {
    const { lit: on, blue: painted } = await now();
    must(on === (await partsOf([...ids, ...beside])), `${where}: other parts are lit than it names`);
    if (blue) must(painted === (await partsOf(ids)), `${where}: the structures are not blue`);
    for (const id of ids) must(await page.evaluate((ids) => window.__explorer.atlas.membersOf(ids).some((p) => p.meshes.some((m) => m.visible)), groups.get(id) ?? [id]), `${where}: nothing to see of ${id}`);
  };
  /** Those of these that can hardly be seen on either side of the body. */
  const covered = (ids) => page.evaluate((named) => {
    const { atlas } = window.__explorer;
    const seen = new Map();
    for (let x = 0; x < document.querySelector('.ex-sheet').offsetLeft; x += 12) {
      for (let y = 0; y < innerHeight; y += 12) {
        const hit = atlas.pickAt(x, y);
        seen.set(hit?.id ?? hit, (seen.get(hit?.id ?? hit) ?? 0) + 1);
      }
    }
    return named.filter(([, its]) => !its.some((id) => seen.get(id) > 7)).map(([id]) => id);
  }, [...new Set(ids.map((id) => id.replace(/^(left|right)-/, '')))].map((id) => [id, (groups.get(id) ?? [id]).flatMap((one) => [`left-${one}`, `right-${one}`])]));
  /** Text cut off, wider than the panel, or under the edge of the screen; and discs that touch, or are out of the picture. */
  const layout = async (where, all = false) => {
    const { cut, discs } = await page.evaluate(() => {
      const sheet = document.querySelector('.ex-sheet');
      const box = sheet.getBoundingClientRect();
      const cut = [...sheet.querySelectorAll('h2, h3, h4, p, a, button, span, .ex-source')].filter((n) => {
        const r = n.getBoundingClientRect();
        return r.width && (r.left < box.left - 1 || r.right > box.right + 1 || n.scrollWidth > n.clientWidth + 1 && getComputedStyle(n).display !== 'inline' || n.scrollHeight > n.clientHeight + 4 && getComputedStyle(n).overflow !== 'visible');
      }).map((n) => n.textContent.slice(0, 40));
      const wide = window.__explorer.atlas.wide();
      const discs = [...document.querySelectorAll('.ex-discs > button')].filter((n) => n.checkVisibility({ visibilityProperty: true })).map((n) => {
        const r = n.querySelector('b').getBoundingClientRect();
        const [x, y] = [r.left + r.width / 2, r.top + r.height / 2];
        const tap = n.getBoundingClientRect();
        return { name: n.getAttribute('aria-label'), x, y, r: r.width / 2, tap: Math.min(tap.width, tap.height), hit: n.contains(document.elementFromPoint(x, y)), inside: x - r.width / 2 >= 0 && y - r.width / 2 >= 0 && (wide ? x + r.width / 2 <= box.left && y + r.width / 2 <= innerHeight : x + r.width / 2 <= innerWidth && y + r.width / 2 <= box.top) };
      });
      return { cut, discs };
    });
    must(!cut.length, `${where}: cut off: ${cut.join(' | ')}`);
    if (all) must(discs.length === 6, `${where}: ${discs.length} discs`);
    for (const [i, a] of discs.entries()) {
      must(a.tap > 43.9, `${where}: ${a.name} is too small to tap`);
      if (all) must(a.inside && a.hit, `${where}: ${a.name} is not in the picture`);
      for (const b of discs.slice(0, i)) must(Math.hypot(a.x - b.x, a.y - b.y) >= a.r + b.r + 3, `${where}: ${a.name} lies over ${b.name}`);
    }
  };

  // ---- every sport, count, area and row, by a press
  const views = []; // addresses, and what they showed
  const note = async () => {
    await page.waitForTimeout(280); // the address follows a moment later
    views.push([await page.evaluate(() => location.search.replace(/^\?still&off=skin/, '')), JSON.stringify(await now())]);
  };
  await load('');
  const start = await body();
  await press('.ex-bar-sports');
  must((await page.locator('.ex-sports-list > button').allInnerTexts()).join() === data.sports.map((s) => s.title).join(), 'the list is not that of the data');
  await layout('list');
  for (const [k, sport] of data.sports.entries()) {
    await press(`.ex-sports-list [data-id="${sport.id}"]`);
    for (const count of sport.counts) {
      const where = `${sport.title}, ${count.label}`;
      if (sport.counts.length > 1) await press(`.ex-sports-tabs [data-id="${count.id}"]`);
      const text = await page.locator('.ex-sheet').innerText();
      must(text.includes(count.who), `${where}: who was counted is not there`);
      for (const r of count.rows) must(text.includes(r.area), `${where}: no ${r.area}`);
      for (const id of sport.about) must(text.includes(data.facts[id].text), `${where}: no ${id}`);
      await lit(factIds(sport.muscles), where);
      for (const [w, h] of [...SIZES[device].slice(1), [width, height]]) {
        await page.setViewportSize({ width: w, height: h });
        await settled();
        await layout(`${where} at ${w} x ${h}`, true);
        if (w === 390 || w > 760 && h > 500) must(await page.evaluate(() => [...document.querySelectorAll('.ex-sports-rank > button')].every((n) => n.getBoundingClientRect().bottom <= innerHeight + 1)), `${where} at ${w} x ${h}: not all six areas are in view`);
      }
      if (count !== sport.counts[0]) await note();
      for (const row of count.rows) {
        const here = `${where}, ${row.area}`;
        await press(`.ex-sports-rank [data-id="${slug(row.area)}"]`);
        must((await page.locator('.ex-sheet').innerText()).includes(data.facts[row.fact].text), `${here}: no text`);
        const its = data.injuries.filter((i) => i.area[sport.id] === row.area);
        const hurt = its.flatMap((i) => i.ids);
        const drawn = (await partsOf(data.facts[row.fact].ids)).split(',').filter((id) => !id.endsWith('-bursa') || hurt.includes(id)); // a bursa only where an injury names it
        await lit(drawn, here);
        await layout(here);
        must(String(await page.locator('[data-fold]').evaluateAll((all) => all.map((n) => n.dataset.fold))) === String(its.map((i) => i.id)), `${here}: other injuries than in the data`);
        if (!its.length) must((await page.locator('.ex-sheet').innerText()).includes('Single injuries are not described for it.'), `${here}: it is not said that there are no injuries`);
        for (const id of row.care ?? []) must((await page.locator('.ex-sports-help').innerText()).includes(data.facts[id].text), `${here}: no ${id}`);
        for (const injury of count === sport.counts[0] ? its : []) {
          await press(`[data-fold="${injury.id}"]`);
          const says = await page.locator('.ex-sheet').innerText();
          for (const id of [...injury.what, ...injury.how, ...injury.signs, ...injury.grade, ...injury.care, ...injury.share[sport.id]]) for (const line of lines(id)) must(says.includes(line), `${here}, ${injury.title}: no ${id}: ${line}`);
          must((await page.locator(`[data-fold="${injury.id}"] + div h4`).first().innerText()) === 'When to get help', `${here}, ${injury.title}: when to get help is not told first`);
          must(says.includes('not reviewed by a physician'), `${here}, ${injury.title}: it is not said that no physician has read it`);
          for (const id of [...injury.what, ...injury.how, ...injury.signs, ...injury.grade, ...injury.care].flatMap((f) => data.facts[f].source)) must(says.includes(data.sources[id].title), `${here}, ${injury.title}: no source ${id}`);
          await lit(injury.ids, `${here}, ${injury.title}`, true, injury.beside);
          await layout(`${here}, ${injury.title}`);
          if (views.length < 5) await note();
        }
        await press('.ex-sports-back');
      }
    }
    for (const id of sport.muscles) {
      await press(`[data-fold="${id}"]`);
      must((await page.locator('.ex-sheet').innerText()).includes(data.facts[id].text), `${id}: no text`);
      await lit(data.facts[id].ids, id);
      if (!touch) for (const one of await covered(data.facts[id].ids)) must(false, `${id}: ${one} lies under the others on both sides`);
    }
    await layout(`${sport.title}, muscles`);
    // A text that leads to an injury none of the areas has opens it here, not in the sport it is written for.
    for (const { to } of sport.about.map((id) => data.facts[id]).filter((f) => f.to)) {
      await press('.ex-sports a.ex-link:has-text("' + to.text + '")');
      must((await now()).open === to.row && (await page.locator('.ex-sports-back').innerText()).trim() === sport.title, `${sport.title}: "${to.text}" leads out of it`);
      await press('.ex-sports-back');
    }
    if (!k) await note();
    await press('.ex-sports-back');
  }

  // ---- a disc, a structure, back again by the browser and by Esc, and out
  await press('.ex-sports-list [data-id="soccer"]');
  await press('.ex-discs > button:nth-child(2)');
  must((await now()).title === 'Knee', 'the second disc of soccer does not open the knee');
  await press('[data-fold="acl"]');
  const panel = JSON.stringify(await now());
  await press('.ex-sports-folds .ex-name');
  must((await now()).kind === 'part', 'the structure does not open its sheet');
  await page.goBack();
  await settled();
  must(JSON.stringify(await now()) === panel, 'back does not lead from the structure to the panel');
  await press('.ex-sports-folds .ex-name');
  await press('.ex-sheet [aria-label="Close"]');
  await settled();
  must(JSON.stringify(await now()) === panel, 'closing the structure does not lead to the panel');
  await page.keyboard.press('Escape');
  await settled();
  must((await now()).title === 'Soccer', 'Esc does not lead from the area to the sport');
  await page.goBack();
  await settled();
  must((await now()).title === 'Sports', 'back does not lead from the sport to the list');
  await page.keyboard.press('Escape');
  await settled();
  const end = await body();
  must(!(await now()).kind && end === start, `the body is not as it was: ${start} ${end}`);
  must(await page.evaluate(() => document.activeElement.className === 'ex-bar-sports'), 'the focus is not on Sports again');

  // ---- a part hidden in its sheet stays hidden, comes back with the next view, and is there afterwards
  const gone = () => page.evaluate(() => [...window.__explorer.atlas.state.hidden].join());
  await press('.ex-bar-sports');
  await press('.ex-sports-list [data-id="soccer"]');
  await page.evaluate(() => window.__explorer.atlas.leap(() => window.__explorer.atlas.select('left-rectus-femoris')));
  await settled();
  await page.getByRole('button', { name: 'Hide', exact: true }).first()[touch ? 'tap' : 'click']();
  await settled();
  must((await now()).title === 'Soccer' && (await gone()) === 'left-rectus-femoris', 'a part hidden in Sports is not hidden');
  await press('.ex-discs > button:nth-child(2)');
  must(!(await gone()), 'a part hidden in Sports does not come back with the next view');
  await press('.ex-sheet [aria-label="Close"]');
  await settled();
  must((await body()) === start, 'after hiding a part in Sports the body is not as it was');

  // ---- the same with parts put away, a system off, and with a word group alone, each seen from near and from the side
  for (const change of [(a) => (a.hide('left-deltoid'), a.toggle('skeletal'), a.look(['heart'], { azimuth: 60, elevation: 10 })), (a) => a.showGroup('hamstrings').then(() => a.closeSheet())]) {
    await page.evaluate(`(${change})(window.__explorer.atlas)`);
    await settled();
    const was = await body();
    await press('.ex-bar-sports');
    await press('.ex-sports-list [data-id="swimming"]');
    await press('.ex-discs > button:nth-child(1)');
    await press('.ex-sheet [aria-label="Close"]');
    await settled();
    const is = await body();
    must(is === was, `the body is not as it was: ${was} ${is}`);
    await page.evaluate(() => window.__explorer.atlas.reset());
    await settled();
  }

  // ---- the panel made tall on a phone, and the injuries of a part
  if (touch) {
    await load('&sport=running&area=lower-leg');
    await page.waitForFunction(() => window.__explorer.atlas.state.sheet === 'sports', null, { timeout: 5000 });
    const pullBy = async (by) => {
      const { x, y, width } = await page.locator('.ex-grab').boundingBox(); // it goes over the whole width; at its left end lies the arrow back
      await page.mouse.move(x + width / 2, y + 2);
      await page.mouse.down();
      await page.mouse.move(x + width / 2, y + by, { steps: 4 });
      await page.mouse.up();
      return page.evaluate(() => [document.querySelector('.ex-sheet').offsetHeight / innerHeight, window.__explorer.atlas.state.sheet]);
    };
    must((await pullBy(-120))[0] > 0.85, 'pulled up, the panel is not tall');
    const [share, kind] = await pullBy(200);
    must(share < 0.5 && kind === 'sports', 'pulled down, the tall panel is not as it was');
  }
  for (const injury of data.injuries.filter((i) => i.ids.some((id) => id.startsWith('left-')))) for (const id of injury.ids.filter((i) => !groups.has(i))) {
    const its = await page.evaluate((id) => window.__explorer.atlas.sports.of(id), id.replace('left-', 'right-'));
    must(its.some((i) => i.row === injury.id && i.title === injury.title && injury.area[i.sport]), `the card of ${id} has no way to ${injury.title}`);
  }
  await load('');

  // ---- the search
  for (const [name, title] of [...data.sports.map((s) => [s.title, s.title]), ...data.injuries.map((i) => [i.title, Object.values(i.area)[0]])]) {
    await page.locator('.ex-query').fill(name);
    const hit = page.locator('.ex-hit-name', { has: page.locator('b', { hasText: new RegExp(`^${name}$`) }) }).first();
    await hit.waitFor({ timeout: 5000 }).catch(() => {});
    must(await hit.count(), `the search does not find ${name}`);
    if (!(await hit.count())) continue;
    await hit[touch ? 'tap' : 'click']();
    await page.waitForFunction(() => window.__explorer.atlas.state.sheet === 'sports', null, { timeout: 5000 }).catch(() => {});
    await settled();
    const found = await now();
    must(found.title === title && (name === title || found.open), `the search leads from ${name} to ${found.title}`);
    await press('.ex-sheet [aria-label="Close"]');
    await settled();
  }

  for (const it of [...data.sports, ...data.injuries]) for (const word of it.same ?? []) {
    await page.locator('.ex-query').fill(word);
    must(await page.locator('.ex-hit-name', { has: page.locator('b', { hasText: new RegExp(`^${it.title}$`) }) }).first().waitFor({ timeout: 5000 }).then(() => true, () => false), `the search does not lead from ${word} to ${it.title}`);
  }
  await load('');

  // ---- the quiz, with exactly those parts
  for (const sport of data.sports) {
    await press('.ex-bar-sports');
    await press(`.ex-sports-list [data-id="${sport.id}"]`);
    await press('.ex-sports > .ex-word');
    await page.waitForFunction(() => window.__explorer.atlas.state.sheet === 'quiz', null, { timeout: 5000 }).catch(() => {});
    const ticked = await page.evaluate(async () => [...(await window.__explorer.atlas.steps.quiz.maker()).maker.picked()].sort().join());
    const wanted = [...new Set((await partsOf(factIds(sport.muscles))).split(',').map((id) => id.replace(/(^|-)(left|right)-/, '$1')))].sort().join();
    must(ticked === wanted, `${sport.title}: the quiz has ${ticked}, not ${wanted}`);
    await press('.ex-sheet [aria-label="Close"]');
  }

  // ---- the addresses
  for (const [words, shows] of views) {
    await load(words);
    await page.waitForFunction(() => window.__explorer.atlas.state.sheet === 'sports', null, { timeout: 5000 }).catch(() => {});
    await settled();
    must(JSON.stringify(await now()) === shows, `${words} shows ${JSON.stringify(await now()).slice(0, 160)}, not ${shows.slice(0, 160)}`);
  }
  await browser.close();
};
await Promise.all(Object.keys(SIZES).map((device) => run(device).catch((e) => (failed++, console.log(`FAIL  ${device}: ${e.stack.split('\n').slice(0, 9).join('\n')}`)))));
console.log(failed ? `${failed} faults of ${tried}` : `${tried} things looked at: the sports are in order.`);
process.exit(failed ? 1 : 0);
