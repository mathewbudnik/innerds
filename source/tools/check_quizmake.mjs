#!/usr/bin/env node
// The sheet a quiz is put together on: does every mix come back from its address, is a round made as it was asked for, and has every
// question about a fact four different answers, one of them right? On all pages, or those named; the server of tools/serve.mjs must run.
//   node tools/check_quizmake.mjs [page ...]
import { chromium } from 'playwright-core';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const named = process.argv.slice(2);
const pages = named.length ? named : JSON.parse(fs.readFileSync(path.join(root, 'web/subjects.json'), 'utf8')).subjects.map((s) => s.id);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
let failed = 0;
const check = async (id) => {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(`http://localhost:4173/${id}/?still&off=skin&quiz`);
  await page.waitForFunction(() => window.__explorer?.state().sheet === 'quiz' && window.__explorer.state().settled, null, { timeout: 60000 });
  const says = await page.evaluate(async () => {
    const bad = [];
    const { maker, choose, values, facts } = await window.__explorer.atlas.steps.quiz.maker();
    const study = await (await fetch('../study.json')).json();
    const all = [...maker.every];
    const page = window.__explorer.atlas.manifest.id;
    const regions = page === 'body' ? study.regions.list.map((r) => r.id) : [];
    const some = (list, p) => list.filter(() => Math.random() < p);
    const words = [...study.sets.filter((s) => s.page === page).map((s) => s.id), ...(page === 'body' ? window.__explorer.atlas.manifest.systems.map((s) => s.id) : [])];
    for (const word of words) if (!maker.readFrom(word) && !['whole', 'reproductive', 'skin'].includes(word)) bad.push(`"${word}" opens no quiz`);
    let longest = 0;
    for (let i = 0; i < 300; i++) {
      const base = new Set();
      for (const w of some(words, 0.2)) if (maker.readFrom(w)) for (const x of maker.picked()) base.add(x);
      const picked = new Set([...some([...base], 0.95), ...some(all, i % 3 ? 0.004 : 0)]);
      if (!picked.size) picked.add(all[i % all.length]);
      const kinds = [['find', 'name'], ['name'], ['find'], ...(facts.length ? [['fact'], ['find', 'name', 'fact']] : [])];
      const mix = { picked, where: new Set(some(regions, i % 2 ? 0.2 : 0)), ask: new Set(kinds[i % kinds.length]), many: [10, 20, 40, 0][i % 4], which: 'all' };
      maker.set(mix);
      const text = maker.written();
      longest = Math.max(longest, text.length);
      const before = String([...picked].sort());
      const asked = maker.questions();
      const count = maker.chosen().length;
      const round = choose(asked, maker.many());
      if (round.length !== Math.min(maker.many(), asked.length)) bad.push(`${round.length} questions of ${asked.length} for ${text}`);
      if (new Set(round).size !== round.length) bad.push(`the same question twice: ${text}`);
      if (new Set(round.map((q) => q.item.id)).size !== Math.min(round.length, new Set(asked.map((q) => q.item.id)).size)) bad.push(`a part twice before others came: ${text}`);
      if (round.some((q) => !mix.ask.has(q.kind) || !picked.has(q.item.id) || (mix.where.size && !mix.where.has(q.item.region)))) bad.push(`a question that was not asked for: ${text}`);
      if (!maker.readFrom(text)) bad.push(`cannot be read: ${text}`);
      else if (String([...maker.picked()].sort()) !== before || maker.written() !== text || maker.chosen().length !== count) bad.push(`comes back another: ${text}`);
    }
    for (const q of facts) for (let i = 0; i < 4; i++) {
      const four = values(q.item, q.label);
      if (four.length !== 4 || new Set(four.map((x) => x.text)).size !== 4 || four.filter((x) => x.item === q.item).length !== 1) bad.push(`${q.item.id}/${q.label}: ${four.map((x) => x.text).join(' | ')}`);
    }
    return { bad, facts: facts.length, parts: all.length, longest };
  });
  const bad = [...says.bad, ...errors];
  failed += bad.length;
  console.log(`${bad.length ? 'FAIL' : 'ok  '}  ${id}: ${says.parts} parts, 300 mixes, ${says.facts} questions about facts, longest address ${says.longest}`);
  for (const b of bad.slice(0, 8)) console.log('      ', b.slice(0, 260));
  await page.close();
};
for (let i = 0; i < pages.length; i += 3) await Promise.all(pages.slice(i, i + 3).map((id) => check(id).catch((e) => (failed++, console.log(`FAIL  ${id}: ${e.message.split('\n')[0]}`)))));
/** One round on a phone, every answer the first in the list or "Show me": with a reload in the middle, stopped after the last new question. */
const round = async () => {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, reducedMotion: 'reduce', permissions: ['clipboard-read', 'clipboard-write'] });
  const page = await context.newPage();
  const settled = () => page.waitForFunction(() => window.__explorer?.state().settled, null, { timeout: 60000 });
  const tap = async (selector) => (await page.locator(selector).first().tap({ timeout: 8000 }), await page.waitForTimeout(450), await settled()); // so long the quiz takes no answer
  const expect = (yes, what) => yes || (failed++, console.log(`FAIL  a round: ${what}`));
  const text = (selector) => page.locator(selector).allInnerTexts();
  const answer = async () => ((await page.locator('.ex-quiz-low .ex-quiz-rows > button').count()) ? tap('.ex-quiz-low .ex-quiz-rows > button') : tap('.ex-quiz-low .ex-word:has-text("Show me")'));
  await page.goto('http://localhost:4173/body/?still&off=skin&quiz=muscles-thigh');
  await page.waitForFunction(() => window.__explorer?.state().sheet === 'quiz');
  await settled();
  expect((await text('.ex-quiz-says'))[0] === 'Muscles of the thigh: 14 parts ticked.', `the ticked set is not named: ${await text('.ex-quiz-says')}`);
  await tap('.ex-quiz-foot .ex-go');
  for (let n = 1; n <= 10; n++) {
    if (n === 4) {
      await page.reload();
      await page.waitForFunction(() => window.__explorer?.state().sheet === 'quiz');
      await settled();
      expect(String(await text('.ex-go')) === 'Go on with question 4 of 10', `after a reload the yellow button is ${await text('.ex-go')}`);
      await tap('.ex-go');
    }
    await answer();
    if (n < 10) await tap('.ex-quiz-low > .ex-go');
  }
  const again = Number((await text('.ex-quiz-stop')).join().match(/(\d+) you missed/)?.[1]);
  expect(again > 0, 'no way to stop after the last new question');
  await tap('.ex-quiz-low > .ex-go');
  expect((await text('.ex-quiz-top > span'))[0] === `Again, 1 of ${again}`, `a repeat is counted as ${await text('.ex-quiz-top > span')}`);
  await answer();
  await tap('.ex-quiz-stop .ex-word');
  await tap('.ex-quiz-foot .ex-word:has-text("Copy result")');
  const copied = (await page.evaluate(() => navigator.clipboard.readText())).split('\n');
  expect(/^Innerds quiz: Muscles of the thigh$/.test(copied[0]) && /^\d+ of 10 right the first time$/.test(copied[1]) && copied[4]?.endsWith('?quiz=muscles-thigh'), `the copied result is ${copied.join(' / ')}`);
  await page.goto('http://localhost:4173/body/?still&off=skin');
  await settled();
  await tap('.ex-bar button:has-text("Quiz")');
  expect((await text('.ex-quiz-says'))[0]?.startsWith('Muscles of the thigh:'), `the last quiz does not come back: ${await text('.ex-quiz-says')}`);
  await page.locator('.ex-tick-find input').fill('rotator cuff');
  expect((await text('.ex-sheet-body > div:not([hidden]) .ex-tick > label')).length === 1, 'the rotator cuff is not found as a group');
  await context.close();
};
if (pages.includes('body')) await round().catch((e) => (failed++, console.log(`FAIL  a round: ${e.message.split('\n')[0]}`)));
await browser.close();
console.log(failed ? `${failed} faults` : 'Every quiz can be put together and sent on.');
process.exitCode = failed ? 1 : 0;
