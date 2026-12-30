#!/usr/bin/env node
// Open every card of a page once, as from a copied link's button, and fail on a page error, a card that stays shut, or one without rows.
//   node tools/check_cards.mjs [page] [http://localhost:4173]
import { chromium } from 'playwright-core';

const [page = 'body', site = 'http://localhost:4173'] = process.argv.slice(2);
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const tab = await browser.newPage({ viewport: { width: 390, height: 844 } });
const errors = [];
tab.on('pageerror', (e) => errors.push(e.message));
await tab.goto(`${site}/${page}/?still&off=skin`, { waitUntil: 'load' });
await tab.waitForFunction('window.__explorer && window.__explorer.state().settled', null, { timeout: 60000 });
const cards = await tab.evaluate(async (at) => (await (await fetch(at)).json()).cards ?? [], `${site}/${page}/manifest.json`);
let bad = 0;
for (const { id, title } of cards) {
  errors.length = 0;
  await tab.evaluate((x) => { window.__explorer.atlas.select(null); return window.__explorer.atlas.showGroup(x); }, id).catch((e) => errors.push(e.message.split('\n')[0]));
  const seen = await tab.evaluate(() => { const s = document.querySelector('.ex-sheet'); return { text: s?.innerText ?? '', rows: s?.querySelectorAll('.ex-fact').length ?? 0, links: s?.querySelectorAll('a.ex-name').length ?? 0 }; });
  const ok = !errors.length && seen.text.includes(title) && seen.rows > 0;
  if (!ok) bad++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${id}: ${seen.rows} rows, ${seen.links} links${errors.length ? ` | ${errors.join(' | ')}` : ''}`);
}
await browser.close();
console.log(`${cards.length} cards, ${bad} faults`);
process.exit(bad ? 1 : 0);
