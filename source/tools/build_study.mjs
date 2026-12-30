#!/usr/bin/env node
// Write web/study.json (words, groups, regions, quiz sets, what is not drawn, terms) from research/body/study.json, whose head says how to read it.
// Stops without writing when an id is not on its page, a part of the body has no region, a set breaks the rules, or a term has no source.
//   node tools/build_study.mjs [folder of the body's page under web, else body]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = (file) => JSON.parse(fs.readFileSync(path.join(root, file), 'utf8'));
const { words, groups, regions, sets, not_drawn = [], terms = [] } = read('research/body/study.json');
const PAGES = ['body', ...'heart brain eye ear lungs liver lymph-node stomach pancreas skin knee muscle kidney female female-pelvis male'.split(' ')];
const MOST = 20; // parts in a set

const bad = [];
const sideless = (id) => id.replace(/(^|-)(left|right)-/, '$1');
const plain = (text) => text.toLowerCase().replaceAll('-', ' ').replaceAll(/['’]/g, '');
const twice = (list) => list.filter((x, i) => list.indexOf(x) !== i);

const pages = new Map(PAGES.map((page) => {
  const { parts, points = [], sources } = read(`web/${page === 'body' ? (process.argv[2] ?? 'body') : page}/manifest.json`);
  const all = [...parts, ...points.map((p) => ({ ...p, isPoint: true }))]; // a point can have words and be in a set, but has no place in a group or region
  return [page, { parts, sources, byId: new Map(all.map((p) => [p.id, p])), byStem: Map.groupBy(all, (p) => sideless(p.id)) }];
}));

/** The parts an id of study.json stands for. */
function partsOf(id, page, where) {
  const { byId, byStem } = pages.get(page);
  const found = byId.has(id) ? [byId.get(id)] : byStem.get(id) ?? [];
  if (!found.length) bad.push(`${where}: no "${id}" on ${page}`);
  if (new Set(found.map((p) => p.name.toLowerCase().replace(/\b(left|right) /, ''))).size > 1) bad.push(`${where}: "${id}" on ${page} is not a pair: ${found.map((p) => p.id)}`);
  return found;
}
/** A list of ids for a group or a set: whole parts only, each once; in a set also points. */
function check(list, page, where, points = false) {
  for (const id of twice(list)) bad.push(`${where}: "${id}" twice`);
  for (const p of list.flatMap((id) => partsOf(id, page, where))) if (p.pieceOf || p.standsFor || (p.isPoint && !points)) bad.push(`${where}: "${p.id}" is ${p.isPoint ? 'a point' : `a piece or a copy of ${p.pieceOf ?? p.standsFor}`}`);
}

let count = 0;
for (const [page, list] of Object.entries(words)) {
  for (const [id, says] of Object.entries(list)) {
    const here = [...(says.same ?? []), ...(says.in ?? [])];
    count += here.length;
    if (!here.length || Object.keys(says).some((k) => k !== 'same' && k !== 'in')) bad.push(`words: ${page}/${id} needs "same" or "in"`);
    for (const w of twice(here.map(plain))) bad.push(`words: ${page}/${id} says "${w}" twice`);
    for (const p of partsOf(id, page, 'words')) {
      const known = [sideless(p.name.toLowerCase().replaceAll(' ', '-')), ...(p.also ?? []), ...(p.find ?? [])].map(plain);
      for (const w of here) if (known.includes(plain(w))) bad.push(`words: the manifest has "${w}" for ${page}/${p.id} already`);
    }
  }
}
for (const g of groups) {
  if (!g.title || !g.words?.length) bad.push(`group ${g.id}: needs a title and words`);
  check(g.ids, g.page ?? 'body', `group ${g.id}`);
}
for (const s of sets) {
  if (s.ids.length > MOST) bad.push(`set ${s.id}: ${s.ids.length} parts, more than ${MOST}`);
  check(s.ids, s.page, `set ${s.id}`, true);
}
for (const id of [...twice(groups.map((g) => g.id)), ...twice(sets.map((s) => s.id))]) bad.push(`"${id}" is the id of two groups or two sets`);
for (const page of PAGES) if (!sets.some((s) => s.page === page)) bad.push(`no set for ${page}`);

for (const { words: w, text } of not_drawn) if (!w?.length || !text) bad.push(`not_drawn: "${w ?? text}" needs words and a text`);
const sourced = new Set(pages.get('body').sources.map((s) => s.id));
for (const { word, text, source } of terms) if (!word || !text || !sourced.has(source)) bad.push(`terms: "${word}" needs a text and a source of the body's manifest, not "${source}"`);
for (const w of twice(terms.map((t) => t.word))) bad.push(`terms: "${w}" twice`);

const placed = new Map(pages.get('body').parts.map((p) => [p.id, 0]));
if (String(Object.keys(regions.of)) !== String(regions.list.map((r) => r.id))) bad.push('regions: "list" and "of" do not name the same regions in the same order');
for (const { id: region, sides } of regions.list) {
  for (const p of regions.of[region].flatMap((id) => partsOf(id, 'body', `region ${region}`))) {
    placed.set(p.id, placed.get(p.id) + 1);
    if (sides && sideless(p.id) === p.id) bad.push(`region ${region} has sides, but "${p.id}" has none`);
  }
}
for (const [id, n] of placed) if (n !== 1) bad.push(`regions: "${id}" is in ${n}`);

if (bad.length) {
  console.error(bad.join('\n') + `\n${bad.length} faults, nothing written`);
  process.exit(1);
}
fs.writeFileSync(path.join(root, 'web/study.json'), JSON.stringify({ words, groups, regions, sets, not_drawn, terms }) + '\n');
console.log(`study.json: ${count} words, ${groups.length} groups, ${regions.list.length} regions for ${placed.size} parts, ${sets.length} sets (${sets.filter((s) => s.page === 'body').length} on the body), ${not_drawn.length} not drawn, ${terms.length} terms`);
