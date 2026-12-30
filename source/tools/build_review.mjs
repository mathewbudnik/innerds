#!/usr/bin/env node
// Write web/review.json: what has been checked on each page, for one line on the page itself.
//   node tools/build_review.mjs                      then node tools/build_gallery.mjs, which reads it
//   node tools/build_review.mjs --out <file>         writes there instead
//   node tools/build_review.mjs --read <file>       takes the facts of such a list into the record as read, and counts
//   node tools/build_review.mjs --unread <file>      writes only a list of the open facts, for whoever reads them next
//
// { "pages": { "liver": {
//     "facts": 118,                     facts of parts, points (joints, landmarks, spaces) and cards, as in tools/build_gallery.mjs (left and right share theirs)
//     "measured": 0,                    of these, rows "... in this body" on the model itself, nearly all sizes a script measured; no text to read them against
//     "abstract_only": 22,              of these, facts whose source says (title or licence line) that only its abstract could be read
//     "gray_1918": 10,                  of these, facts that rest on Gray's Anatomy of 1918
//     "second_reader": { "done": true,  every other fact was compared with its source by a second reader (an AI agent, not a physician)
//                        "date": "2026-12-27",    the day of that reading, "checked" in the page's manifest.json; null if there is none
//                        "open": 0 },             facts without a record of a second reading, see below
//     "anatomist": null,                null until an anatomist has reviewed the page, then what release-docs/review/taking-remarks-in.md says
//     "students": null } } }            null until students have tried the page, then { "date", "how_many" }
//
// "anatomist" and "students" are entered by hand and kept when this runs again. Everything else is counted anew.
//
// Which facts are open: research/release/facts-read.json keeps one short sum for every fact a second reader has compared with its source, made of
// the page, the part, the label, the value and the address of the source. A fact that is new or reworded, or rests on another source, has none
// and is open. After a second reading: node tools/build_review.mjs --read <list>, with the list --unread wrote and the facts of it that were read.
// What the readers found and corrected stands in the logs beside the texts (<batch>.check.json) and in research/release/points.check.json.
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = (file) => JSON.parse(fs.readFileSync(path.join(root, file), 'utf8'));
const there = (file) => fs.existsSync(path.join(root, file));
const drafts = fs.readFileSync(path.join(root, 'models/drafts.txt'), 'utf8').split(/\s+/);
const arg = (name) => (process.argv.includes(name) ? path.resolve(process.argv[process.argv.indexOf(name) + 1]) : null);
const old = there('web/review.json') ? read('web/review.json').pages : {};

const RECORD = 'research/release/facts-read.json';
const sum = (f) => createHash('sha1').update(JSON.stringify([f.page, f.part.replace(/(^|-)(left|right)-/, '$1'), f.label, f.value, f.url ?? null])).digest('hex').slice(0, 12);
const record = there(RECORD) ? read(RECORD) : { about: 'One sum for each fact a second reader (an AI agent, not a physician) has compared with its source; made and explained by tools/build_review.mjs.', facts: [] };
const known = new Set(record.facts);
if (arg('--read')) {
  for (const f of JSON.parse(fs.readFileSync(arg('--read'), 'utf8'))) known.add(sum(f));
  fs.writeFileSync(path.join(root, RECORD), `${JSON.stringify({ ...record, facts: [...known].sort() }, null, 0).replaceAll('",', '",\n')}\n`);
}

const onModel = (f) => /(^| )in this body$/i.test(f.label);
const unread = [];
const pages = {};
for (const page of fs.readdirSync(path.join(root, 'web')).sort()) {
  if (page.startsWith('_') || drafts.includes(page) || !there(`web/${page}/manifest.json`) || !there(`web/${page}/poster.jpg`)) continue;
  const { parts, points = [], cards = [], sources, checked } = read(`web/${page}/manifest.json`);
  const sourceOf = new Map(sources.map((s) => [s.id, s]));
  const told = new Map(); // one of each: left and right share theirs
  for (const p of [...parts, ...points, ...cards])
    for (const f of p.facts ?? []) {
      const it = { page, part: p.id, ...f, url: sourceOf.get(f.source)?.url };
      told.set(JSON.stringify([p.summary ?? p.title, f]), { ...it, open: !onModel(f) && !known.has(sum(it)) });
    }
  const facts = [...told.values()];
  unread.push(...facts.filter((f) => f.open));
  const open = facts.filter((f) => f.open).length;
  const from = (pattern) => facts.filter((f) => !onModel(f) && pattern.test(JSON.stringify(sourceOf.get(f.source) ?? ''))).length;
  pages[page] = {
    facts: facts.length,
    measured: facts.filter(onModel).length,
    abstract_only: from(/abstract/i),
    gray_1918: from(/anatomyofhumanbo1918gray|Gray.{0,80}1918|1918.{0,40}Gray/),
    second_reader: { done: Boolean(checked) && !open, date: checked ?? null, open },
    anatomist: old[page]?.anatomist ?? null,
    students: old[page]?.students ?? null,
  };
}
if (arg('--unread')) {
  fs.writeFileSync(arg('--unread'), `${JSON.stringify(unread.map(({ open, ...f }) => f), null, 1)}\n`);
  for (const f of unread) console.log(f.page, f.part, '|', f.label, '|', f.value, '|', f.source, f.url);
} else fs.writeFileSync(arg('--out') ?? path.join(root, 'web/review.json'), `${JSON.stringify({ about: 'What has been checked on each page. Written by tools/build_review.mjs, which explains the fields.', pages }, null, 2)}\n`);
const all = Object.values(pages);
const total = (of) => all.reduce((n, p) => n + of(p), 0);
console.log(`review.json: ${all.length} pages, ${total((p) => p.facts)} facts, ${total((p) => p.measured)} of them measured on the model, ${total((p) => p.second_reader.open)} without a second reading, ${total((p) => p.abstract_only)} from an abstract only, ${total((p) => p.gray_1918)} from Gray 1918`);
