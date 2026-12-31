#!/usr/bin/env node
// Write web/search.json, what the search field looks in: the parts of all 17 pages, one row for a pair, with all their names, the
// word groups, and the 16 models. From the manifests and web/study.json (run tools/build_study.mjs first). Then try every word of
// tools/check_words.py on it, through the search's own find(): each has to lead to its part or group, among the first rows.
// Ends with 1 if one does not.
//   node tools/build_search.mjs [folder of the body's page under web, else body]
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { hueOf } from '../web/kit/atlas.js';
import { entriesOf, find } from '../web/kit/search.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const text = (file) => fs.readFileSync(path.join(root, file), 'utf8');
const read = (file) => JSON.parse(text(file));
const { words, groups } = read('web/study.json');
const PAGES = ['body', ...'heart brain eye ear lungs liver lymph-node stomach pancreas skin knee muscle kidney female female-pelvis male'.split(' ')];
const FIRST = 7; // rows in sight above the keyboard of a phone

const SIDE = /\b(left|right) /i;
const sideless = (id) => id.replace(/(^|-)(left|right)-/, '$1');
const capital = (t) => t[0].toUpperCase() + t.slice(1);
const low = (t) => t.toLowerCase();
const once = (list) => [...new Map(list.map((t) => [low(t), t])).values()];

const models = [];
const parts = {};
for (const page of PAGES) {
  const manifest = read(`web/${page === 'body' ? (process.argv[2] ?? 'body') : page}/manifest.json`);
  if (page !== 'body') models.push({ page, name: capital(manifest.title.replace(/^(the |a )?human |reproductive /gi, '')), title: manifest.title });
  const systemOf = new Map(manifest.systems.map((s) => [s.id, s.name]));
  const hostOf = (p) => manifest.parts.find((q) => q.id === p.on).name.replace(SIDE, '').replace(/^[A-Z][a-z]/, low);
  // Rows by name: a pair is one, except in the heart, where left and right are two different things.
  const points = (manifest.points ?? []).map((p) => ({ ...p, point: p.at }));
  const rows = Map.groupBy([...manifest.parts, ...points].filter((p) => !p.standsFor && !p.pieceOf), (p) => (page === 'heart' ? p.name : p.name.replace(SIDE, '')));
  parts[page] = [...rows].map(([name, list]) => {
    const side = (which) => list.find((p) => low(SIDE.exec(p.name)?.[1] ?? '') === which)?.id;
    const [left, right] = page === 'heart' ? [] : [side('left'), side('right')];
    const pair = left && right;
    const whole = pair ? capital(name) : list[0].name;
    const p = list[0];
    const said = list.flatMap((q) => [words[page]?.[q.id], words[page]?.[sideless(q.id)]]).filter(Boolean);
    const others = once([...list.flatMap((q) => q.also ?? []), ...said.flatMap((w) => w.same ?? [])]).filter((t) => low(t) !== low(whole));
    const inside = once([...list.flatMap((q) => q.find ?? []), ...said.flatMap((w) => w.in ?? [])]).filter((t) => ![whole, ...others].some((o) => low(o) === low(t)));
    return {
      name: whole,
      ...(pair ? { left, right } : { id: list.find((q) => q.id === sideless(q.id) && low(q.name).replaceAll(' ', '-') === q.id)?.id ?? p.id }),
      where: p.point ? `${{ joint: 'Joint at', space: 'Space at' }[p.kind] ?? 'Landmark on'} the ${hostOf(p)}` : (p.systems ?? []).filter((id) => id !== manifest.home).toSorted((a, b) => (p.open?.split('/').at(-2) === p.id) && (hueOf(b) === hueOf(p.id)) - (hueOf(a) === hueOf(p.id))).map((id) => systemOf.get(id)).join(', '),
      ...(page === 'body' && { hue: [p.open?.split('/').at(-2) === p.id && p.id, ...[p.systems ?? p.system ?? []].flat().filter((id) => id !== manifest.home)].filter(Boolean) }), // as hueFor() in explorer.js
      ...(others.length && { same: others }),
      ...(inside.length && { in: inside }),
    };
  });
  parts[page].sort((a, b) => a.name.localeCompare(b.name));
}
models.sort((a, b) => a.name.localeCompare(b.name));
const data = { models, parts, groups };
fs.writeFileSync(path.join(root, 'web/search.json'), JSON.stringify(data) + '\n');
const count = Object.values(parts).reduce((n, list) => n + list.length, 0);
console.log(`search.json: ${count} rows (${parts.body.length} on the body), ${groups.length} groups, ${models.length} models, ${Math.round(fs.statSync(path.join(root, 'web/search.json')).size / 1000)} KB`);

const entries = entriesOf(data);
/** Is this what a line of the list means? Its ids are written without the side, but for those of the heart. */
const meant = (goal, { page, kind, id = '', left }) => (kind === 'group' ? [`+${id}`] : [left ?? id, ...(page === 'heart' ? [] : [sideless(left ?? id)])].map((x) => (page === 'body' ? x : `${page}/${x}`))).includes(goal);
let [tried, bad] = [0, 0];
for (const line of /WANTED = """\n(.*?)"""/s.exec(text('tools/check_words.py'))[1].split('\n')) {
  if (!line || line[0] === '#') continue;
  const [goal, typed] = line.split(': ');
  for (const word of typed.split(', ')) {
    tried++;
    const { hits, close } = find(entries, word);
    const at = hits.findIndex((h) => meant(goal, h.entry));
    if (at >= 0 && at < FIRST && !close) continue;
    bad++;
    console.error(`${word}: ${goal} ${at < 0 || close ? 'is not found' : `is number ${at + 1}`}, first ${hits.slice(0, 3).map((h) => h.entry.name).join(', ')}`);
  }
}
console.log(`${tried} words tried, ${bad} fail`);
process.exitCode = bad ? 1 : 0;
