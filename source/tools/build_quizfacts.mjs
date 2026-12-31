#!/usr/bin/env node
// Write web/quizfacts.json, the fact questions of the quiz: { part: { label: [the parts whose value may stand as a wrong answer] } }.
// The question and the answers are the facts of the manifest as they stand; nothing is written anew. A value may only stand as a wrong
// answer if it shares no word of weight with the right one, nor with any other fact of the same kind that is true of the part: two muscles
// that both bend the knee are never set against each other. A part with fewer than three such values is not asked for that fact.
// A reader has to have read every wrong answer beside its question: research/body/quizfacts-read.json keeps the sums of what was read,
// and what is new or has changed since is left out and counted, until it was read (--list, then --read).
//   node tools/build_quizfacts.mjs [--list <file>] [--read]     --list writes every question with all its answers, for a reader; --read takes them all as read
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const read = (f) => JSON.parse(fs.readFileSync(path.join(root, f), 'utf8'));
const { parts } = read('web/body/manifest.json');
const { sets, regions } = read('web/study.json');
const never = read('research/body/quizfacts-never.json'); // pairs that a reader found to be true of both, or not fit to ask: { "*": [parts whose value is true of nearly all], "part/label": ["part", ...] or true }
const first = read('research/body/quizfacts-first.json'); // picked by hand, from the same or the next joint, where the nearest that share no word are toes and fingers: { "part/label": ["part", ...] }

const KINDS = { muscular: ['Nerve', 'Starts at', 'Ends at', 'Moves'], nervous: ['Moves', 'Feels'], circulatory: ['Supplies', 'Drains'] };
const WRONG = 9; // looked at for each question, the nearest first; three are shown
const LOOSE = /\bthe same (finger|three toes)\b|\(oculomotor\)|, V1\)/; // says something only beside the other facts of its part, or names the nerve it belongs to
const stem = (id) => id.replace(/(^|-)(left|right)-/, '$1');
const LIGHT = new Set('a an and as at also around across along above all by both between behind below beside bone bones branch branches back body close deep down each edge end ends first five for four from front further half help helps her his in inner inside into it its just large last left lower many middle more most mostly muscle muscles near nerve nerves next not of on one only or other others out outer over own part parts right second several shaft side sides six skin small some surface surfaces than that the their them these third this three through to together top turn turns two under up upper usually way where which while with within'.split(' '));
const root_ = (w) => w.replace(/(ing|ion|ors?|ar|al|es|s|e)$/, '').slice(0, 6);
const words = (t) => new Set((t.toLowerCase().match(/[a-z]+|\d+/g) ?? []).filter((w) => w.length > 2 && !LIGHT.has(w)).map(root_));
/** The segments of the spinal cord say nothing a learner should choose by. */
const bare = (label, t) => (label === 'Nerve' ? t.replace(/ \([^)]*\)/g, '') : t);
const meet = (a, b) => [...a].some((w) => b.has(w));

const asked = new Set(sets.filter((s) => s.page === 'body').flatMap((s) => s.ids));
const regionOf = new Map(Object.entries(regions.of).flatMap(([r, ids]) => ids.map((id) => [id, r])));
const all = new Map();
for (const p of parts) {
  const id = asked.has(p.id) ? p.id : stem(p.id);
  if (asked.has(id) && !all.has(id) && !p.pieceOf && !p.standsFor) all.set(id, p);
}
const readFile = path.join(root, 'research/body/quizfacts-read.json');
const taking = process.argv.includes('--read');
const wasRead = new Set(fs.existsSync(readFile) ? read('research/body/quizfacts-read.json') : []);
const sums = [];
let unread = 0;
// Nearest first: of the same region, then of the same limb or of the trunk, so that no answer gives itself away by its place.
const PART = { shoulder: 'arm', arm: 'arm', forearm: 'arm', hand: 'arm', pelvis: 'leg', thigh: 'leg', knee: 'leg', leg: 'leg', foot: 'leg' };
const near = (a, b) => (a === b ? 0 : (PART[a] ?? 'trunk') === (PART[b] ?? 'trunk') ? 1 : 2);
const out = {};
const lines = [];
const count = {};
for (const [id, p] of all) {
  const system = Object.keys(KINDS).find((s) => p.systems[0] === s);
  for (const label of KINDS[system] ?? []) {
    const facts = (q) => (q.facts ?? []).filter((f) => f.label === label);
    const [fact] = facts(p);
    if (!fact || LOOSE.test(fact.value) || never[`${id}/${label}`] === true) continue;
    const true_ = words(facts(p).map((f) => bare(label, f.value)).join(' '));
    if (!true_.size || meet(words(bare(label, fact.value)), words(p.short ?? p.name)) ) continue; // the answer would stand in the question
    const barred = new Set(never[`${id}/${label}`] ?? []);
    const wrong = [...(first[`${id}/${label}`] ?? [])]; // these come first, and may share a word with the right one
    const others = [...all].filter(([x, q]) => x !== id && q.systems[0] === system && facts(q)[0] && !never['*'].includes(x)).sort(([a], [b]) => near(regionOf.get(a), regionOf.get(id)) - near(regionOf.get(b), regionOf.get(id)));
    for (const [x, q] of others) {
      const w = words(bare(label, facts(q)[0].value));
      if (wrong.length < WRONG && !wrong.includes(x) && w.size && !meet(w, true_) && !wrong.some((o) => bare(label, facts(all.get(o))[0].value) === bare(label, facts(q)[0].value))) wrong.push(x);
    }
    const kept = wrong.filter((x) => !barred.has(x) && !LOOSE.test(facts(all.get(x))[0].value)); // none comes in the place of one that was barred, for nobody has read it
    const sum = (x) => crypto.createHash('sha1').update([id, label, fact.value, facts(all.get(x))[0].value].join('\n')).digest('hex').slice(0, 10);
    const all_ = kept.length;
    if (taking) sums.push(...kept.map(sum));
    else if (!process.argv.includes('--list')) for (const x of [...kept]) if (!wasRead.has(sum(x))) kept.splice(kept.indexOf(x), 1);
    unread += all_ - kept.length;
    if (kept.length < 3) continue;
    (out[id] ??= {})[label] = kept;
    count[`${system} ${label}`] = (count[`${system} ${label}`] ?? 0) + 1;
    lines.push(`${id}/${label}: ${fact.value}\n${kept.map((x) => `    ${wasRead.has(sum(x)) ? '(read) ' : ''}${x}: ${facts(all.get(x))[0].value}`).join('\n')}`);
  }
}
fs.writeFileSync(path.join(root, 'web/quizfacts.json'), `{\n${Object.entries(out).map(([k, v]) => `${JSON.stringify(k)}: ${JSON.stringify(v)}`).join(',\n')}\n}\n`);
if (taking) fs.writeFileSync(readFile, JSON.stringify(sums, null, 0).replaceAll(',', ',\n') + '\n');
const to = process.argv.indexOf('--list');
if (to > 0) fs.writeFileSync(process.argv[to + 1], lines.join('\n') + '\n');
console.log(`quizfacts.json: ${lines.length} questions about ${Object.keys(out).length} parts; ${unread} answers left out because nobody has read them`, count);
