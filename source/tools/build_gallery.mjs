#!/usr/bin/env node
// Write web/subjects.json, the list of all models, from every web/<subject>/manifest.json.
// Left out: folders starting with "_" (fixtures), pages without a poster.jpg, and pages named in models/drafts.txt (not audited yet).
//   node tools/build_gallery.mjs [--fixtures]     (--fixtures lists everything, to try the list's layout)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const ORDER = ['Places', 'The body', 'Too small to see', 'Space', 'Machines', 'Science', 'Builds'];
const drafts = fs.readFileSync(path.join(web, '..', 'models', 'drafts.txt'), 'utf8').split(/\s+/);
const subjects = [];
for (const name of fs.readdirSync(web).sort()) {
  const file = path.join(web, name, 'manifest.json');
  const poster = fs.existsSync(path.join(web, name, 'poster.jpg'));
  if (!fs.existsSync(file) || (!process.argv.includes('--fixtures') && (name.startsWith('_') || !poster || drafts.includes(name)))) continue;
  const m = JSON.parse(fs.readFileSync(file, 'utf8'));
  subjects.push({
    id: name,
    title: m.title,
    kicker: m.kicker ?? '',
    category: m.category ?? 'More',
    order: m.order ?? 100,
    poster: poster ? `${name}/poster.jpg` : null,
    parts: (m.parts ?? []).filter((p) => !p.standsFor && !p.pieceOf).length,
    facts: new Set([m.parts, m.points, m.cards].flatMap((list) => list ?? []).flatMap((p) => (p.facts ?? []).map((f) => JSON.stringify([p.summary ?? p.title, f])))).size, // left and right share theirs; as in tools/build_review.mjs
    checked: m.checked ?? null,
  });
}
const rank = (c) => (ORDER.includes(c) ? ORDER.indexOf(c) : ORDER.length);
subjects.sort((a, b) => rank(a.category) - rank(b.category) || a.order - b.order || a.title.localeCompare(b.title));
const read = JSON.parse(fs.readFileSync(path.join(web, 'review.json'), 'utf8')).pages; // written by tools/build_review.mjs, which has to run first
const unread = subjects.reduce((n, s) => n + (read[s.id]?.second_reader.open ?? 0), 0);
const note = `Most facts were compared with their sources a second time, with AI tools.${unread ? ` ${unread} are still open.` : ''} Not yet reviewed by an anatomist.`;
fs.writeFileSync(path.join(web, 'subjects.json'), JSON.stringify({ note, subjects }, null, 2) + '\n');
console.log(`subjects.json: ${subjects.length} subjects`, subjects.map((s) => s.id).join(', '));
