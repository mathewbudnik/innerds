#!/usr/bin/env node
// Make the folder release/ again from scratch and check it. Nothing is sent anywhere.
//   node tools/build_release.mjs             to see how far it is
//   node tools/build_release.mjs --publish   before publishing: ends with 1 while anything at all is open
//   node tools/build_release.mjs --out <folder>   builds there instead and writes nothing into web/
//   node tools/build_release.mjs --try       also builds the lymph node from a copy of release/source, about four minutes
//
//   release/site/      what visitors get: any static server can show it; licences/ and review/ in it are made here from release-docs/
//   release/source/    tools, build scripts, texts, names and notes to build it again (source/BUILD.md); downloaded files are only named
//   release/*.md, LICENSE, CITATION.cff, review/, licences/     from release-docs/; words in {{double braces}} are filled in here
//   release/.gitignore what the steps of source/BUILD.md put beside the files that are kept
//   release/CHECK.txt  what the checks found
//
// It is built in <folder>.new and takes the place of the old one at the very end, so a crash leaves the old one as it was.
//
// FAIL: the release is wrong, the script ends with 1. OPEN: somebody has to do or decide it before the atlas is published.
// All counts are taken from the pages as they are now. What a page's credits have to hold stands in research/release/credits.json.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { MAIL, OWNER, REPORTS, SITE } from '../web/kit/atlas.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const elsewhere = process.argv.includes('--out');
const goal = elsewhere ? path.resolve(process.argv[process.argv.indexOf('--out') + 1]) : path.join(root, 'release');
const out = `${goal}.new`;
const MARK = '.atlas-release'; // only a folder with this file in it is ever deleted
const at = (...p) => path.join(root, ...p);
const [publish, tryIt] = ['--publish', '--try'].map((x) => process.argv.includes(x));
const text = (file) => fs.readFileSync(file, 'utf8');
const json = (file) => JSON.parse(text(file));
const fails = [];
const open = [];

/** Every file under a folder, as paths relative to it. */
const files = (dir, skip = () => false, sub = '') =>
  fs.readdirSync(path.join(dir, sub), { withFileTypes: true }).flatMap((e) => {
    const rel = path.join(sub, e.name);
    if (e.name === '.DS_Store' || skip(rel, e)) return [];
    return e.isDirectory() ? files(dir, skip, rel) : e.isFile() ? [rel] : [];
  });
const copy = (from, to) => {
  fs.mkdirSync(path.dirname(to), { recursive: true });
  fs.copyFileSync(from, to, fs.constants.COPYFILE_FICLONE); // on this Mac's disk a copy takes no room
};
const write = (to, words) => {
  fs.mkdirSync(path.dirname(to), { recursive: true });
  fs.writeFileSync(to, words);
};

/** The words at the head of a .glb, and the same file with a notice in them (asset.copyright). */
const glbHead = (data) => JSON.parse(data.subarray(20, 20 + data.readUInt32LE(12)));
const withNotice = (data, notice) => {
  const head = glbHead(data);
  head.asset.copyright = notice;
  let words = Buffer.from(JSON.stringify(head));
  words = Buffer.concat([words, Buffer.alloc((4 - (words.length % 4)) % 4, ' ')]);
  const rest = data.subarray(20 + data.readUInt32LE(12));
  const start = Buffer.from(data.subarray(0, 20));
  start.writeUInt32LE(20 + words.length + rest.length, 8);
  start.writeUInt32LE(words.length, 12);
  return Buffer.concat([start, words, rest]);
};

/** Plain Markdown as our own documents use it: headings (one level lower), paragraphs, lists, tables, quotes, code, links, pictures. */
const safe = (s) => s.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
const html = (words, { link = (to) => to, prefix = '', tabs = false } = {}) => { // tabs: links that leave the page open a new tab
  const inline = (s) => {
    const kept = [];
    const keep = (x) => `\u0001${kept.push(x) - 1}\u0002`;
    return safe(s)
      .replace(/`([^`]+)`/g, (_, c) => keep(`<code>${c}</code>`))
      .replace(/(!?)\[([^\]]+)\]\(([^)\s]+)\)/g, (_, picture, label, to) => (picture ? '' : link(to) ? keep(`<a href="${link(to)}"${tabs && !link(to).includes('#') ? ' target="_blank" rel="noopener"' : ''}>`) + label + keep('</a>') : label))
      .replace(/https?:\/\/[^\s\u0001<|]*[^\s\u0001<|.,;:)]/g, (to) => keep(`<a href="${to.replace(/&quot;$/, '')}">${to}</a>`))
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
      .replace(/\u0001(\d+)\u0002/g, (_, i) => kept[i]);
  };
  const out = [];
  let open = ''; // the list or quote that is being written
  const to = (tag) => {
    if (open === tag) return;
    if (open) out.push(`</${open}>`);
    if (tag) out.push(`<${tag}>`);
    open = tag;
  };
  const lines = words.split('\n');
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const next = () => lines[i + 1] ?? '';
    if (/^\s*```/.test(line)) {
      const code = [];
      while (!/^\s*```/.test(next()) && i < lines.length) code.push(lines[++i]);
      i++;
      to('');
      out.push(`<pre>${safe(code.join('\n'))}</pre>`);
    } else if (/^#+ /.test(line)) {
      const level = line.indexOf(' ');
      const name = line.slice(level + 1);
      to('');
      out.push(`<h${level + 1} id="${prefix}${level > 1 ? slug(name) : ''}">${inline(name)}</h${level + 1}>`);
    } else if (line.startsWith('|')) {
      const cells = (l) => l.slice(1, -1).split(/(?<!\\)\|/).map((c) => inline(c.trim()));
      const heads = cells(line).map((c) => c.replace(/<[^>]*>/g, '')); // on a phone each cell stands under the last with its heading beside it
      to('');
      out.push('<div class="wide"><table>', `<tr>${cells(line).map((c) => `<th scope="col">${c}</th>`).join('')}</tr>`);
      i++; // the line of dashes
      while (next().startsWith('|')) out.push(`<tr>${cells(lines[++i]).map((c, k) => `<td data-head="${heads[k]}">${c}</td>`).join('')}</tr>`);
      out.push('</table></div>');
    } else if (/^(- |\d+\. )/.test(line)) {
      to(line.startsWith('-') ? 'ul' : 'ol');
      out.push(`<li>${inline(line.replace(/^(- |\d+\. )/, '')).replace(/^\[ \] /, '<input type="checkbox" aria-label="done"> ')}</li>`);
    } else if (line.startsWith('>')) {
      to('blockquote');
      out.push(`<p>${inline(line.replace(/^> ?/, ''))}</p>`);
    } else if (line.trim() && line !== '---') {
      let all = line.trim();
      while (next().trim() && !/^(#+ |\||- |\d+\. |>|\s*```|---)/.test(next())) all += ` ${lines[++i].trim()}`;
      if (all.startsWith('![')) continue;
      to('');
      out.push(`<p>${inline(all)}</p>`);
    }
  }
  to('');
  return out.join('\n');
};
const htmlPage = (heading, body) => `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${heading}</title>
<style>
@font-face { font-family: Chivo; font-weight: 300 700; src: url("../vendor/fonts/chivo/chivo-latin.woff2") format("woff2"); }
:root { color-scheme: light dark; }
body { max-width: 60rem; margin: 0 auto; padding: 1.5rem 1rem 4rem; font: 1rem/1.5 Chivo, system-ui, sans-serif; overflow-wrap: break-word; }
h1, h2, h3, h4 { line-height: 1.2; margin: 2em 0 .5em; }
h1 { margin-top: 1rem; }
a { color: inherit; }
.wide { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: .9rem; }
th, td { border: 1px solid #8888; padding: .4rem .5rem; text-align: left; vertical-align: top; overflow-wrap: break-word; }
pre { white-space: pre-wrap; border: 1px solid #8888; padding: .75rem; }
blockquote { margin: 1rem 0; padding-left: 1rem; border-left: 3px solid #8888; }
textarea { width: 100%; min-width: 11rem; min-height: 5.5em; box-sizing: border-box; font: inherit; field-sizing: content; }
.said { display: none; }
button { font: inherit; padding: .6rem 1rem; }
@media print {
  button, .no-print, textarea { display: none; }
  body { max-width: none; font-size: 10pt; }
  tr, pre { break-inside: avoid; }
  /* paper does not scroll: a long address breaks, or the last column would be cut off */
  td a, td code { overflow-wrap: anywhere; }
  /* a typed answer in full, as text that can run on to the next page; in the list it stands in a row of its own under the question */
  .said { display: block; min-height: 3em; white-space: pre-wrap; }
  .said:not(td > .said) { margin: .5rem 0; border: 1px solid #8888; padding: .4rem .5rem; }
  table:has(.said), table:has(.said) tbody { display: block; }
  table:has(.said) tr { display: grid; grid-template-columns: 5rem 1fr 1.4fr; break-inside: auto; }
  table:has(.said) tr > :last-child { grid-column: 1 / -1; }
  table:has(.said) tr:first-child > :last-child, table:has(.said) td:last-child:empty { display: none; }
}
</style>
<body>
<h1>${heading}</h1>
${body}
</body>
</html>
`;

// ---- the folder ----
for (const dir of [goal, out])
  if (fs.existsSync(dir) && !fs.existsSync(path.join(dir, MARK))) {
    console.error(`${dir} was not made by this script (it has no ${MARK}). Nothing was changed.`);
    process.exit(1);
  }
fs.rmSync(out, { recursive: true, force: true });
fs.mkdirSync(out, { recursive: true });
write(path.join(out, MARK), 'Made by tools/build_release.mjs, which deletes this folder and makes it again.\n');

// ---- site/ ----
const site = path.join(out, 'site');
const newReview = path.join(site, 'review.json');
fs.mkdirSync(site);
execFileSync(process.execPath, [at('tools/build_review.mjs'), ...(elsewhere ? ['--out', newReview] : [])], { stdio: 'inherit' });
if (!elsewhere) copy(at('web/review.json'), newReview);
try {
  execFileSync(process.execPath, [at('tools/build_pages.mjs'), ...(elsewhere ? ['--check'] : [])], { stdio: 'inherit' });
} catch {
  fails.push('the heads of the pages or web/about/ are not up to date: node tools/build_pages.mjs');
}
const drafts = text(at('models/drafts.txt')).split(/\s+/);
const pages = fs
  .readdirSync(at('web'))
  .filter((p) => !p.startsWith('_') && !drafts.includes(p) && fs.existsSync(at('web', p, 'manifest.json')) && fs.existsSync(at('web', p, 'poster.jpg')))
  .sort();
const manifests = new Map(pages.map((p) => [p, json(at('web', p, 'manifest.json'))]));
for (const name of ['index.html', '404.html', 'share.jpg', 'app.webmanifest', 'sw.js', 'models/index.html', 'subjects.json', 'search.json', 'study.json', 'quiz.json', 'quizfacts.json', 'sports.json']) copy(at('web', name), path.join(site, name));
for (const p of [...pages, 'about', 'home', 'icons']) for (const f of files(at('web', p))) copy(at('web', p, f), path.join(site, p, f));
for (const env of new Set([...manifests].map(([p, m]) => m.environment && path.join(p, m.environment)).filter(Boolean))) copy(at('web', env), path.join(site, env));

const kit = 'web/kit';
const forMakers = (f) => f.endsWith('.md') || f === 'page.html'; // notes, and the page the checks use
for (const f of files(at(kit))) if (!forMakers(f)) copy(at(kit, f), path.join(site, 'kit', f));

// Of three.js only what the viewer loads: follow the imports, starting at the viewer.
const three = 'web/vendor/three';
const wanted = new Set();
const queue = [];
const resolve = (from, name) =>
  name === 'three' ? `${three}/build/three.module.js` : name.startsWith('three/addons/') ? name.replace('three/addons/', `${three}/examples/jsm/`) : name.startsWith('.') ? path.posix.join(path.posix.dirname(from), name) : null;
const follow = (file) => {
  for (const [, name] of text(at(file)).matchAll(/(?:\bfrom|\bimport)\s*\(?\s*['"]([^'"\n]+)['"]/g)) {
    const to = resolve(file, name);
    if (to?.startsWith(three) && !wanted.has(to)) {
      if (!fs.existsSync(at(to))) fails.push(`${file} imports ${name}, which is not there`);
      else wanted.add(to), queue.push(to);
    }
  }
};
for (const f of files(at(kit))) if (f.endsWith('.js')) follow(`${kit}/${f}`);
while (queue.length) follow(queue.pop());
const draco = `${three}/examples/jsm/libs/draco/gltf`;
for (const f of files(at(draco))) wanted.add(`${draco}/${f}`); // asked for by the loader at run time
for (const f of wanted) copy(at(f), path.join(out, f.replace('web/', 'site/')));
for (const f of files(at('web/vendor/fonts'))) if (path.basename(f) !== 'SOURCE.json') copy(at('web/vendor/fonts', f), path.join(site, 'vendor/fonts', f));
const licenceTexts = { 'three.js-MIT.txt': 'vendor/three/LICENSE', 'Draco-Apache-2.0.txt': 'vendor/three/examples/jsm/libs/draco/LICENSE', 'meshoptimizer-MIT.txt': 'vendor/three/examples/jsm/libs/meshopt_decoder.LICENSE', 'earcut-ISC.txt': 'vendor/three/build/earcut.LICENSE', 'Tabler-Icons-MIT.txt': 'vendor/tabler/LICENSE' };
for (const [from, to] of Object.entries(licenceTexts)) copy(at('release-docs/licences', from), path.join(site, to));

// ---- source/ ----
const source = path.join(out, 'source');
const OFF_LIMITS = /openstax|medlineplus\.gov\/ency/i; // books we may not use; notes that say so stay out as well
const NOT_FOR_BUILDING =
  /(^|\/)(tmp|now[^/]*|backup|critics|cache|audits?[^/]*|shots|workflows|desk|references|pictures|review|plan-tests|heart-mockup|__pycache__|ta2|atlas-first-look|shapes|packed)(\/|$)|(^|\/)(audit|maker-report|ta2|changed|next-look|facts-check-results)\.json$|(^|\/)(PAUSED-state\.md|cleaned-[^/]*|check_copies\.py|shots\.py)$/;
const KEPT = /\.(py|mjs|sh|json|md|txt|env|swift|patch)$/;
const MODEL = /^models\/body\/.*\.(glb|npz)$/; // shapes made here, on which the body is built
const adapt = (file, words) => {
  if (file.endsWith('.check.json')) {
    // The log says what a text was before, sometimes in the words of the source. Only the day and the result go out.
    const { checked_on, entries = {} } = JSON.parse(words);
    const short = Object.fromEntries(Object.entries(entries).map(([part, said]) => [part, /^(ok|no errors? found)\.?$/i.test(String(said).trim()) ? 'ok' : 'remark']));
    const about = Object.keys(short).length ? 'The second reading of the texts beside this file. ok: nothing to say. remark: something was corrected, reworded or noted.' : 'The second reading of the texts beside this file. They were read as a whole, without a remark for each part.';
    return `${JSON.stringify({ about, checked_on, entries: short }, null, 1)}\n`;
  }
  if (file.startsWith('research/') && file.endsWith('.json')) {
    const data = JSON.parse(words);
    if (data && !Array.isArray(data) && data.issues) {
      delete data.issues; // remarks from one worker to the next
      words = `${JSON.stringify(data, null, 1)}\n`;
    }
  }
  if (file.endsWith('.md')) {
    words = words.split('\n').filter((line) => !OFF_LIMITS.test(line)).join('\n');
    words = words.replace(/^## For the team\n[\s\S]*?(?=^## |(?![\s\S]))/m, '').replace(/ ?\(?[^().;]*"For the team"[^().;]*\)?/g, ''); // notes from one worker to the next
    if (file.endsWith('names/RULE.md')) words = words.replace(/^(# [^(\n]+?) *\(.*\)$/m, '$1');
  }
  if (file.startsWith('tools/') && file !== 'tools/build_release.mjs') words = words.replaceAll('_kit', 'kit').replaceAll('_after', 'body');
  return words;
};
for (const top of ['tools', 'models/body', 'models/inside', 'models/drafts.txt', 'research/names', 'research/body/facts', 'research/body/facts-new', 'research/body/bp3d-notes', 'research/body/study.json', 'research/body/study.check.json', 'research/body/quizfacts-never.json', 'research/body/quizfacts-read.json', 'research/body/cards-more.json', 'research/body/cards-more.check.json', 'research/release/facts-read.json', 'research/body/links.json', 'research/inside', 'research/inside/ear/shapes/guide-lines.json', 'research/release/points.check.json', 'research/release/licences.json']) {
  const list = fs.statSync(at(top)).isDirectory() ? files(at(top), (rel) => NOT_FOR_BUILDING.test(rel)).map((f) => `${top}/${f}`) : [top];
  for (const f of list) {
    if (MODEL.test(f)) copy(at(f), path.join(source, f));
    else if (KEPT.test(f)) {
      write(path.join(source, f), adapt(f, text(at(f))));
      fs.chmodSync(path.join(source, f), fs.statSync(at(f)).mode);
    }
  }
}
for (const f of files(at(kit)).filter(forMakers)) write(path.join(source, 'viewer', f), text(at(kit, f)).replaceAll('_kit', 'kit').replaceAll('_after', 'body'));
// Whatever a script of the models opens in the project by its full name has to be here too, or nobody can build from this folder.
for (const f of files(source).filter((f) => /^models\/.*\.py$/.test(f)))
  for (const [, name] of text(path.join(source, f)).matchAll(/\{ROOT\}\/((?:research|models)\/[\w./-]+\.(?:json|txt))/g))
    if (fs.existsSync(at(name)) && !fs.existsSync(path.join(source, name))) fails.push(`source/${f} reads ${name}, which is not in release/source`);
copy(at('web/_fixture/index.html'), path.join(source, '_fixture/index.html')); // the empty page that every new page starts from
const ownersOnly = (f) => [path.join('review', 'message.md'), 'OWNER-TODO.md'].includes(f); // a letter and a list of the owner, not a part of the atlas
const documents = files(at('release-docs')).filter((f) => !ownersOnly(f));
for (const f of documents) copy(at('release-docs', f), path.join(source, 'release-docs', f));
copy(at('research/release/credits.json'), path.join(source, 'research/release/credits.json'));
const simplifier = 'examples/jsm/libs/meshopt_simplifier.module.js'; // the viewer does not need it, models/body/simplify.mjs does
copy(at(three, simplifier), path.join(source, 'vendor/three', simplifier));
copy(at('release-docs/licences/meshoptimizer-MIT.txt'), path.join(source, 'vendor/three/examples/jsm/libs/meshopt_simplifier.LICENSE'));
const { dependencies } = json(at('package.json'));
write(path.join(source, 'package.json'), `${JSON.stringify({ name: 'anatomy-atlas', private: true, type: 'module', dependencies }, null, 2)}\n`);

// ---- the notice inside every model ----
const credits = json(at('research/release/credits.json'));
const plain = (s) => s.replaceAll('(c)', '\u00a9');
const [, bodyLungs, bodyPlates] = credits.new.body;
const bodyShapes = `${credits.must.BodyParts3D[0]} (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html). Moved, joined or reshaped where it was used.`;
for (const f of files(source).filter((f) => f.endsWith('.glb'))) {
  const notice = `Modeled for this atlas to fit the body of BodyParts3D, and in part taken from it. ${bodyShapes}${f.endsWith('organs.glb') ? ` ${bodyLungs}` : ''} CC BY 4.0: https://creativecommons.org/licenses/by/4.0/`;
  fs.writeFileSync(path.join(source, f), withNotice(fs.readFileSync(path.join(source, f)), notice));
}
write(
  path.join(source, 'models/body/CREDITS.txt'),
  [
    'The shapes in this folder and in the folders below it (.glb, .npz) were modeled for this atlas to fit the body of BodyParts3D.',
    'Files named reshaped.npz, muscles.glb and some others hold shapes of BodyParts3D that we moved, joined or changed. Every .glb',
    'carries its credit inside (asset.copyright); an .npz cannot, so this file speaks for them.', '',
    bodyShapes, '', `organs/: ${bodyLungs}`, '', bodyPlates, '',
    'License of these files: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ (see LICENSE-MODELS.md)', '',
  ].join('\n'),
);

// ---- where the downloads come from ----
const cell = (s) => String(s ?? '').replace(/\s+/g, ' ').replaceAll('|', '/').trim();
const row = (...cells) => `| ${cells.map(cell).join(' | ')} |`;
const downloads = { build: [], look: [] };
// Where the address noted at the download leads nowhere, because that server hands out single files and not their folder.
const PLACES = {
  'research/inside/ear/shapes/iemap': 'https://github.com/pydsgz/IEMap/tree/4c3ede9cbe994bb3546044446e3b51a84efd514d/data (every .vtk file there; they are in Git LFS, so clone the repository with git lfs)',
  'research/inside/ear/shapes/membranes-in-zeta': 'nothing to fetch: made from the .vtk files of ../iemap, turned, scaled by 0.964 and bent to fit ../openear-zeta. The script for that was not kept, so the soft inner ear cannot be made again exactly',
};
let leftOut = 0;
for (const top of ['research/body', 'research/heart', 'research/inside'].filter((d) => fs.existsSync(at(d))))
  for (const f of files(at(top), (rel) => /(^|\/)(tmp|cache)(\/|$)/.test(rel)).filter((f) => path.basename(f) === 'SOURCE.json')) {
    const folder = path.posix.join(top, path.dirname(f));
    for (const s of [json(at(top, f))].flat()) {
      if (OFF_LIMITS.test(folder + JSON.stringify(s))) leftOut++;
      else if (s.title) downloads[/\/references\/|\/pictures$/.test(folder) ? 'look' : 'build'].push(row(folder, s.title, s.licence, PLACES[folder] ?? [s.download_url ?? s.file_url ?? s.url ?? s.page_url].flat()[0]));
    }
  }
const TA2 = ['mkdir -p research/names/ta2', 'for n in 1 2 3 4 5; do', '  curl -o research/names/ta2/part-$n.pdf https://cdn.dal.ca/content/dam/dalhousie/pdf/library/FIPAT/TA2/FIPAT-TA2-Part-$n.pdf', '  pdftotext -tsv research/names/ta2/part-$n.pdf research/names/ta2/part-$n.tsv', 'done', 'python3 -I tools/read_ta2.py research/names/ta2 research/names/ta2.json'];
const head = [row('Folder', 'What', 'License', 'Address'), '|---|---|---|---|'];
write(
  path.join(source, 'DOWNLOADS.md'),
  ['# Files to fetch again', '', 'None of these files is in this folder. Each has its own license; read it before you use the file.', '', '## Shapes and data that the scripts read', '', ...head, ...downloads.build, '', '## The list of anatomical names', '', 'For `tools/check_names.py`. The five PDFs of Terminologia Anatomica, second edition (FIPAT, 2019), are under CC BY-ND 4.0. `pdftotext` is part of Poppler.', '', '```', ...TA2, '```', '', '## Pictures', '', 'Looked at while modeling. The eye page also takes the pixels of two of them (see ATTRIBUTION.md); its scripts need those files.', '', ...head, ...downloads.look, ''].join('\n'),
);

// ---- the documents ----
/** The tables of research/release/assets.md: { heading: [{ column: cell }] } */
const tables = {};
let title = '';
let columns = null;
for (const line of text(at('research/release/assets.md')).split('\n')) {
  if (line.startsWith('#')) (title = line.replace(/^#+ /, '')), (columns = null);
  else if (!line.startsWith('|')) columns = null;
  else {
    const cells = line.slice(1, -1).split(/(?<!\\)\|/).map((c) => c.trim());
    if (!columns) columns = cells;
    else if (!/^-+$/.test(cells[0])) (tables[title] ??= []).push(Object.fromEntries(columns.map((c, i) => [c, cells[i]])));
  }
}
// Words that only make sense inside the project's own list are put into words for everybody.
const inner = (s) =>
  s
    .replace(/An older page says otherwise: section 6/, 'An older site of the project still names CC BY-SA 2.1 Japan: see LICENSE-MODELS.md')
    .replace(/\. Elsewhere: section 6/, '; elsewhere the term may differ')
    .replace(/ ?\(from the project's `SOURCE\.json`\)/, '')
    .replace(/; not compared byte by byte/, '')
    .replace(/^(?:same folder: )?([a-z-]+\/v[\d.]+)$/, 'https://cdn.humanatlas.io/digital-objects/ref-organ/$1/metadata.json')
    .replace(/^its GitHub LICENSE and README$/, 'https://github.com/pydsgz/IEMap')
    .replace(/\blicence\b/g, 'license')
    .replaceAll('web/', 'site/');
const reword = fs.existsSync(at('research/release/reword.json')) ? json(at('research/release/reword.json')) : [];
const stands = (r) => // is the old wording still on the page, or in the file it is made from, which is shipped too?
  JSON.stringify(manifests.get(r.page)?.parts.find((x) => x.id === r.part) ?? '').includes(JSON.stringify(r.old).slice(1, -1)) || text(at(r.made_from)).includes(JSON.stringify(r.old).slice(1, -1));
const tooClose = reword.filter(stands);
const NOT_LISTED = /^(Other small libraries inside three\.js|The \d+ posters)$/; // the first are not shipped, the second are named under "Pictures and light"
const sourceTable = (name) => {
  if (!tables[name]) fails.push(`research/release/assets.md has no table "${name}"`);
  return [row('Source', 'Where used', 'License', 'Credit line', 'Changes', 'Address'), '|---|---|---|---|---|---|', ...(tables[name] ?? []).filter((r) => !NOT_LISTED.test(r.Source)).map((r) => row(...[r.Source, r['Where used'], r.Licence, r['Credit line as asked'], r['Changes made'], r.Address].map(inner)))];
};
const shapesOf = (p) => (tables['3. Which files a visitor gets'] ?? []).find((r) => r.Page?.split(', ').includes(p))?.['Sources of shapes and pictures'];
const attribution = [
  '# Attribution', '',
  'Written by `tools/build_release.mjs` from the pages themselves and from the list of sources kept with the project. Do not edit it by hand.', '',
  'CC BY 4.0 means https://creativecommons.org/licenses/by/4.0/ throughout. HRA is the Human Reference Atlas of the HuBMAP consortium. None of the people and institutions named here has reviewed or endorsed this atlas.', '',
  '## Shapes', '', ...sourceTable('Shapes'), '',
  '## Pictures and light', '', ...sourceTable('Pictures, textures, lighting'), '', 'The pictures of the pages (`poster.jpg`) show our own models, so the credits of the page hold for them too.', '',
  '## Code, typeface and terms', '', ...sourceTable('Code, font, words'), '',
  'The license texts are in `licences/` and beside the files they belong to.', '',
  '## Page by page', '',
  'The credits as each page shows them under More, About. The sources of the facts, with address and license, stand on the page too and in its `manifest.json`; facts and sizes were taken from them, put in our own words, and no picture was taken from a modern paper or book. Some shapes were drawn anew after plates of old books; the table "Shapes" names them.' + (tooClose.length ? ` ${tooClose.length} short texts are still too close to their source and are about to be reworded.` : ''), '',
  ...pages.flatMap((p) => {
    const m = manifests.get(p);
    if (!shapesOf(p)) open.push(`research/release/assets.md, section 3, says nothing on where the shapes of "${p}" come from`);
    return [`### ${m.title} (\`${p}\`)`, '', ...(shapesOf(p) ? [`Shapes and pictures from: ${shapesOf(p)}.`, ''] : []), ...(m.credits ?? []).map((c) => `- ${c}`), `- Facts: ${m.sources.length} sources, listed on the page.`, ''];
  }),
].join('\n');
const review = json(newReview).pages;
const total = (of) => pages.reduce((n, p) => n + of(review[p]), 0);
const lists = files(source).length;
const yes = (r) => (r.second_reader.done ? `yes, ${r.second_reader.date}` : r.second_reader.date ? `${r.second_reader.date}, but ${r.second_reader.open} open` : 'no');
// Parts of the whole body that carry no mark, though their note says that a piece of them was modeled.
const unmarked = (manifests.get('body')?.parts ?? []).filter((x) => !x.standsFor && !x.pieceOf && !x.status && /\bmodel(?:ed|led)\b|\badded\b|redrawn|\bdrawn\b|rebuilt|by rule|mirror/i.test(x.note ?? ''));
const fill = {
  pages: pages.length,
  organs: pages.length - (pages.includes('body') ? 1 : 0),
  facts: total((r) => r.facts).toLocaleString('en-US'),
  measured: total((r) => r.measured).toLocaleString('en-US'),
  sourced: total((r) => r.facts - r.measured).toLocaleString('en-US'),
  open: total((r) => r.second_reader.open).toLocaleString('en-US'),
  abstract_only: (Math.round(total((r) => r.abstract_only) / 10) * 10).toLocaleString('en-US'),
  gray_1918: (Math.round(total((r) => r.gray_1918) / 10) * 10).toLocaleString('en-US'),
  sources: new Set([...manifests.values()].flatMap((m) => m.sources.map((s) => s.url))).size.toLocaleString('en-US'),
  page_list: pages.map((p) => `- ${manifests.get(p).title}${manifests.get(p).kicker ? ` (${manifests.get(p).kicker})` : ''}`).join('\n'),
  review_table: [
    row('Page', 'Facts', 'Read by a second reader', 'Only the abstract read', 'From Gray 1918', 'Reviewed by an anatomist', 'Tried with students'), '|---|---|---|---|---|---|---|',
    ...pages.map((p) => row(manifests.get(p).title, review[p].facts, yes(review[p]), review[p].abstract_only, review[p].gray_1918, review[p].anatomist ? `${review[p].anatomist.name}, ${review[p].anatomist.date}` : 'not yet', review[p].students ? review[p].students.date : 'not yet')),
  ].join('\n'),
  status_table: [
    row('Page', 'Parts', 'Schematic', 'Approximate', 'Reconstruction', 'Adjusted shape', 'False color', 'No mark'), '|---|---|---|---|---|---|---|---|',
    ...pages.map((p) => {
      const parts = manifests.get(p).parts.filter((x) => !x.standsFor && !x.pieceOf);
      const marks = ['schematic', 'approximate', 'reconstruction', 'partial', 'false-colour'];
      const other = parts.find((x) => x.status && !marks.includes(x.status));
      if (other) fails.push(`${p}, ${other.id}: the table of marks in REVIEW-STATUS.md has no column for "${other.status}"`);
      return row(manifests.get(p).title, parts.length, ...marks.map((s) => parts.filter((x) => x.status === s).length), parts.filter((x) => !x.status).length);
    }),
  ].join('\n'),
};
for (const f of documents) {
  if (!/\.(md|cff|txt)$|LICENSE$/.test(f)) { copy(at('release-docs', f), path.join(out, f)); continue; }
  write(path.join(out, f), text(at('release-docs', f)).replace(/\{\{(\w+)\}\}/g, (all, key) => (key in fill ? fill[key] : (fails.push(`release-docs/${f}: nothing to put for ${all}`), all))));
}
write(path.join(out, 'ATTRIBUTION.md'), attribution);
write(
  path.join(out, '.gitignore'),
  ['# Written by source/tools/build_release.mjs: what the steps of source/BUILD.md make or fetch.', '/source/web/', '/source/node_modules/', '/source/package-lock.json', '/source/shots/', '/source/release/', '/source/release.new/', 'tmp/', '__pycache__/', '.DS_Store', '# downloads', '/source/research/names/ta2/', '/source/research/names/ta2.json', '/source/research/body/bp3d-notes/packed/', ...'glb npz npy vtk nrrd zip tba pdf csv g0* jpg JPG png webp'.split(' ').map((end) => `/source/research/**/*.${end}`), ''].join('\n'),
);
fs.renameSync(path.join(out, 'BUILD.md'), path.join(source, 'BUILD.md'));
write(path.join(source, 'research/release/assets.md'), ['# Sources of shapes, pictures and code', '', ...['Shapes', 'Pictures, textures, lighting', 'Code, font, words'].flatMap((name) => [`### ${name}`, '', ...sourceTable(name).map((l) => l.replace(/^\| Source .*/, '| Source | Where used | Licence | Credit line as asked | Changes made | Address |')), '']), '## 3. Which files a visitor gets', '', '| Page | Sources of shapes and pictures |', '|---|---|', ...pages.map((p) => row(p, shapesOf(p) ?? '')), ''].join('\n'));
// Credits, licence and the state of the review have to travel with the site: one page, licences/index.html.
const released = (f) => text(path.join(out, f));
const SECTIONS = { 'LICENSE-MODELS.md': 'licence', LICENSE: 'code', 'ATTRIBUTION.md': 'credits', 'REVIEW-STATUS.md': 'review-status', 'KNOWN-GAPS.md': 'known-gaps', 'ACCESSIBILITY.md': 'accessibility', 'CONTRIBUTING.md': 'help' };
const TABS = { use: 'Use it', licence: 'Models and texts', code: 'Code', credits: 'Credits', 'review-status': 'What has been checked', 'known-gaps': 'Known limits', accessibility: 'Accessibility', help: 'Help', texts: 'License texts' };
const NAMES = { 'REVIEW-STATUS.md': 'What has been checked', 'KNOWN-GAPS.md': 'Known limits', 'ATTRIBUTION.md': 'Credits: whose shapes, pictures and code these are', 'LICENSE-MODELS.md': 'License of the models and texts', LICENSE: 'License of the code', 'ACCESSIBILITY.md': 'Accessibility', 'CONTRIBUTING.md': 'Report a mistake, help to make it better' };
const siteLink = (to) =>
  to.startsWith('../site/') ? to.replace('../site/', '../')
  : SECTIONS[to.replace('../', '')] ? `../licences/#${SECTIONS[to.replace('../', '')]}`
  : /(^|\/)quick\.md$/.test(to) ? '../review/' : /(^|\/)form\.md$/.test(to) ? '../review/#form' : /(^|\/)full\.md$/.test(to) ? '../review/full.html' : /(^|\/)students\.md$/.test(to) ? '../review/students.html'
  : /^(https?:|#)/.test(to) ? to : ''; // everything else is not on the site
// It looks like web/about/ and takes its stylesheet and its script. What one may do stands first, with the credit line of LICENSE-MODELS.md.
const creditLine = released('LICENSE-MODELS.md').match(/^> (.+)$/m)[1];
/** What stands under each smaller heading, folded as the known errors on the page about the atlas are. */
const folded = (page) => page.replace(/<h3 id="([^"]*)">(.*)<\/h3>\n([\s\S]*?)(?=<h3 |$)/g, '<details id="$1"><summary>$2</summary>\n$3</details>\n');
const parted = (id, title, ...lines) => `<section id="${id}">\n<h2>${title}</h2>\n${lines.join('\n')}\n</section>`;
write(
  path.join(site, 'licences/index.html'),
  `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#121214">
<title>Licenses and credits: Innerds</title>
<meta name="description" content="What you may do with the pictures, texts and models, whose work is in them, and what has been checked.">
<link rel="icon" href="../icons/icon.svg" type="image/svg+xml">
<link rel="icon" href="../icons/icon-32.png" sizes="32x32">
<link rel="apple-touch-icon" href="../icons/apple-touch-icon.png">
<link rel="manifest" href="../app.webmanifest">
<script type="module" src="../kit/offline.js"></script>
<link rel="stylesheet" href="../kit/explorer.css">
<link rel="stylesheet" href="../about/about.css">
</head>
<body class="ab-lic">
<header class="ab-head"><a class="ab-name" href="../" aria-label="Innerds, home"><em>In</em>nerds</a><a href="../about/">About</a></header>
<main>
<h1>Licenses and credits</h1>
<nav class="ab-tabs" aria-label="On this page">${Object.entries(TABS).map(([id, name]) => `<a href="#${id}">${name}</a>`).join('')}</nav>
${[
    parted(
      'use', 'Use it',
      '<p>You may print, copy, show, change and share the pictures, texts and models, also in slides and worksheets, also for money. Put this line with them, and say so if you changed something:</p>',
      html(`> ${creditLine}`),
      '<p>If you take a model, add the <a href="#credits">credits of its page</a>. The <a href="#code">code</a> is free too, under the MIT license.</p>',
      '<p>A few things belong to others and have terms of their own: <a href="#licence">Models and texts</a> lists them.</p>',
    ),
    ...Object.entries(SECTIONS).map(([f, id]) =>
      parted(
        id, NAMES[f],
        f === 'LICENSE' ? `<pre>${safe(released(f))}</pre>` : (id === 'licence' ? String : folded)(html(released(f).replace(/^# .*\n/, '').replace(/^Written by .*\n/m, ''), { link: siteLink, prefix: `${id}-` })), // the terms themselves stand open
        ...(id === 'review-status' ? ['<p><a href="../review/">For teachers of anatomy: look it over in 45 minutes</a></p>'] : []),
      ),
    ),
    parted('texts', 'License texts of the code of others', `<ul>${[...Object.values(licenceTexts), 'vendor/fonts/chivo/OFL.txt'].map((f) => `<li><a href="../${f}">${f}</a></li>`).join('')}</ul>`),
  ].join('\n')}
</main>
<script type="module" src="../about/tabs.js"></script>
</body>
</html>
`,
);
// The review pack as pages with room to write. Nothing typed there is sent or kept.
// A box prints only the lines that fit into it, so on paper its words stand in its place as plain text.
const SAID = `<script>
addEventListener('beforeprint', () => {
  for (const box of document.querySelectorAll('textarea')) {
    if (!box.nextElementSibling?.matches('.said')) box.insertAdjacentHTML('afterend', '<div class="said"></div>');
    box.nextElementSibling.textContent = box.value;
  }
});
</script>`;
const room = (rows, words = '', label = 'Your answer') => `<textarea rows="${rows}" aria-label="${label}">${words}</textarea>`;
const quick = html(released('review/quick.md').replace(/^# .*\n/, ''), { link: siteLink, tabs: true }).replaceAll('____', room(3));
const form = html(released('review/form.md').replace(/^# .*\n/, ''), { link: siteLink, tabs: true }).replace(/<pre>([\s\S]*?)<\/pre>/g, (_, words) => {
  const box = room(words.split('\n').length + 2, words, 'Remark');
  return words.startsWith('Page:') ? box.repeat(3) : box;
});
write(path.join(site, 'review/index.html'), htmlPage('Look over the atlas in 45 minutes', `<p class="no-print"><a href="../" target="_blank" rel="noopener">The atlas</a>. Nothing you type here is sent or kept. When you are done, print the page or save it as a PDF, and send that. <button type="button" onclick="print()">Print or save</button></p>\n${quick}\n<h2 id="form">Form for remarks</h2>\n${form}\n${SAID}`));
for (const name of ['full', 'students']) {
  const [first, ...rest] = released(`review/${name}.md`).split('\n');
  write(path.join(site, `review/${name}.html`), htmlPage(first.slice(2), `<p class="no-print"><a href="./">Back to the short list</a></p>\n${html(rest.join('\n'), { link: siteLink, tabs: true })}`));
}

// ---- the checks ----
for (const [p, m] of manifests) {
  const ids = new Map(m.sources.map((s) => [s.id, s]));
  for (const s of m.sources) if (!s.licence?.trim()) fails.push(`${p}: source ${s.id} has no licence`);
  for (const part of m.parts) for (const f of part.facts ?? []) if (!ids.has(f.source)) fails.push(`${p}, ${part.id}: the fact "${f.label}" has no source`);
  // Every source that assets.md names for the shapes and pictures of the page has to be named in its credits, as credits.json asks.
  const said = plain((m.credits ?? []).join(' '));
  if (!said) fails.push(`${p}: no credits`);
  const missing = (words) => {
    const lost = [];
    for (const name of (shapesOf(p) ?? '').split(', ').filter(Boolean)) {
      if (!credits.must[name]) fails.push(`research/release/credits.json does not know the source "${name}" of "${p}" (assets.md, section 3)`);
      const gone = (credits.must[name] ?? []).filter((x) => !plain(words).includes(plain(x)));
      if (gone.length) lost.push(`${name} (${gone.join('; ')})`);
    }
    return lost;
  };
  const lost = missing(said);
  if (lost.length) fails.push(`${p}: the credits of the page leave out ${lost.join(', ')}; the new line is in research/release/to-join.md`);
  // The notice inside the model says the same. If the one in web/ falls short, the copy here gets the new lines; web/ keeps the old one.
  for (const f of [m.model, m.threads?.file].filter(Boolean)) {
    const file = path.join(site, p, f);
    if (!fs.existsSync(file)) { fails.push(`${p}: ${f} is not there`); continue; }
    const data = fs.readFileSync(file);
    const notice = glbHead(data).asset.copyright;
    if (!notice || (f === m.model && missing(notice).length)) {
      fs.writeFileSync(file, withNotice(data, `${m.title}. ${(credits.new[p] ?? m.credits).join(' ')} CC BY 4.0: https://creativecommons.org/licenses/by/4.0/`));
      open.push(`web/${p}/${f}: the notice inside (asset.copyright) ${notice ? 'leaves out a source' : 'is missing'}; it was put right in release/site only`);
    }
  }
}
for (const f of files(out).filter((f) => f.endsWith('.glb'))) if (!glbHead(fs.readFileSync(path.join(out, f))).asset.copyright) fails.push(`${f} has no copyright notice inside (asset.copyright)`);
const shown = text(path.join(out, 'ATTRIBUTION.md'));
for (const [p, m] of manifests) for (const c of m.credits ?? []) if (!shown.includes(c)) fails.push(`${p}: a credit is missing in ATTRIBUTION.md: ${c.slice(0, 60)}`);

const user = os.userInfo().username;
let person = '';
try { person = execFileSync('id', ['-F'], { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim(); } catch { /* only a Mac knows the full name */ }
const PATHS = [os.homedir(), user, person].filter((s) => s.length > 3).map((s) => Buffer.from(s));
const PRIVATE = /\/Users\/|\/private\/(tmp|var)|\/var\/folders|scratch-workspaces|scratchpad|claude-\d{3}|~\/(Library|Desktop|Documents)/;
const keepOut = fs.existsSync(at('research/release/words-to-keep-out.txt')) ? text(at('research/release/words-to-keep-out.txt')).split('\n').map((w) => w.trim()).filter(Boolean) : []; // one on each line
const EMAIL = /[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z][A-Za-z0-9.-]+/g;
const all = files(out);
let bytes = 0;
const size = {};
const count = {};
let largest = ['', 0];
for (const f of all) {
  const data = fs.readFileSync(path.join(out, f));
  const top = f.includes('/') ? f.split('/')[0] : 'documents';
  bytes += data.length;
  size[top] = (size[top] ?? 0) + data.length;
  count[top] = (count[top] ?? 0) + 1;
  if (data.length > largest[1]) largest = [f, data.length];
  const rest = Buffer.from([REPORTS, MAIL, OWNER].filter(Boolean).reduce((s, own) => s.replaceAll(own, ''), data.toString('latin1')), 'latin1'); // the owner's name and address for reports are meant to be read
  for (const p of PATHS) if (rest.includes(p)) fails.push(`${f}: names this computer's user or home folder`);
  if (/\.(glb|npz|jpg|hdr|woff2|wasm)$/.test(f)) continue;
  const words = data.toString('utf8');
  if (f.endsWith('build_release.mjs')) continue; // it names what it looks for
  if (PRIVATE.test(words)) fails.push(`${f}: a path of this computer: ${words.match(PRIVATE)[0]}`);
  if (OFF_LIMITS.test(words)) fails.push(`${f}: names OpenStax or the MedlinePlus encyclopedia`);
  for (const mail of f.includes('/vendor/') ? [] : new Set((words.match(EMAIL) ?? []).map((m) => m.replace(/\.+$/, '')))) // in the files of others their authors name themselves
    if (![REPORTS, MAIL].includes(mail) && !mail.endsWith('.js') && !mail.includes('matrix_world@')) fails.push(`${f}: an email address: ${mail}`);
  for (const word of keepOut) if (words.toLowerCase().includes(word.toLowerCase())) open.push(`${f}: says "${word}", which research/release/words-to-keep-out.txt wants out`);
  if (/^site\/.*\.(html|css)$/.test(f) && /\ssrc="https?:|<link(?! rel="canonical")[^>]*https?:|url\(['"]?https?:/.test(words)) fails.push(`${f}: loads something from another server`);
}

const counted = json(path.join(site, 'subjects.json')).subjects;
for (const p of pages) if (counted.find((s) => s.id === p)?.facts !== review[p].facts) open.push(`web/subjects.json counts the facts of "${p}" as they were before: run node tools/build_review.mjs, then node tools/build_gallery.mjs`);
const findable = new Map(Object.entries(json(path.join(site, 'search.json')).parts).map(([p, rows]) => [p, JSON.stringify(rows).toLowerCase()]));
for (const [p, m] of manifests) {
  const lost = m.parts.map((x) => x.name.toLowerCase()).filter((name) => ![name, name.replace(/\b(left|right) /, '')].some((n) => findable.get(p)?.includes(JSON.stringify(n).slice(1, -1))));
  if (lost.length) open.push(`web/search.json does not find ${new Set(lost).size} parts of "${p}" (${lost[0]}): run node tools/build_search.mjs body`);
}
for (const s of counted) if (!pages.includes(s.id)) fails.push(`subjects.json lists "${s.id}", which is not shipped`);
for (const p of pages) if (review[p].second_reader.open) open.push(`${p}: ${review[p].second_reader.open} facts have no record of a second reading`);
const kitWords = files(path.join(site, 'kit')).filter((f) => f.endsWith('.js')).map((f) => text(path.join(site, 'kit', f))).join('\n');
if (!/href="\.\.\/licences\/"/.test(text(path.join(site, 'about/index.html')))) fails.push('web/about/index.html has no link to licences/, where the credits and licences stand');
for (const p of pages) if (p !== 'body' && !text(path.join(site, 'index.html')).includes(`href="${p}/"`)) fails.push(`the home page, web/index.html, has no link to ${p}/`);
if (!/\.\.\/licences\//.test(kitWords)) fails.push(`${kit}/more.js, About: no link to ../licences/, so the pages do not lead to CC BY 4.0 and the full credits`);
// The front page and the pages may not claim more than review.json knows.
const stillOpen = total((r) => r.second_reader.open);
const { note = '' } = json(path.join(site, 'subjects.json'));
if (stillOpen && !note.includes(`${stillOpen} are still open`)) fails.push(`web/subjects.json: the note of the front page says "${note}", but ${stillOpen} facts are open; new wording in research/release/to-join.md (tools/build_gallery.mjs)`);
if (pages.some((p) => !review[p].anatomist) && !/Not yet reviewed by an anatomist/.test(note)) fails.push('web/subjects.json: the note of the front page does not say "Not yet reviewed by an anatomist"');
if (stillOpen && /Facts checked/.test(kitWords)) fails.push(`${kit}/more.js (About) and part.js (citation): "Facts checked" with a date also stands on pages with open facts; new wording in research/release/to-join.md`);
for (const [p, m] of manifests)
  for (const n of m.notes ?? []) {
    if (/(every|each|all)\b[^.]*\b(descriptions?|facts?|texts?)\b[^.]*(checked|compared|read)/i.test(n) && !review[p].second_reader.done) fails.push(`${p}: a note says that everything was checked, but ${review[p].second_reader.open} facts are open: "${n.slice(0, 80)}"`);
    if (/No physician or teacher has reviewed/.test(n) && review[p].anatomist) fails.push(`${p}: the note says that no teacher has looked at the page, but review.json names one`);
  }
for (const [p, m] of manifests) if (m.checked && !(m.notes ?? []).some((n) => /also with AI\. No physician or teacher has reviewed/.test(n)) && !review[p].anatomist) fails.push(`${p}: no note under About says that both readers are AI agents and that no physician or teacher has looked yet (make_manifest.py)`);
// Every link of the documents into the atlas has to lead to a page, and to a part, group or system that is there.
const groups = json(path.join(site, 'study.json')).groups;
for (const f of all.filter((f) => !f.startsWith('site/') && f.endsWith('.md')))
  for (const [link, p, search = ''] of text(path.join(out, f)).matchAll(/site\/([a-z-]+)\/(\?[^)\s`>]*)?/g)) {
    const m = manifests.get(p);
    if (!m) {
      if (!fs.existsSync(path.join(site, p))) fails.push(`${f}: ${link} leads to no page`);
      continue;
    }
    const known = { part: [...m.parts, ...(m.points ?? [])], on: [...(m.systems ?? []), ...(m.groups ?? [])], system: m.systems ?? [], group: groups.filter((g) => (g.page ?? 'body') === p) };
    for (const [word, value] of new URLSearchParams(search))
      for (const id of value.split(',')) if (known[word] && !known[word].some((x) => x.id === id)) fails.push(`${f}: ${link}: there is no ${word} "${id}" on this page`);
  }
if (fs.existsSync(at('research/release/licences.json'))) {
  const vague = json(at('research/release/licences.json')).rows.filter((r) => manifests.get(r.file.split('/')[1])?.sources.some((s) => s.id === r.id && s.licence === r.old));
  if (vague.length) open.push(`${vague.length} licence lines of sources are still vague: put in the "new" of research/release/licences.json`);
}
for (const r of tooClose) (r.kind === 'copied' ? fails : open).push(`${r.page}, ${r.part}, ${r.field}: ${r.kind === 'copied' ? 'copied from its source' : 'close to its source'}, new wording in research/release/reword.json (made from ${r.made_from})`);
if (unmarked.length) open.push(`body: ${unmarked.length} parts carry no mark, though their note says that a piece was modeled (${unmarked.slice(0, 3).map((x) => x.id).join(', ')} ...); see research/release/to-join.md`);
for (const f of all.filter((f) => !f.includes('/') && f.endsWith('.md'))) if (/This is a draft/.test(released(f))) open.push(`${f} still says "This is a draft": the owner has to confirm it`);
const called = kitWords.match(/\bNAME = '([^']+)'/)?.[1];
const titled = released('README.md').match(/^# (.+)/)[1];
if (called !== titled) open.push(`the pages call the atlas "${called}" (${kit}/atlas.js), README.md and CITATION.cff "${titled}": the owner chooses one name`);
if (/^license(-url)?:/m.test(released('CITATION.cff')) && !/^license: MIT/m.test(released('CITATION.cff'))) fails.push('CITATION.cff: name no licence there, or MIT alone; a list would mean that anyone may choose');
for (const [word, value, what] of [['OWNER', OWNER, 'who runs the atlas'], ['REPORTS', REPORTS, 'where to write about an error'], ['SITE', SITE, 'its address on the web, without which a shared link shows no picture']]) if (!value) open.push(`${word} in ${kit}/atlas.js is empty (${what}): the owner fills it in`);
const gaps = all.filter((f) => !f.includes('/') && /\.(md|cff)$|^LICENSE$/.test(f) && f !== 'REVIEW-STATUS.md').flatMap((f) => [...text(path.join(out, f)).matchAll(/\[(?:the owner|name|address|date|year|version|link|who)[^\]\n]*\](?!\()/g)].map((x) => x[0]));
if (gaps.length) open.push(`${gaps.length} places in square brackets wait for the owner (release-docs/OWNER-TODO.md): ${[...new Set(gaps)].join(' ')}`);

// Can a stranger build a model from release/source? The lymph node needs no download, so it is the one that is tried.
if (tryIt) {
  const lab = fs.mkdtempSync(path.join(os.tmpdir(), 'atlas-'));
  const run = (command) => execFileSync('/bin/zsh', ['-e', '-c', command], { cwd: path.join(lab, 'source'), stdio: ['ignore', 'pipe', 'pipe'], timeout: 540000 });
  try {
    for (const f of ['source', 'site']) execFileSync('cp', ['-cR', path.join(out, f), path.join(lab, f)]);
    run('cp -R ../site web; cp viewer/* web/kit/; cp -R vendor/ web/vendor/; cp -R _fixture web/; rm web/lymph-node/model.glb');
    fs.symlinkSync(at('node_modules'), path.join(lab, 'source/node_modules')); // in place of npm install
    run('models/inside/lymph-node/make.sh && models/inside/build.sh lymph-node && test -s web/lymph-node/model.glb && node tools/check_subject.mjs lymph-node --no-browser');
    console.log('The lymph node was built from release/source.');
  } catch (e) {
    fails.push(`the lymph node cannot be built from release/source: ${String(e.stderr || e.stdout || e.message).trim().split('\n').slice(-3).join(' / ')}`);
  } finally {
    fs.rmSync(lab, { recursive: true, force: true });
  }
}

const mb = (n) => `${(n / 1e6).toFixed(1)} MB`;
const report = [
  `${pages.length} pages: ${pages.join(', ')}`,
  `Size: ${mb(bytes)} in ${all.length} files (${Object.entries(size).map(([k, n]) => `${k} ${mb(n)} in ${count[k]}`).join(', ')}); largest file ${largest[0]}, ${mb(largest[1])}`,
  `Downloads named, not included: ${downloads.build.length} for building, ${downloads.look.length} pictures; left out of the list as off limits: ${leftOut}`,
  '', `FAIL (${fails.length})`, ...fails.map((x) => `- ${x}`), '', `OPEN before publishing (${open.length})`, ...open.map((x) => `- ${x}`), '',
].join('\n');
write(path.join(out, 'CHECK.txt'), report);
fs.rmSync(goal, { recursive: true, force: true });
fs.renameSync(out, goal);
console.log(report);
process.exit(fails.length || (publish && open.length) ? 1 : 0);
