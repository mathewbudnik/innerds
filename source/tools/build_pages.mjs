#!/usr/bin/env node
// Write what the pages say about themselves: the head of each page (title, description, picture for sharing, icons), the words of
// web/about/ with the known errors of release-docs/KNOWN-GAPS.md, the name on the home page, and web/app.webmanifest.
// The name, the owner and the addresses come from web/kit/atlas.js, the counts from the pages as they are.
//   node tools/build_pages.mjs            after a change of one of these; tools/build_release.mjs runs it too
//   node tools/build_pages.mjs --check    writes nothing, ends with 1 if a page is not as it would be written
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { MAIL, NAME, OWNER, REPORTS, SITE } from '../web/kit/atlas.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const web = path.join(root, 'web');
const text = (...p) => fs.readFileSync(path.join(root, ...p), 'utf8');
const json = (...p) => JSON.parse(text(...p));
const safe = (s) => String(s).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('"', '&quot;');
const count = (n) => n.toLocaleString('en-US');
const old = [];
const write = (file, words) => {
  const to = path.join(web, file);
  if (fs.existsSync(to) && fs.readFileSync(to, 'utf8') === words) return;
  old.push(file);
  if (!process.argv.includes('--check')) fs.writeFileSync(to, words);
};
/** Put lines between "<!-- word: ... -->" and "<!-- /word -->". */
const between = (page, word, lines) => {
  const marks = new RegExp(`( *)(<!-- ${word}: .*? -->\\n)[^]*?( *<!-- /${word} -->)`);
  if (!marks.test(page)) throw new Error(`no place for "${word}"`);
  return page.replace(marks, (_, room, start, end) => `${room}${start}${lines.filter(Boolean).map((l) => `${room}${l}\n`).join('')}${end}`);
};

// ---- the head of each page ----
const LINE = 'Turn a whole human body in 3D, tap any part to read what it is, and test yourself. Free, no account.';
const FIGURE = 'Innerds, the human body in 3D: the name on yellow, a human heart on blue.';
const GENERAL = ['female', 'female-pelvis', 'male']; // these are shared with the picture of the home page
const head = ({ dir = '', title, line, picture = 'share.jpg', alt }) => {
  const up = dir ? '../' : '';
  const image = SITE ? SITE + picture : up + picture; // most sites that show it want the full address
  return [
    `<title>${safe(title)}</title>`,
    `<meta name="description" content="${safe(line)}" />`,
    SITE && `<link rel="canonical" href="${SITE}${dir}" />`,
    '<meta property="og:type" content="website" />',
    `<meta property="og:site_name" content="${safe(NAME)}" />`,
    `<meta property="og:title" content="${safe(title)}" />`,
    `<meta property="og:description" content="${safe(line)}" />`,
    SITE && `<meta property="og:url" content="${SITE}${dir}" />`,
    `<meta property="og:image" content="${image}" />`,
    '<meta property="og:image:width" content="1200" />',
    '<meta property="og:image:height" content="630" />',
    `<meta property="og:image:alt" content="${safe(alt)}" />`,
    '<meta name="twitter:card" content="summary_large_image" />',
    `<link rel="icon" href="${up}icons/icon.svg" type="image/svg+xml" />`,
    `<link rel="icon" href="${up}icons/icon-32.png" sizes="32x32" />`,
    `<link rel="apple-touch-icon" href="${up}icons/apple-touch-icon.png" />`,
    `<link rel="manifest" href="${up}app.webmanifest" />`,
    `<script type="module" src="${up}kit/offline.js"></script>`,
  ];
};
const drafts = text('models/drafts.txt').split(/\s+/);
const pages = fs.readdirSync(web).filter((p) => !p.startsWith('_') && !drafts.includes(p) && ['manifest.json', 'poster.jpg'].every((f) => fs.existsSync(path.join(web, p, f)))).sort();
const manifests = pages.map((p) => json('web', p, 'manifest.json'));
for (const [i, p] of pages.entries()) {
  const m = manifests[i];
  const own = p !== 'body' && !GENERAL.includes(p);
  const parts = m.parts.filter((x) => !x.standsFor && !x.pieceOf).length;
  const line = p === 'body' ? LINE : `${count(parts)} parts to turn, take apart and read about. Facts name their source. Free, no account.`;
  const page = between(text('web', p, 'index.html'), 'head', head({ dir: `${p}/`, title: `${m.title} in 3D: ${NAME}`, line, ...(own ? { picture: `${p}/share.jpg`, alt: `${m.title}, as the atlas shows it.` } : { alt: FIGURE }) }));
  write(`${p}/index.html`, page);
}
write('index.html', between(text('web/index.html'), 'head', head({ title: `${NAME}: the human body in 3D`, line: LINE, alt: FIGURE })));

// ---- the page about the atlas ----
const review = Object.values(json('web/review.json').pages);
const total = (of) => count(review.reduce((n, r) => n + of(r), 0));
const sources = count(new Set(manifests.flatMap((m) => m.sources.map((s) => s.url))).size);
const unread = total((r) => r.second_reader.open);
const byAnatomist = review.filter((r) => r.anatomist).length;

const gaps = text('release-docs/KNOWN-GAPS.md');
const inline = (s) => safe(s).replace(/ ?\[REVIEW-STATUS\.md\]\([^)]*\) gives the numbers\./, ' <a href="../licences/#review-status">What has been checked</a> gives the numbers.').replace(/\[([^\]]+)\]\([^)]*\)/g, '$1');
const known = gaps.split(/^## /m).slice(1).map((section) => {
  const [title, ...lines] = section.trim().split('\n');
  let items = 0;
  const out = [];
  const list = [];
  const end = () => list.length && out.push(`<ul>${list.splice(0).map((l) => `<li>${l}</li>`).join('')}</ul>`);
  for (const line of lines.filter((l) => l.trim())) {
    const [, heading, rest] = line.match(/^\*\*(.+?):?\*\*:?\s*(.*)$/) ?? [];
    if (heading) end(), out.push(`<h3>${inline(heading)}</h3>`);
    const item = heading ? rest : line.replace(/^- /, '');
    if (!item) continue;
    list.push(inline(item[0].toUpperCase() + item.slice(1)));
    items++;
  }
  end();
  return `<details><summary>${inline(title)}<span>${items}</span></summary>${out.join('')}</details>`;
});
const address = REPORTS && `<a href="${safe(REPORTS.includes('://') ? REPORTS : `mailto:${REPORTS}`)}">${safe(REPORTS)}</a>`;
const words = [
  '<section id="what">',
  '<h2>What it is</h2>',
  `<p>${safe(NAME)} is a free, open source atlas of the human body in 3D, for students and teachers. It has ${pages.length} pages: a whole body, and ${pages.length - 1} close-ups you can look into and take apart.</p>`,
  '<p>There is no account, no ads and no tracking by us. Quiz results stay in your own browser. <a href="#teachers">For teachers and parents</a> says what the host sees.</p>',
  '<p>What it is not:</p>',
  '<ul>',
  '<li>It is not medical advice. Do not use it for diagnosis, treatment, planning an operation or emergencies. Ask a health professional.</li>',
  '<li>It is not a promise of better grades. No study has tested it.</li>',
  "<li>It is not everybody's body. The whole body is one man's, and bodies differ. A woman's organs have their own pages. The breast is not included.</li>",
  '<li>Not everything is a scan. Some parts are drawn after measurements, some by rule. Their sheet says so.</li>',
  '</ul>',
  '</section>',
  '<section id="who">',
  '<h2>Who makes it</h2>',
  `<p>${safe(NAME)} is ${safe(OWNER)}'s project. The idea, the direction and the calls on what goes in, how it looks and how it works are Mathew's. So is the rule that every fact has to name its source.</p>`,
  `<p>AI tools helped a lot along the way: with researching and writing the texts, building most of the shapes that are not from a scan, and comparing most of the facts with their sources a second time.${unread === '0' ? '' : ` For ${unread} facts there is no record of that.`} The scans, studies and books behind it all are the work of many other people. <a href="../licences/#credits">Credits</a> names them. They have not reviewed or endorsed the atlas.</p>`,
  `<p>${byAnatomist ? `An anatomist has reviewed ${byAnatomist} of the ${pages.length} pages.` : 'No anatomist, physician or teacher has reviewed it so far.'} If you are one and would like to take a look, please write to <a href="mailto:${MAIL}">${MAIL}</a>. <a href="../licences/#review-status">What has been checked</a> goes page by page.</p>`,
  '</section>',
  '<section id="sources">',
  '<h2>Sources</h2>',
  '<p>Every fact names its source. A short code stands beside it, such as M78. Under "More facts" the source follows with its address.</p>',
  `<p>${total((r) => r.facts - r.measured)} facts come from ${sources} sources: studies that measured people, open reviews, and old books such as Gray's Anatomy of 1918. Another ${total((r) => r.measured)} are about the model itself, nearly all of them sizes measured on it.</p>`,
  '<p>The shapes come from open scans and published measurements. <a href="../licences/#credits">Credits</a> names whose shapes, pictures and code these are, and <a href="../licences/">Licenses</a> what you may do with them.</p>',
  '</section>',
  '<section id="known-errors">',
  '<h2>Known limits</h2>',
  '<p>No model matches every body. Here is where this one is off or differs from the usual, what was drawn or chosen instead of measured, and what is not included, so that you know what not to rely on. There may be more that we have not spotted. Sizes were measured on the models by script and may have moved a little since.</p>',
  '<p>Found something that is not here? <a href="#report">Tell us</a>.</p>',
  `<p>Last updated ${gaps.match(/^As of ([A-Z][a-z]+ \d+, \d{4})/m)[1]}</p>`,
  ...known,
  '</section>',
  '<section id="report">',
  '<h2>Report an error</h2>',
  '<p>We can be wrong. If something does not look right to you, please say so.</p>',
  '<ol>',
  '<li>Open the part in the atlas, tap "More facts", then "Report an error" at the end. Its name and address then stand in the lines below.</li>',
  '<li>Add what is wrong, and where you read otherwise: a book with its page, or a link.</li>',
  `<li>${address ? `Send the lines to <a href="mailto:${MAIL}">${MAIL}</a>. Or open a public issue at ${address}, which needs a free GitHub account.` : 'Copy the lines and keep them. There is no address for reports yet, because the atlas is not published. It will stand here.'}</li>`,
  '</ol>',
  '<pre class="ab-lines">Part:',
  'What is wrong:',
  'Where I read otherwise:</pre>',
  '<button class="ab-copy" type="button" hidden>Copy</button>',
  '</section>',
];
const about = between(text('web/about/index.html'), 'head', head({ dir: 'about/', title: `About: ${NAME}`, line: 'What the atlas is, who makes it, where the facts come from, where the model has its limits, and how to report an error.', alt: FIGURE }));
write('about/index.html', between(about, 'words', words).replace(/^ +(What is wrong:|Where I read otherwise:)/gm, '$1'));

// ---- the atlas as an app ----
const icon = (file, size, purpose = 'any') => ({ src: `icons/${file}`, sizes: `${size}x${size}`, type: 'image/png', purpose });
write('app.webmanifest', `${JSON.stringify({
  id: './', name: NAME, short_name: NAME, description: LINE, lang: 'en', start_url: './', scope: './', display: 'standalone', background_color: '#ffd447', theme_color: '#ffd447',
  icons: [icon('icon-192.png', 192), icon('icon-512.png', 512), icon('icon-maskable.png', 512, 'maskable')],
}, null, 2)}\n`);

console.log(old.length ? `${process.argv.includes('--check') ? 'Not up to date' : 'Written'}: ${old.join(', ')}` : 'All pages are up to date.');
if (old.length && process.argv.includes('--check')) process.exit(1);
