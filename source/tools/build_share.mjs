#!/usr/bin/env node
// Make the pictures that are shown when somebody shares a page, from its poster.jpg with its name beside it (1200 x 630, share.jpg),
// and the icons in web/icons/ from icon.svg. Needs Chrome.
//   node tools/build_share.mjs [page ...]     without a page: all of them, web/share.jpg and the icons
// The three pages on the pelvis and the reproductive organs get none: tools/build_pages.mjs gives them the picture of the whole body.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { NAME } from '../web/kit/atlas.js';

const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const wanted = process.argv.slice(2);
const inside = (file, type) => `data:${type};base64,${fs.readFileSync(path.join(web, file)).toString('base64')}`;
const safe = (s) => s.replaceAll('&', '&amp;').replaceAll('<', '&lt;');
const GENERAL = ['body', 'female', 'female-pelvis', 'male'];
const { subjects } = JSON.parse(fs.readFileSync(path.join(web, 'subjects.json'), 'utf8'));

const browser = await chromium.launch({ channel: 'chrome', headless: true });
const page = await browser.newPage();
const draw = async (file, title, line, poster) => {
  await page.setViewportSize({ width: 1200, height: 630 });
  await page.setContent(`<style>
    @font-face { font-family: Chivo; font-weight: 100 900; src: url(${inside('vendor/fonts/chivo/chivo-latin.woff2', 'font/woff2')}); }
    body { margin: 0; background: #121214; color: #f2f2f3; font-family: Chivo; }
    img { position: absolute; right: -20px; height: 630px; }
    div { position: absolute; left: 64px; top: 0; bottom: 0; width: 470px; /* "The human ear" takes two lines: in one it would reach the model */ display: flex; flex-direction: column; justify-content: center; }
    b { font-size: 68px; line-height: 72px; font-weight: 600; letter-spacing: -0.01em; }
    span { margin-top: 24px; font-size: 32px; line-height: 40px; color: #b9b9be; }
  </style><img src="${inside(poster, 'image/jpeg')}"><div><b>${safe(title)}</b><span>${safe(line)}</span></div>`);
  await page.evaluate(() => Promise.all([document.fonts.ready, document.images[0].decode()]));
  let quality = 90;
  let picture;
  do picture = await page.screenshot({ type: 'jpeg', quality });
  while (picture.length > 200_000 && (quality -= 5) > 40);
  fs.writeFileSync(path.join(web, file), picture);
  console.log(`${file}: ${Math.round(picture.length / 1000)} KB`);
};
/** The picture of the home page: its first two fields, the name and the heart. */
const drawHome = async () => {
  await page.setViewportSize({ width: 1200, height: 630 });
  await page.setContent(`<style>
    @font-face { font-family: Chivo; font-weight: 100 900; src: url(${inside('vendor/fonts/chivo/chivo-latin.woff2', 'font/woff2')}); }
    body { margin: 0; background: linear-gradient(to right, #ffd447 800px, #a9d4f5 0); color: #17172b; font-family: Chivo; overflow: hidden; }
    b { position: absolute; left: 44px; top: 128px; font-size: 166px; line-height: 0.8; font-weight: 900; letter-spacing: -0.055em; white-space: nowrap; }
    em { display: inline-block; margin-right: 0.08em; padding: 0.13em 0.1em 0.12em; background: #c62f1d; color: #fff; font-style: normal; }
    p { position: absolute; left: 46px; top: 340px; margin: 0; font-size: 44px; line-height: 50px; font-weight: 750; letter-spacing: -0.02em; }
    span { position: absolute; left: 46px; top: 412px; font-size: 30px; line-height: 40px; }
    img { position: absolute; left: 752px; top: 24px; height: 582px; transform: rotate(-8deg); clip-path: polygon(0 0, 100% 0, 100% 100%, 0 100%, 0 45.9%, 10.2% 45.9%, 12.3% 43.2%, 0 43.2%); }
  </style><b><em>In</em>nerds</b><p>It’s what’s inside that counts.</p><span>The human body in 3D.<br>Free and open source.</span><img src="${inside('home/heart.webp', 'image/webp')}">`);
  await page.evaluate(() => Promise.all([document.fonts.ready, document.images[0].decode()]));
  fs.writeFileSync(path.join(web, 'share.jpg'), await page.screenshot({ type: 'jpeg', quality: 88 }));
};
if (!wanted.length) await drawHome();
for (const { id, title } of subjects) if (!GENERAL.includes(id) && (!wanted.length || wanted.includes(id))) await draw(`${id}/share.jpg`, title, NAME, `${id}/poster.jpg`);

const svg = fs.readFileSync(path.join(web, 'icons/icon.svg'), 'utf8');
const square = svg.replace(' clip-path="url(#edge)"', '').replace('0 0 512 512', '-52 -52 616 616'); // where the system cuts the shape itself, with room for that
for (const [file, size, words] of wanted.length ? [] : [['icon-32.png', 32, svg], ['icon-192.png', 192, svg], ['icon-512.png', 512, svg], ['icon-maskable.png', 512, square], ['apple-touch-icon.png', 180, square]]) {
  await page.setViewportSize({ width: size, height: size });
  await page.setContent(`<style>body { margin: 0; } svg { display: block; width: ${size}px; }</style>${words}`);
  await page.screenshot({ path: path.join(web, 'icons', file), omitBackground: true });
}
await browser.close();
