#!/usr/bin/env node
// Start a subject's page folder:  node tools/new_subject.mjs <id> "<Title>"
// Writes web/<id>/index.html (the same page every subject uses). The manifest, model and poster come from the build.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const [id, title] = process.argv.slice(2);
if (!id || !/^[a-z0-9][a-z0-9-]*$/.test(id)) {
  console.error('usage: node tools/new_subject.mjs <id> "<Title>"   (id: lower-case letters, digits, hyphens)');
  process.exit(2);
}
const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'web');
const page = fs.readFileSync(path.join(web, '_fixture', 'index.html'), 'utf8').replace('<title>Test object</title>', `<title>${(title ?? id).replace(/[<&]/g, '')}</title>`);
fs.mkdirSync(path.join(web, id), { recursive: true });
fs.writeFileSync(path.join(web, id, 'index.html'), page);
console.log(`wrote web/${id}/index.html; when manifest and poster are there: node tools/build_share.mjs ${id}, node tools/build_pages.mjs`);
