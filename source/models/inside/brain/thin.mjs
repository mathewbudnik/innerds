// Thin the sheets of a surface each by itself, with some points held fast, so that sheets which share an edge still
// share it afterwards.   node models/inside/brain/thin.mjs <name>     reads tmp/<name>.{v,n,f,lock}.bin and .json, writes .f2.bin, .f2.json
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const { MeshoptSimplifier: M } = await import(path.join(HERE, '../../../web/vendor/three/examples/jsm/libs/meshopt_simplifier.module.js'));
await M.ready;
const at = `${HERE}/tmp/${process.argv[2]}`;
const load = (end, T) => new T(Uint8Array.from(fs.readFileSync(`${at}.${end}.bin`)).buffer);
const [V, N, F, L] = [load('v', Float32Array), load('n', Float32Array), load('f', Uint32Array), load('lock', Uint8Array)];
const out = [];
const sheets = [];
let total = 0;
for (const { from, count, error, bend } of JSON.parse(fs.readFileSync(`${at}.json`))) {
  const f = F.subarray(from * 3, (from + count) * 3);
  // only the points this sheet uses, so that the scale of the attributes is its own
  const place = new Map();
  const tri = Uint32Array.from(f, (i) => place.get(i) ?? (place.set(i, place.size), place.size - 1));
  const back = Uint32Array.from(place.keys());
  const pick = (a, k) => { const b = new Float32Array(back.length * k); back.forEach((i, j) => { for (let c = 0; c < k; c++) b[j * k + c] = a[i * k + c]; }); return b; };
  const v = pick(V, 3);
  const w = bend / M.getScale(v, 3);
  const [t] = M.simplifyWithAttributes(tri, v, 3, pick(N, 3), 3, [w, w, w], Uint8Array.from(back, (i) => L[i]), 0, error, ['ErrorAbsolute']);
  out.push(Uint32Array.from(t, (i) => back[i]));
  sheets.push(t.length / 3);
  total += t.length / 3;
}
fs.writeFileSync(`${at}.f2.bin`, Buffer.concat(out.map((a) => Buffer.from(a.buffer))));
fs.writeFileSync(`${at}.f2.json`, JSON.stringify(sheets));
console.log(`THINNED ${process.argv[2]}: ${F.length / 3} to ${total} triangles`);
