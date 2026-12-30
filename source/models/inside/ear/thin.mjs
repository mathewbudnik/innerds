// Thins one surface that is made of several pieces side by side, so that neighbors keep the same points along their border (thin.py).
//   node models/inside/ear/thin.mjs <folder with v.bin, n.bin, f.bin> <mm it may move> <mm of moving that are worth one radian of turning>
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const { MeshoptSimplifier: M } = await import(path.join(path.dirname(fileURLToPath(import.meta.url)), '../../../web/vendor/three/examples/jsm/libs/meshopt_simplifier.module.js'));
await M.ready;
const [dir, most, bend] = [process.argv[2], Number(process.argv[3]), Number(process.argv[4])];
const load = (name, T) => new T(new Uint8Array(fs.readFileSync(`${dir}/${name}`)).buffer);
const [v, n, f] = [load('v.bin', Float32Array), load('n.bin', Float32Array), load('f.bin', Uint32Array)];
const w = bend / M.getScale(v, 3);
const [kept] = M.simplifyWithAttributes(f, v, 3, n, 3, [w, w, w], load('still.bin', Uint8Array), 0, most, ['ErrorAbsolute']);
fs.writeFileSync(`${dir}/out.bin`, Buffer.from(kept.buffer, kept.byteOffset, kept.byteLength));
