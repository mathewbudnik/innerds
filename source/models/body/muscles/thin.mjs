// Thins one mesh for build.py with the simplifier that later thins the whole map. The points that stay are points of the
// mesh, so everything known about them still holds.
//
//   node thin.mjs <folder>     reads job.json, v.bin (points, mm), a.bin (values on the points), f.bin, pin.bin (1: the
//                              point stays); writes out.bin
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const { MeshoptSimplifier: M } = await import(path.join(HERE, '../../../web/vendor/three/examples/jsm/libs/meshopt_simplifier.module.js'));
await M.ready;
const dir = process.argv[2];
const load = (name, T) => new T(new Uint8Array(fs.readFileSync(`${dir}/${name}`)).buffer); // a small file comes in a shared buffer: copy it out
const { wide, faces, error, flags } = JSON.parse(fs.readFileSync(`${dir}/job.json`));
const [v, a, f, pin] = [load('v.bin', Float32Array), load('a.bin', Float32Array), load('f.bin', Uint32Array), load('pin.bin', Uint8Array)];
const weight = new Array(wide).fill(1 / M.getScale(v, 3)); // a.bin already says how many mm a change of 1 is worth
const [out] = M.simplifyWithAttributes(f, v, 3, a, wide, weight, pin, faces * 3, error, ['ErrorAbsolute', ...flags]);
fs.writeFileSync(`${dir}/out.bin`, Buffer.from(out.buffer, out.byteOffset, out.byteLength));
