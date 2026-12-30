// Thin one surface.   node thin.mjs <files> <error, mm> <weight of its normals, mm> [least triangles]     reads <files>.{v,n,f,lock}.bin, writes .out.bin
// Points that share a place but not a normal are the two sides of an edge: they move together, so no crack opens there.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const { MeshoptSimplifier: M } = await import(path.join(HERE, '../../../web/vendor/three/examples/jsm/libs/meshopt_simplifier.module.js'));
await M.ready;
const [at, error, bend, least] = [process.argv[2], +process.argv[3], +process.argv[4], +(process.argv[5] ?? 0)];
const load = (end, T) => new T(Uint8Array.from(fs.readFileSync(`${at}.${end}.bin`)).buffer);
const [v, n, f, lock] = [load('v', Float32Array), load('n', Float32Array), load('f', Uint32Array), load('lock', Uint8Array)];
const w = bend / M.getScale(v, 3);
const [t] = M.simplifyWithAttributes(f, v, 3, n, 3, [w, w, w], lock, least * 3, error, ['ErrorAbsolute']);
fs.writeFileSync(`${at}.out.bin`, Buffer.from(t.buffer, t.byteOffset, t.byteLength));
