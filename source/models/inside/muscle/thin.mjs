// Thin surfaces.   node thin.mjs <jobs.json>     jobs: [[files, error in mm, weight of its normals in mm, weight of its second color in mm], ...]; reads <files>.{v,n,f}.bin, writes .out.bin
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const { MeshoptSimplifier: M } = await import(path.join(HERE, '../../../web/vendor/three/examples/jsm/libs/meshopt_simplifier.module.js'));
await M.ready;
for (const [at, error, bend, tint] of JSON.parse(fs.readFileSync(process.argv[2]))) {
  const load = (end, T) => new T(Uint8Array.from(fs.readFileSync(`${at}.${end}.bin`)).buffer);
  const [v, n, f] = [load('v', Float32Array), load('n', Float32Array), load('f', Uint32Array)];
  const scale = M.getScale(v, 3);
  const [t] = M.simplifyWithAttributes(f, v, 3, n, 4, [bend / scale, bend / scale, bend / scale, tint / scale], null, 0, error, ['ErrorAbsolute', 'LockBorder']);
  fs.writeFileSync(`${at}.out.bin`, Buffer.from(t.buffer, t.byteOffset, t.byteLength));
}
