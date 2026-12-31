// Step 2 of the body: thin every shape until its surface has moved by no more than a set distance, and no further.
// The distance is a share of how thick the shape is, so that a fine vessel stays round, up to a ceiling for the
// large ones. The points that stay are original points, so each keeps the direction its finely sculpted surface had.
//
//   node models/body/simplify.mjs models/body/tmp [--most 0.9] [--least 0.05] [--round 0.17] [--bend 0.8] [--tint 0]
//
//   --most   the ceiling, in mm          --least   the floor, in mm
//   --round  the share of a shape's thickness
//   --bend   how many mm of moving it is worth to keep a surface from turning by one radian
//   --tint   points stay where one tissue turns into the other (t in arrays.py) by more than this share from one point
//            to the next: it keeps the edge of a tendon as it was drawn. 0 thins there as anywhere else.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const { MeshoptSimplifier: M } = await import(path.join(HERE, '../../web/vendor/three/examples/jsm/libs/meshopt_simplifier.module.js'));
await M.ready;
const dir = path.resolve(process.argv[2]);
const opt = { most: 0.9, least: 0.05, round: 0.17, bend: 0.8, tint: 0 };
for (let i = 3; i < process.argv.length; i += 2) opt[process.argv[i].slice(2)] = Number(process.argv[i + 1]);
const load = (name, T) => new T(fs.readFileSync(`${dir}/${name}`).buffer.slice(0));
const [V, N, H, T, F] = [load('v.bin', Float32Array), load('n.bin', Float32Array), load('h.bin', Float32Array), load('t.bin', Float32Array), load('f.bin', Uint32Array)];
const [D, U] = [load('d.bin', Float32Array), load('u.bin', Float32Array)];
const index = JSON.parse(fs.readFileSync(`${dir}/welded.json`));
// Large, smooth or mostly hidden things can take more; what one looks at closely, less.
const LEEWAY = { skin: 2.2, brain: 0.4, hypothalamus: 0.12, bone: 0.6, tooth: 0.25, cartilage: 0.3, bursa: 0.3, airway: 0.3, cerebellum: 0.03, brainstem: 0.12, sclera: 0.05, iris: 0.05, cornea: 0.05, pupil: 0.05 };
for (const organ of ['lung', 'gland', 'thymus', 'thyroid', 'tonsil', 'salivary']) LEEWAY[organ] = 0.3;
for (const organ of ['heart', 'liver', 'spleen', 'kidney', 'adrenal', 'pancreas', 'tongue', 'esophagus', 'stomach', 'duodenum', 'bowel', 'bowel2', 'colon', 'rectum', 'bladder']) LEEWAY[organ] = 0.4;
const FINER = { ears: 0.12, 'skin-ears': 0.1, FJ3145: 0.12, FJ3147: 0.12, 'left-renal-vein:trunk': 0.15, 'left-parotid-gland': 0.11, 'right-parotid-gland': 0.11, 'left-zygomaticus-major': 0.05, 'left-zygomaticus-minor': 0.05, 'right-zygomaticus-major': 0.05, 'right-zygomaticus-minor': 0.05, 'nose-cartilages': 0.12, 'left-maxilla': 0.135, 'right-maxilla': 0.135, 'left-parietal-bone': 0.135, 'right-parietal-bone': 0.135, mandible: 0.135, FJ1464: 0.22, 'anal-sphincter': 0.15, 'perineal-muscles': 0.15, urethra: 0.15, rectum: 0.2,
  FJ3513: 0.12, FJ3525: 0.12, FJ3606: 0.12, FJ3610: 0.12, 'left-iliac-veins:trunk': 0.15, 'right-iliac-veins:trunk': 0.15, 'brachiocephalic-artery:trunk': 0.2, 'right-carotid-artery:trunk': 0.2, 'right-subclavian-artery:trunk': 0.2,
  'aorta:trunk': 0.2, 'left-femoral-artery:trunk': 0.2, 'right-femoral-artery:trunk': 0.2, 'pelvis-vessels:aorta:0': 0.2, 'pelvis-vessels:left-iliac-arteries:3': 0.2, 'pelvis-vessels:right-iliac-arteries:9': 0.2, FJ3511: 0.1, FJ3529: 0.1, FJ1971: 0.1, FJ1936: 0.1, FJ2221: 0.1, FJ2222: 0.1, FJ2273: 0.1, FJ2274: 0.1, FJ2250: 0.1, FJ2302: 0.1, FJ3512: 0.1, FJ3605: 0.1, FJ3604: 0.1, FJ3614: 0.1, // a ceiling of its own, in mm: these fold at the usual one
  ...Object.fromEntries(['left', 'right'].flatMap((s) => [[`${s}-sciatic-nerve`, 0.15], [`${s}-tibial-nerve`, 0.3], [`${s}-common-fibular-nerve`, 0.3], [`${s}-patellar-ligament`, 0.15], [`${s}-extensor-digitorum`, 0.15], [`${s}-flexor-digitorum-superficialis`, 0.12], [`${s}-flexor-digitorum-profundus`, 0.12], [`${s}-flexor-pollicis-longus`, 0.12], [`${s}-platysma`, 0.14], [`${s}-ankle-retinacula`, 0.2],
    ...Object.entries({ 0.05: 'iliofemoral-ligament pubofemoral-ligament ischiofemoral-ligament hip-joint-capsule', // coarser, the seams between them turn ragged
      0.07: 'glenoid-labrum', 0.08: 'alar-ligament temporomandibular-ligament sphenomandibular-ligament stylomandibular-ligament', 0.1: 'suprapatellar-bursa prepatellar-bursa infrapatellar-bursa',
      0.15: 'anterior-cruciate-ligament posterior-cruciate-ligament medial-meniscus lateral-meniscus', 0.18: 'tibial-collateral-ligament fibular-collateral-ligament',
      0.195: 'coracoclavicular-ligament coracoacromial-ligament coracohumeral-ligament acromioclavicular-ligament glenohumeral-capsule', 0.199: 'ulnar-collateral-ligament radial-collateral-ligament annular-ligament',
      0.2: 'anterior-talofibular-ligament posterior-talofibular-ligament calcaneofibular-ligament deltoid-ligament anterior-tibiofibular-ligament posterior-tibiofibular-ligament plantar-calcaneonavicular-ligament sacrotuberous-ligament sacrospinous-ligament inguinal-ligament anterior-sacroiliac-ligament posterior-sacroiliac-ligament ligament-of-head-of-femur',
    }).flatMap(([mm, ids]) => ids.split(' ').map((id) => [`${s}-${id}`, Number(mm)]))])),
  'anterior-longitudinal-ligament': 0.182, 'supraspinous-ligament': 0.182, 'transverse-ligament-of-atlas': 0.08,
  ...Object.fromEntries(['aorta-of-the-belly', 'aorta-of-the-testes', 'aorta-of-the-chest', 'vena-cava-of-the-kidneys', 'vena-cava-of-the-liver', 'vena-cava-of-the-testes', 'vena-cava-of-the-chest'].map((p) => [p, 0.12])) }; // and their cut rims should be round
// Where the end of a tendon dips into bone or muscle, the line between the two would come out as a saw edge if both were thin
// there: [x, y, z, radius, ceiling], all in mm, on both sides of the body, for every shape of muscle, tendon or bone there.
const SEAMS = [[104, -92, 337, 19, 0.15], [116, -62, 348, 14, 0.15], [58, -32, -44, 19, 0.15], [58, -108, -24, 12, 0.15], [306, -153, 763, 12, 0.07], [0, -20, 942, 24, 0.12], [135, -46, 1068, 30, 0.2]];
const HALF = /-(orbicularis-oris|epicranial-aponeurosis)$/; // cut along the midline: the two rims stay as they are, so that they meet
const FACE = /frontal|parietal|occipital|temporal-bone|sphenoid|ethmoid|maxilla|mandible|zygomatic|nasal|lacrimal|palatine|vomer/; // the skull

const out = {};
const [vs, ns, hs, ts, ds, us, fs_] = [[], [], [], [], [], [], []];
let [atV, atF] = [0, 0];
const totals = {};
for (const [id, s] of Object.entries(index)) {
  const v = V.subarray(s.v[0] * 3, (s.v[0] + s.v[1]) * 3);
  const n = N.subarray(s.v[0] * 3, (s.v[0] + s.v[1]) * 3);
  const f = F.subarray(s.f[0] * 3, (s.f[0] + s.f[1]) * 3);
  const half = s.volume / s.area; // for a sheet, half its thickness; for a tube, half its radius
  const most = FINER[id] ?? (id.startsWith('vessel-mends:') ? 0.1 : FINER[s.part]) ?? opt.most * (LEEWAY[s.material] ?? 1) * (FACE.test(s.part) ? 0.5 : 1);
  const flat = /intercostal-muscles/.test(s.part) ? 2 : 1; // thin sheets between the ribs, mostly covered
  const error = Math.max(opt.least / 1000, Math.min(most / 1000, opt.round * 2 * half * flat));
  const bend = (opt.bend * (s.material === 'bone' ? 1.6 : 1)) / flat / 1000 / M.getScale(v, 3);
  const t = T.subarray(s.v[0], s.v[0] + s.v[1]);
  const tinted = opt.tint > 0 && !s.soft && t.some((x) => x !== t[0]);
  const cut = HALF.test(s.part);
  const stays = tinted || cut ? new Uint8Array(t.length) : null;
  for (let i = 0; cut && i < t.length; i++) if (Math.abs(v[3 * i]) < 1e-5) stays[i] = 1;
  for (let i = 0; tinted && i < f.length; i++) {
    const [a, b] = [f[i], f[i % 3 < 2 ? i + 1 : i - 2]];
    if (Math.abs(t[a] - t[b]) > opt.tint) stays[a] = stays[b] = 1;
  }
  const thin = (f, stays, error) => M.simplifyWithAttributes(f, v, 3, n, 3, [bend, bend, bend], stays, 0, error, ['ErrorAbsolute'])[0];
  const seams = /muscle|tendon|ligament|bone/.test(s.material) ? SEAMS : id === 'FJ2810' ? [[74, -83, 1513, 38, 0.1]] : []; // the skin around the ears: across long triangles the edge of the bowl would shade the head
  const fine = new Float32Array(t.length); // the ceiling near a seam
  for (const [x, y, z, r, mm] of seams) for (let i = 0; i < t.length; i++) if (Math.hypot(Math.abs(v[3 * i]) * 1000 - x, v[3 * i + 1] * 1000 - y, v[3 * i + 2] * 1000 - z) < r) fine[i] = mm;
  let thinned = thin(f, fine.some((x) => x) ? Uint8Array.from(fine, (x, i) => (x || stays?.[i] ? 1 : 0)) : stays, error);
  for (const mm of new Set(fine)) if (mm) thinned = thin(thinned, Uint8Array.from(fine, (x, i) => (x !== mm || stays?.[i] ? 1 : 0)), Math.min(error, mm / 1000));
  const seen = new Set(); // where a sheet has folded flat, one triangle can come out twice
  const kept = [];
  for (let i = 0; i < thinned.length; i += 3) {
    const key = thinned.slice(i, i + 3).sort().join();
    if (!seen.has(key)) kept.push(thinned[i], thinned[i + 1], thinned[i + 2]);
    seen.add(key);
  }
  const place = new Map();
  const tris = Uint32Array.from(kept, (i) => place.get(i) ?? (place.set(i, place.size), place.size - 1));
  const from = [...place.keys()];
  out[id] = { part: s.part, material: s.material, v: [atV, from.length], f: [atF, tris.length / 3] };
  vs.push(Float32Array.from(from.flatMap((i) => [v[3 * i], v[3 * i + 1], v[3 * i + 2]])));
  ns.push(Float32Array.from(from.flatMap((i) => [n[3 * i], n[3 * i + 1], n[3 * i + 2]])));
  hs.push(Float32Array.from(from, (i) => H[s.v[0] + i]));
  ts.push(Float32Array.from(from, (i) => T[s.v[0] + i]));
  ds.push(Float32Array.from(from.flatMap((i) => [0, 1, 2].map((k) => D[3 * (s.v[0] + i) + k]))));
  us.push(Float32Array.from(from.flatMap((i) => [0, 1].map((k) => U[2 * (s.v[0] + i) + k]))));
  fs_.push(tris);
  atV += from.length;
  atF += tris.length / 3;
  const sum = (totals[s.material] ??= [0, 0]);
  sum[0]++;
  sum[1] += tris.length / 3;
}
const save = (name, list) => fs.writeFileSync(`${dir}/${name}`, Buffer.concat(list.map((a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength))));
save('v2.bin', vs);
save('n2.bin', ns);
save('h2.bin', hs);
save('t2.bin', ts);
save('d2.bin', ds);
save('u2.bin', us);
save('f2.bin', fs_);
fs.writeFileSync(`${dir}/simple.json`, JSON.stringify(out));
console.log(`SIMPLIFIED to ${atV} points, ${atF} triangles`, JSON.stringify(opt));
console.log(Object.entries(totals).sort((a, b) => b[1][1] - a[1][1]).map(([k, [c, t]]) => `${k} ${c}: ${t}`).join('; '));
