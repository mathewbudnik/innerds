"""Find deep parts that come through the part above them as small chips, on a finished page.

    python3 tools/poke.py <page> <system> [step in mm, 1]        e.g.  body muscular

Reads web/<page>/model.glb and manifest.json. From sixteen sides a grid of rays asks which part one sees first. A chip is a
small patch of a part that is otherwise covered there: ringed by one other part, and level with it. Prints and writes
shots/poke/<page>-<system>.json: part, what it comes through, where (metres), how large (mm2), from which side it shows best.
"""
import json, os, subprocess, sys

ROOT = os.getcwd()
try:
    import bpy
except ImportError:
    bpy = None
page, system, step = (sys.argv[sys.argv.index('--') + 1:] if bpy else sys.argv[1:] + ['1'])[:3]
WORK = f'{ROOT}/shots/poke/{page}-{system}'
SIDES = [(az, el) for el, turn in ((0, 45), (40, 90), (-40, 90)) for az in range(-180, 180, turn)]

if bpy:
    import numpy as np
    from mathutils.bvhtree import BVHTree
    manifest = json.load(open(f'{ROOT}/web/{page}/manifest.json'))
    known = {s['id']: s for s in manifest.get('systems', [])}
    show = {system, *known.get(system, {}).get('also', [])}
    clear = {k for k, t in (manifest.get('tissue') or {}).items() if t.get('clear')}
    parts = {p['id']: p for p in manifest['parts'] if not p.get('ghost') and (page != 'body' or show & set(p['systems']))}
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.import_scene.gltf(filepath=f'{ROOT}/web/{page}/model.glb')
    v, f, of, names, n = [], [], [], [], 0
    for o in bpy.data.objects:
        pid = o.get('part') or (o.parent or {}).get('part')
        if o.type != 'MESH' or pid not in parts or any(m and m.name.split('.')[0] in clear for m in o.data.materials):
            continue
        me = o.data
        a = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get('co', a)
        m = np.array(o.matrix_world)
        me.calc_loop_triangles()
        b = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get('vertices', b)
        if pid not in names:
            names.append(pid)
        v.append(a.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
        f.append(b.reshape(-1, 3) + n)
        of.append(np.full(len(f[-1]), names.index(pid)))
        n += len(v[-1])
    v, f, of = np.concatenate(v), np.concatenate(f), np.concatenate(of)
    tree = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    s, out = float(step) / 1000, {'names': np.array(names)}
    for k, (az, el) in enumerate(SIDES):
        az, el = np.radians((az, el))
        way = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])  # toward the eye
        right = np.array([np.cos(az), np.sin(az), 0])
        up = np.cross(way, right)
        p = np.stack([v @ right, v @ up], 1)
        lo, top = p.min(0) - 3 * s, (v @ way).max() + .01
        w, h = (np.ceil((p.max(0) + 3 * s - lo) / s)).astype(int)
        near = np.zeros((h, w), bool)  # only where there is something: a triangle's corners, and a little around them
        i = ((p - lo) / s).astype(int)
        near[i[:, 1], i[:, 0]] = True
        for _ in range(8):
            near[1:] |= near[:-1]; near[:-1] |= near[1:]; near[:, 1:] |= near[:, :-1]; near[:, :-1] |= near[:, 1:]
        seen, deep = np.full((h, w), -1, np.int16), np.zeros((h, w), np.float32)
        back, cast = tuple(-way), tree.ray_cast
        ys, xs = np.nonzero(near)
        starts = lo[0] * right + lo[1] * up + top * way + (xs[:, None] + .5) * s * right + (ys[:, None] + .5) * s * up
        for y, x, q in zip(ys.tolist(), xs.tolist(), starts.tolist()):
            hit = cast(q, back)
            if hit[2] is not None:
                seen[y, x], deep[y, x] = of[hit[2]], hit[3]
        out |= {f'seen{k}': seen, f'deep{k}': deep, f'frame{k}': np.concatenate([[lo[0], lo[1], top], right, up, way])}
        print('SIDE', k, SIDES[k], len(xs), 'rays', flush=True)
    os.makedirs(os.path.dirname(WORK), exist_ok=True)
    np.savez(f'{WORK}.npz', **out)
    sys.exit()

import numpy as np
from scipy import ndimage as nd
subprocess.run(['tools/blender-run.sh', '-P', 'tools/poke.py', '--', page, system, step], check=True, stdout=subprocess.DEVNULL)
z = np.load(f'{WORK}.npz')
names, s, chips = z['names'], float(step) / 1000, []
for k, side in enumerate(SIDES):
    seen, deep, frame = z[f'seen{k}'], z[f'deep{k}'], z[f'frame{k}'].reshape(4, 3)
    # patches of one part each
    label, count = np.zeros(seen.shape, np.int32), 0
    for i in np.unique(seen[seen >= 0]):
        one, m = nd.label(seen == i)
        label[one > 0] = one[one > 0] + count
        count += m
    size = np.bincount(label.ravel(), minlength=count + 1)
    whole = np.bincount(seen[seen >= 0], minlength=len(names))
    for c, box in enumerate(nd.find_objects(label), 1):
        if not 2 <= size[c] <= 150 / float(step) ** 2:
            continue
        box = tuple(slice(max(b.start - 2, 0), b.stop + 2) for b in box)
        me, ids, d = label[box] == c, seen[box], deep[box]
        ring = nd.binary_dilation(me, np.ones((3, 3))) & ~me
        mine, around = ids[me][0], np.bincount(ids[ring] + 1, minlength=len(names) + 1)
        over = around.argmax() - 1
        if over < 0 or around.max() < .85 * ring.sum() or size[c] > .3 * whole[mine]:
            continue
        rim = me & nd.binary_dilation(ring, np.ones((3, 3)))
        level = np.median(d[ring & (ids == over)]) - np.median(d[rim])  # above 0: the chip stands out
        if abs(level) > .0015:
            continue
        ys, xs = np.nonzero(me)
        at = frame[0, 0] * frame[1] + frame[0, 1] * frame[2] + (xs.mean() + box[1].start + .5) * s * frame[1] + (ys.mean() + box[0].start + .5) * s * frame[2] + (frame[0, 2] - d[me].mean()) * frame[3]
        chips.append({'part': str(names[mine]), 'through': str(names[over]), 'at': at, 'mm2': size[c] * float(step) ** 2, 'side': side, 'level': level * 1000})
chips.sort(key=lambda c: -c['mm2'])
kept = []
for c in chips:  # the same spot seen from several sides counts once
    if not any(c['part'] == o['part'] and c['through'] == o['through'] and np.linalg.norm(c['at'] - o['at']) < .008 for o in kept):
        kept.append(c)
for c in kept:
    c.update(at=[round(float(x), 4) for x in c['at']], level=round(float(c['level']), 2), mm2=round(float(c['mm2']), 1))
json.dump(kept, open(f'{WORK}.json', 'w'), indent=1)
os.remove(f'{WORK}.npz')
print(f'{page} {system}: {len(kept)} chips, {sum(c["mm2"] for c in kept):.0f} mm2')
pairs = {}
for c in kept:
    pairs.setdefault((c['part'], c['through']), []).append(c)
for (a, b), cs in sorted(pairs.items(), key=lambda p: -sum(c['mm2'] for c in p[1])):
    print(f'{sum(c["mm2"] for c in cs):6.0f} mm2 {len(cs):3d}  {a} through {b}   largest {cs[0]["mm2"]:.0f} mm2 at {cs[0]["at"]} seen from {cs[0]["side"]}, level {cs[0]["level"]} mm')
