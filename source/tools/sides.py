"""Find the side each part of a finished page lies free on, for parts one hardly sees from the opening view.

    tools/blender-run.sh -P tools/sides.py -- <page> <out.json>      e.g.  -- eye models/inside/eye/sides.json

Reads web/<page>/model.glb and manifest.json. From sixty directions it asks how much of a part can be seen past the solid
parts around it (in the whole body: those of the part's own system). Writes {part: {azimuth, elevation}} for parts that
show clearly more from there than from the opening view. Parts that are covered all round are left out: the page looks
through their neighbors instead.
"""
import json, os, sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

page, out = sys.argv[sys.argv.index('--') + 1:][:2]
SPOTS = 72  # looked at on each part
folder = f'{os.getcwd()}/web/{page}'
manifest = json.load(open(f'{folder}/manifest.json'))
parts = {p['id']: p for p in manifest['parts']}
systems = {s['id']: s for s in manifest.get('systems', [])}
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
bpy.ops.import_scene.gltf(filepath=f'{folder}/model.glb')

data = open(f'{folder}/model.glb', 'rb').read()
gltf = json.loads(data[20:20 + int.from_bytes(data[12:16], 'little')])
see_through = lambda node: 'mesh' in node and all(gltf['materials'][q['material']].get('alphaMode') == 'BLEND' for q in gltf['meshes'][node['mesh']]['primitives'])
clear = {node['extras']['part'] for node in gltf['nodes'] if node.get('extras', {}).get('part') and see_through(node)}  # clear stuff, such as a cornea, hides nothing
shapes = {}
for o in bpy.data.objects:
    pid = o.get('part') or (o.parent or {}).get('part')
    if o.type != 'MESH' or pid not in parts:
        continue
    me = o.data
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get('co', v)
    m = np.array(o.matrix_world)
    v = v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    me.calc_loop_triangles()
    f = np.empty(len(me.loop_triangles) * 3, np.int64)
    me.loop_triangles.foreach_get('vertices', f)
    old = shapes.setdefault(pid, [])
    old.append((v, f.reshape(-1, 3)))
ghosts = {i for i, p in parts.items() if p.get('ghost')}
size = np.ptp(np.concatenate([v for s in shapes.values() for v, _ in s]), axis=0).max()


def tree_of(ids):
    v, f, n = [], [], 0
    for i in ids:
        for a, b in shapes[i]:
            v.append(a), f.append(b + n)
            n += len(a)
    return BVHTree.FromPolygons(np.concatenate(v).tolist(), np.concatenate(f).tolist(), all_triangles=True)


toward = lambda az, el: np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
opening = manifest.get('camera', {}).get('azimuth', 35), manifest.get('camera', {}).get('elevation', 20)
sides = [opening] + [(az, el) for el in (0, 30, -30, 60, -60) for az in range(-180, 180, 30)]
ways = np.array([toward(*np.radians(s)) for s in sides])
lean = np.array([1 - .15 * abs(el) / 60 for _, el in sides])  # a level look is the easier one to read
rng = np.random.default_rng(5)
trees, found = {}, {}
for pid, shape in shapes.items():
    if pid in ghosts:
        continue
    home = (parts[pid].get('systems') or [None])[0]
    if home not in trees:
        shown = [home, *systems.get(home, {}).get('also', [])]
        trees[home] = tree_of([i for i in shapes if i not in clear | ghosts and (page != 'body' or set(shown) & set(parts[i]['systems']))])
    corners = np.concatenate([v[f] for v, f in shape])
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(n, axis=1)
    pick = rng.choice(len(area), SPOTS, p=area / area.sum())
    n = n[pick] / area[pick, None]
    r = np.sqrt(rng.random((SPOTS, 1)))
    s = rng.random((SPOTS, 1))
    spots = corners[pick, 0] * (1 - r) + corners[pick, 1] * r * (1 - s) + corners[pick, 2] * r * s
    faces = n @ ways.T
    seen = np.zeros(len(ways))
    for k, way in enumerate(ways):
        for i in np.flatnonzero(faces[:, k] > .1):
            if trees[home].ray_cast((spots[i] + (n[i] + way) * size * 4e-4).tolist(), way.tolist())[0] is None:
                seen[k] += faces[i, k]
    turned = np.clip(faces, 0, None).sum(0)
    best = np.argmax(seen * lean)
    if seen[0] >= .6 * seen[best] or seen[best] < .4 * turned[best]:
        continue
    good = np.flatnonzero(seen * lean >= .85 * seen[best] * lean[best])
    k = min(good, key=lambda k: abs((sides[k][0] - opening[0] + 180) % 360 - 180) + abs(sides[k][1] - opening[1]))  # of the sides that are about as good, the one that takes the least turning
    found[pid] = {'azimuth': int(sides[k][0]), 'elevation': int(sides[k][1])}
    print('SIDE', pid, f'opening {seen[0] / max(turned[0], 1e-9):.0%}, from there {seen[k] / turned[k]:.0%}', sides[k])
json.dump(found, open(out, 'w'), indent=1)
print('SIDES', len(found), 'of', len(shapes), 'parts are better seen from another side;', 'clear:', sorted(clear))
