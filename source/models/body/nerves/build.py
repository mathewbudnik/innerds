"""Builds the nerves of the body.

    python3 models/body/nerves/build.py           routes, meshes, nerves.glb, then the checks and the texts (three to six minutes; the distances
                                                  that it measures in the body are kept in tmp/cache, 1 GB that may be deleted)

geom.py    distances, centre lines, smooth routes, tubes
spine.py   the canal and the holes between the vertebrae, measured from the body
routes.py  where every nerve runs, with the source of each course and width
check.py   measures the finished file and writes measure.json
texts.py   writes parts.json; every fact in it names an entry of sources.json, the kept list of what was read
Blender only writes the .glb file; this script calls itself inside Blender through tools/blender-run.sh.
"""
import os, pickle, re, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LIMIT = 60000                     # triangles for everything
BUDGET = 59800                    # triangles shared out
try: import bpy
except ImportError: bpy = None


def write_glb(source, out):
    """inside Blender: one smooth object per part, in metres, in the body's frame"""
    bpy.ops.wm.read_factory_settings(use_empty=True); data = np.load(source)
    paint = bpy.data.materials.new('nerve'); look = paint.node_tree.nodes['Principled BSDF'].inputs
    look['Base Color'].default_value = (.807, .624, .223, 1); look['Roughness'].default_value = .45            # the body's own colour for nerves, #e8cf82
    for pid in data['parts']:
        me = bpy.data.meshes.new(pid); me.from_pydata(data[f'{pid}/v'].tolist(), [], data[f'{pid}/f'].tolist()); assert not me.validate(), pid
        me.shade_smooth(); me.normals_split_custom_set_from_vertices(data[f'{pid}/n'].tolist()); me.materials.append(paint)
        ob = bpy.data.objects.new(pid, me); ob['part'] = str(pid); ob['kind'] = 'nerve'; bpy.context.scene.collection.objects.link(ob)
    bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_yup=True, export_extras=True, export_texcoords=False, export_normals=True, export_animations=False, export_draco_mesh_compression_enable=False)


def on_mesh(t, o):
    """the place o (mm along it) of a tube, on the straight pieces of its finished mesh"""
    from geom import arc
    s = arc(t['p']); u = t['u'] * s[-1]; return np.array([np.interp(o, u, np.interp(u, s, t['p'][:, k])) for k in range(3)])


def follow(N, t):
    """the ends of a tube go with the finished surface of the nerves it is joined to"""
    from geom import arc
    for e, k, o in t['links']:
        a = arc(t['p']); d = on_mesh(N.tubes[k], o) + (0 if e else t['beside']) - t['p'][e]; far = max(6, min(10 * np.linalg.norm(d), a[-1] / 2.5)); t['p'] = t['p'] + d * np.exp(-((a - a[e]) / far) ** 2)[:, None]


def body(N, t):
    """the finished surface of a tube; its corners go on in line with those of the nerve it begins in"""
    from geom import arc, tube
    for e, k, o in t['links']:
        q = N.tubes[k]
        if e == 0 and 'corner' in q: t['first'] = np.array([np.interp(o, q['u'] * arc(q['p'])[-1], q['corner'][:, i]) for i in range(3)])
    v, f = tube(t['p'], t['a'], t['b'], t['wide'], t['sides'], t['u'], [.3 if t[k] == 'hid' else 1.4 for k in ('start', 'end')], t.get('first')); ring = v[:-2].reshape(-1, t['sides'], 3); t['corner'] = ring[:, 0] - ring.mean(1)
    return v, f


def with_forks(t, u):
    """sections at the fractions u, one of them where the nerve divides: up to there it keeps its width"""
    from geom import arc
    s = arc(t['p']); L = s[-1]; wide = lambda x: np.interp(x, s / L, t['a'])
    for e, d in t.get('fork', {}).items():
        o = 1 - d / L if e else d / L; i = np.abs(u[1:-1] - o).argmin() + 1 if len(u) > 2 else 0
        if np.interp(o, u, wide(u)) > .9 * wide(o): continue
        u = np.r_[np.delete(u, i), o] if i and abs(u[i] - o) * L < 2.5 else np.r_[u, o]; u.sort()
    return u


def obstacles(N, t):
    """what a nerve must keep clear of, near it: the bones, and with how much play (mm) the arteries and the organs"""
    lo, hi = t['p'].min(0) - 9, t['p'].max(0) + 9; close = lambda fields: [F for F in fields if (F.box[0] < hi).all() and (F.box[1] > lo).all()]
    return close(N.bones), [(F, x) for F, x in [(close(N.arteries) if t['vessels'] else [], .6)] + [(close(N.alone(k, t['side'])), .25) for k in t['avoid'] if k != 'the spinal cord'] if F]


def beside(N, t):
    """a function that gives, for places on the line of a tube with their half-widths, the room beside it and the direction away from what is nearest"""
    from geom import cKDTree, union
    bones, soft = obstacles(N, t)
    def near(q, r):
        sd, g, _ = union(bones, q, 6); sd = sd - r
        if t['free'].any(): sd[t['free'][cKDTree(t['p']).query(q)[1]]] = 4
        for F, play in soft: x, h, _ = union(F, q, 6); x = x - r + play; m = x < sd; sd[m], g[m] = x[m], h[m]
        return sd, g
    return near


def mend(N, t):
    """Straight pieces cut corners: where the finished surface comes too near to bone, or, with the room that is left beside the bone, nearer to an artery, an organ or the skin
    than the smooth line does, the line is moved away there, and its neighbourhood with it, so that no corner arises."""
    from geom import arc, cKDTree, union
    s = arc(t['p']); L = s[-1]; u = t['u']; n = len(u); ends = [e for e, k, o in t['links']]; W = np.exp(-((u[:, None] - u[None]) * L / np.maximum(6, 1.2 * L * np.gradient(u))) ** 2); s = s / L; r = np.maximum(t['a'], t['b']) if t['wide'] is None else t['b']
    bones, soft = obstacles(N, t); goal = [np.minimum(union(F, t['p'])[0] - r, .05) - play for F, play in soft]
    for _ in range(12):
        v, f = body(N, t); q = np.vstack([v, v[f].mean(1), (v[f] + v[f[:, [1, 2, 0]]]).reshape(-1, 3) / 2])
        k = cKDTree(t['p']).query(q)[1]; i = np.clip(np.searchsorted(u, s[k]), 1, n - 1); at = np.r_[i - 1, i]                      # the two sections a point lies between
        sd, g, _ = union(bones, q); sk, h = N.SKIN(q, reach=6)
        if t['free'].any(): sd[t['free'][k] | (cKDTree(t['p'][t['free']]).query(q)[0] < 3)] = 4
        if n == 2 and sd.min() < .05: t['u'] = np.array([0, .5, 1]); return mend(N, t)                                        # one straight piece cannot give way
        room = np.full(n, 4.); np.minimum.at(room, at, np.tile(sd, 2)); room = np.maximum(room - .1, 0); move = np.zeros((n, 3))
        for need, way, most in [(.1 - sd, g, 4.), (t['depth'] + .02 + sk, -h, room)] + [(x[k] - d, w, room) for x, (d, w) in zip(goal, [union(F, q)[:2] for F, play in soft])]:
            need, d = np.tile(need * (np.abs(way).max(1) > 0), 2), np.zeros((n, 3)); o = np.argsort(need); o = o[need[o] > .02]; d[at[o]] = np.tile(way, (2, 1))[o] * need[o, None]         # the largest need of a section counts
            move += d * np.minimum(1, most / np.maximum(np.linalg.norm(d, axis=1), 1e-9))[:, None]
        on = np.abs(move).max(1) > 0; move = W @ move / np.maximum(1, W @ on)[:, None]; move[ends] = 0
        if np.linalg.norm(move, axis=1).max() < .02: break
        t['p'] = t['p'] + np.stack([np.interp(s, u, move[:, k]) for k in range(3)], 1)


SEEN = re.compile('cervical-plexus|facial|trigeminal|occipital|accessory|sural|superficial fibular|toe|sole|heel|thumb|finger|hand|index|middle and ring|ring and little|ulnar, deep|sole nerve')          # face, scalp, neck, hands and feet
LIMB = re.compile('cutaneous|median|ulnar|radial|tibial|fibular|sciatic|femoral|saphenous|musculocut|forearm|vagus|intercostal.*(left|right)$')


def meshes(N):
    """Tubes to meshes. Nerves over 2 mm wide get seven sides, thinner ones five: with these odd numbers the outline keeps its width within 3 and 5 % round the tube (with six or
    eight it changes by 13 and 8 %). The nerves of the face, scalp, neck, hands and feet turn 11 degrees at a joint at the most; the others share the triangles that are left."""
    from geom import arc, sections, shading
    tubes = N.tubes; plan = []
    for t in tubes:
        name = f"{t['part']}: {t['name']}"; seen = SEEN.search(name) or max(t['a'].mean(), t['b'].mean()) > 2 and 'spinal' not in name; canal = re.search('spinal-nerves|cauda', name); t['sides'] = t['sides'] or (7 if (t['a'] * t['b']).mean() > 1 else 5)
        plan.append((sections(t, tubes, beside(N, t), *((11, 13, .5) if seen else (16, 20, 1.) if LIMB.search(name) else (18, 27, 1.5) if canal else (17, 24, 1.4)), .14 if 'spinal-nerves' in name else .25 if t['bulge'] else .35), bool(seen)))
    for t in tubes[::-1]:                                                         # two pieces that run on in each other have the same number of sides
        for e, k, o in t['links']:
            if e and (-1 in t.get('fork', {}) or 0 in tubes[k].get('fork', {})): t['sides'] = tubes[k]['sides'] = max(t['sides'], tubes[k]['sides'])
    def place(c):
        for t, (table, seen) in zip(tubes, plan): t['u'] = with_forks(t, next((u for u, share in table if share <= (1 if seen else c)), table[-1][0]))
        return sum(2 * t['sides'] * len(t['u']) for t in tubes)
    lo, hi = .3, 5.
    for _ in range(40): m = (lo * hi) ** .5; lo, hi = (m, hi) if place(m) > BUDGET else (lo, m)
    print('triangles', place(hi), 'of them on face, neck, hands and feet', sum(2 * t['sides'] * len(t['u']) for t, p in zip(tubes, plan) if p[1]), '; joints of the deeper nerves up to', round(18 * hi, 1), 'degrees, in tight bends', round(27 * hi, 1), flush=True)
    joined = [(t, tubes[t['next']], next(o for e, k, o in tubes[t['next']]['links'] if e == 0)) for t in tubes if 'next' in t]                 # nerves that go on under another name: (first piece, second piece, where the second one starts)
    for t, n, o in joined: a, b = arc(t['p'])[-1], arc(n['p'])[-1]; t['u'] = np.unique(np.r_[t['u'][t['u'] * a < o - 1], o / a, 1]); n['u'] = np.unique(np.r_[0, (a - o) / b, n['u'][n['u'] * b > a - o + 1]])          # the same sections where they overlap
    for _ in range(3):
        for t in tubes: follow(N, t); mend(N, t)
    for t in tubes: follow(N, t)
    parts = {}
    for t in tubes:
        v, f = body(N, t); pid = t['part'] if t['part'] in ('spinal-cord', 'cauda-equina') else f"{t['side']}-{t['part']}"
        V, F, S = parts.setdefault(pid, ([], [], [])); F.append(f + sum(len(x) for x in V)); V.append(v); S.append(shading(v, t['sides']))
    return {k: [np.vstack(x) for x in q] for k, q in parts.items()}


def save(parts, name):
    np.savez(name, parts=np.array(list(parts)), **{f'{k}/{x}': (q / 1000 if x == 'v' else q).astype(np.int32 if x == 'f' else np.float32) for k, p in parts.items() for x, q in zip('vfn', p)})


if __name__ == '__main__' and bpy:
    write_glb(*sys.argv[sys.argv.index('--') + 1:])
elif __name__ == '__main__':
    os.chdir(HERE); sys.path.insert(0, HERE); os.makedirs('tmp', exist_ok=True)
    from routes import everything
    N, G = everything(); parts = meshes(N)
    keep = {k: G[k] for k in ('cord_length', 'canal', 'rib_arteries')}; keep['tubes'] = N.tubes
    with open('tmp/routes.pkl', 'wb') as h: pickle.dump(keep, h)
    save(parts, 'tmp/nerves.npz'); total = sum(len(f) for v, f, n in parts.values()); print(len(parts), 'parts', total, 'triangles', flush=True); assert total <= LIMIT, 'lower BUDGET'
    subprocess.run([ROOT + '/tools/blender-run.sh', '-P', HERE + '/build.py', '--', HERE + '/tmp/nerves.npz', HERE + '/nerves.glb'], check=True, stdout=subprocess.DEVNULL)
    if '--shape' not in sys.argv:
        for step in ('check.py', 'texts.py'): subprocess.run([sys.executable, HERE + '/' + step], check=True)
