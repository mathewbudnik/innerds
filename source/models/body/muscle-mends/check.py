"""Measures the files of this piece as they lie on disk against the body as the other pieces leave it (millimetres):

    python3 check.py              everything, then measure.json
    python3 check.py <what> ...   only these: ids of parts.json, keys of reshaped.npz, or the names in SIZES below; then measure.json from
                                  all that has been measured so far (kept in tmp/measured)

For every new object and every moved shape: is its skin closed, turned outward, free of empty triangles and of places where it runs through
itself; how its ends meet their bones; how deep it and any other part of the body lie in each other (over 0.5 mm, worst first; for moved
shapes beside what it was before); how far it stays inside the skin. SIZES: sizes beside published ones, and what can be seen from outside.
"""
import json
import os
import sys

import kit as K
import over
import numpy as np
from look import outline
from scipy.spatial import ConvexHull

KEPT = f'{K.HERE}/tmp/measured'
OTHERS = 'head-vessels', 'pelvis-vessels', 'joints-lower', 'joints-upper', 'vessel-mends', 'belly', 'head-mends'
PARTS = {p['id']: p for p in json.load(open(f'{K.HERE}/parts.json'))}
NEW = {says['part']: (*K.weld(v, f), says['kind']) for says, v, f, _ in over.glb(f'{K.HERE}/muscle-mends.glb')}
_z = np.load(f'{K.HERE}/reshaped.npz')
MOVED = {k[:-2]: (_z[k] * 1000, _z[k[:-1] + 'f'].astype(np.int64)) for k in _z.files if k.endswith('|v')}
OF = {sid: pid for pid, p in over.parts.parts()[0].items() for sid, _ in p['shapes']}
OF.update({key: key.split(':')[1] for key in MOVED if ':' in key})
r2 = lambda x: round(float(x), 2)
place = lambda p: [int(round(x)) for x in p]
_f = {}


def rays(v, f, o, d):
    """how far lines from o go along d until they meet a mesh; inf where they miss it"""
    far = K.G.rays(v, f, o, d)[1]
    return np.where(far < 1e6, far, np.inf)


def bone(ids, step=1.):
    """distance to parts of the map (as the other pieces leave them, bones do not change)"""
    key = tuple([ids] if isinstance(ids, str) else ids)
    if key not in _f:
        _f[key] = K.Solid(*K.part(list(key)), step)
    return _f[key]


# ------------------------------------------------------------------------------------------------------------ the skin of a shape
def whole(v, f):
    own = K.pieces(f, len(v))
    e, same, other = K.crossings(v, f)
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    ids = np.unique(own[f[:, 0]])
    return {'triangles': len(f), 'pieces': len(ids), 'closed': bool(K.closed(f)), 'turned outward': all(K.G.volume(v, f[own[f[:, 0]] == k]) > 0 for k in ids),
            'smallest triangle, mm2': round(float(area.min()), 4), 'edges, all': len(e), 'edges through its own piece': int(same.sum()), 'edges through another of its pieces': int(other.sum()), 'volume, cm3': r2(K.G.volume(v, f) / 1000)}


def inside_the_skin(v):
    """the skin is a layer: `in the layer` counts points in it, `outside` points beyond it (from there the way straight out meets nothing)"""
    F = bone('skin', 1.5)
    d, g = F(v, 25.)
    k = np.flatnonzero(d < 0)
    if len(k):  # the side made sure of by counting crossings: a fold of the skin can mislead
        d[k[~K.G.inside(F.v, F.f, v[k])]] *= -1
    near = np.flatnonzero((d > .1) & (d < 6))  # nearer than that it touches the inner face
    out = np.ones(len(near), bool)
    for lean in ((0, 0, 0), (.05, .02, -.03), (-.02, .04, .05)) if len(near) else ():  # a single line may slip through between two triangles
        out &= np.isinf(rays(F.v, F.f, v[near] + g[near] * .01, K.unit(g[near] + lean)))
    return {'nearest to the skin': r2(d.min()) if d.min() < 25 else 'over 25', 'points in the layer': int((d < 0).sum()), 'points outside': int(out.sum())}


# ------------------------------------------------------------------------------------------------------------ ends on their bones
SPINE = [p for p in K.now.PARTS if p.endswith(('-cervical-vertebra', '-thoracic-vertebra', '-lumbar-vertebra')) or p in ('atlas', 'axis')]
WHERE = {'FJ1408M': ('left-extensor-hallucis-longus', 'distal-phalanx-of-left-big-toe'), 'FJ1483M': ('left-abductor-pollicis-brevis', 'proximal-phalanx-of-left-thumb'),
         'FJ1514M': ('left-flexor-pollicis-brevis', 'proximal-phalanx-of-left-thumb'), 'FJ1469M': ('left-flexor-pollicis-brevis', 'proximal-phalanx-of-left-thumb'),
         'FJ1565': ('left-omohyoid', 'left-scapula'), 'FJ1434M': ('left-sartorius', 'left-tibia')}
WHERE.update({{'FJ1565': 'FJ1586'}.get(k, k[:-1]): tuple(x.replace('left', 'right') for x in w) for k, w in list(WHERE.items())})


def ends(pid, v, f):
    """for each end the distance of its deepest point from the bone it belongs to, below 0 inside; as {bone: [per piece]}"""
    side, own = pid.split('-')[0], K.pieces(f, len(v))
    pieces = sorted((v[own == k] for k in np.unique(own[f[:, 0]])), key=lambda q: (abs(q[:, 0].mean()), q[:, 2].mean()))
    met = lambda q, ids: r2(bone(ids)(q, 30.)[0].min())
    low, high = (lambda q, by, mm=2.: q[q[:, by] < q[:, by].min() + mm]), (lambda q, by, mm=2.: q[q[:, by] > q[:, by].max() - mm])
    if pid.endswith('multifidus'):
        c = v[f].mean(1)  # the middles of the triangles count, too: on a knob of bone the flat end rests on its middle, not on its rim
        pieces = sorted((np.vstack([v[own == k], c[own[f[:, 0]] == k]]) for k in np.unique(own[f[:, 0]])), key=lambda q: q[:, 2].max())
        return {'upper ends, on spines': [met(high(q, 2), SPINE) for q in pieces], 'lower ends, on vertebrae, sacrum and hip bone': [met(low(q, 2, 4.), [*SPINE, 'sacrum', f'{side}-hip-bone']) for q in pieces]}
    if pid == 'inner-intercostal-muscles':
        chest = [p for p in K.now.PARTS if '-rib-' in p] + ['rib-cartilages', 'sternum']
        return {'upper ends': [met(high(q, 2, 3.), chest) for q in pieces], 'lower ends': [met(low(q, 2, 3.), chest) for q in pieces]}
    if pid == 'linea-alba':
        front = K.joined([K.part(['left-hip-bone', 'right-hip-bone']), *(over.CHANGED[sid] for sid, s in K.now.SHAPES.items() if s['part'] == 'pubic-symphysis')])
        return {'upper end, on the breastbone': [met(high(v, 2), 'sternum')], 'lower end, on the pubic bones and the disc between them': [r2(K.Solid(*front, .8)(low(v, 2), 30.)[0].min())]}
    toes = 'second', 'middle', 'fourth'
    if pid.endswith('interossei'):
        meta = [f'{side}-{n}-metatarsal-bone' for n in ('first', 'second', 'third', 'fourth', 'fifth')]
        toe = [p for p in K.now.PARTS if p.startswith('proximal-phalanx') and side in p and 'toe' in p]
        return {'head on the inner neighbor': [met(q, meta[i]) for i, q in enumerate(pieces)], 'head on the outer neighbor': [met(q, meta[i + 1]) for i, q in enumerate(pieces)],
                'front ends, on the first bones of toes 2, 2, 3, 4': [met(low(q, 1), toe) for q in pieces]}
    if pid.endswith('digitorum-brevis'):
        flesh = own == np.bincount(own).argmax()
        tendons = [q for q in pieces if len(q) < flesh.sum()]
        belly = K.Solid(*K.compact(v, f[flesh[f[:, 0]]]), .5)
        return {'rear end of the belly, on the heel bone': [met(high(v[flesh], 1), f'{side}-calcaneus')], 'rear ends of the tendons, in the belly': [r2(belly(high(q, 1), 9.)[0].min()) for q in tendons],
                'front ends, in the long tendons of toes 2, 3, 4': [met(low(q, 1), f'{side}-extensor-digitorum-longus') for q in tendons]}
    if pid.endswith('erector-spinae'):
        return {'inner border, on the crest of the sacrum and the spines of the lumbar vertebrae 5 to 1': [met(v, p) for p in ('sacrum', *(f'{n}-lumbar-vertebra' for n in ('fifth', 'fourth', 'third', 'second', 'first')))]}
    far = lambda q, b: q[np.argsort(-np.linalg.norm(q - np.mean(K.part(f'{side}-third-metacarpal-bone')[0], 0), axis=1))[:9]]
    finger = lambda q: min(('index', 'middle', 'ring', 'little'), key=lambda n: bone(f'distal-phalanx-of-{side}-{n}-finger')(q, 60.)[0].min())
    return {'end tendons, in the last bones of the fingers': {finger(q): [r2(x) for x in np.sort(bone(f'distal-phalanx-of-{side}-{finger(q)}-finger')(far(q, None), 30.)[0])[[0, -1]]] for q in pieces}}


# ------------------------------------------------------------------------------------------------------------ one object, one shape
def new_part(pid):
    v, f, kind = NEW[pid]
    over.newer(*OTHERS, 'muscle-mends')
    lap = over.against(v, f, skip=(pid,))
    return {'what': 'new object', 'part': pid, 'kind': kind, **whole(v, f), 'skin': inside_the_skin(v), 'ends, mm from the bone (below 0 inside)': ends(pid, v, f),
            'overlaps over 0.5 mm, worst first': [[a, part, place(at)] for a, part, _, _, at, _ in lap]}


def moved_shape(key):
    v, f = K.weld(*MOVED[key])
    pid = OF[key]
    u, g = K.weld(*K.part(pid)) if ':' in key else K.source(key)
    over.newer(*OTHERS)  # before: the body with all that the other pieces add, but without this one
    before = {r[1]: r[0] for r in over.against(u, g, skip=(pid,))}
    over.newer('muscle-mends')
    lap = over.against(v, f, skip=(pid,))
    old, now = whole(u, g), whole(v, f)
    area = np.linalg.norm(np.cross(u[g[:, 1]] - u[g[:, 0]], u[g[:, 2]] - u[g[:, 0]]), axis=1) / 2
    far = K.cKDTree(np.vstack([u, K.G.scatter(u, g, area, .7)[0]])).query(v)[0]
    out = {'what': 'moved shape', 'part': pid, **now, 'before': old, 'farthest point from the old shape, mm': r2(far.max()), 'skin': inside_the_skin(v), 'skin, before': inside_the_skin(u),
           'overlaps over 0.5 mm, worst first: now, before': [[a, before.get(part, 0), part, place(at)] for a, part, _, _, at, _ in lap],
           'overlaps that are gone': [[b, part] for part, b in before.items() if part not in {r[1] for r in lap}]}
    if key in WHERE:
        b = bone(WHERE[key][1])
        out['end, mm from ' + WHERE[key][1] + ' (below 0 inside): now, before'] = [r2(b(v, 40.)[0].min()), r2(b(u, 40.)[0].min())]
    return out


def section(v, f, h, axis=2):
    """area (mm2) of a cut square to an axis"""
    d = v[:, axis] - h
    d = np.where(d == 0, 1e-9, d)
    a, b = [k for k in range(3) if k != axis]
    total = 0.
    for t in f[(d[f].min(1) < 0) & (d[f].max(1) > 0)]:
        p = [(v[i] + (v[j] - v[i]) * d[i] / (d[i] - d[j]), d[i] < 0) for i, j in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if (d[i] < 0) != (d[j] < 0)]
        (q, s), (r, _) = p
        q, r = (r, q) if s else (q, r)
        total += (q[a] * r[b] - q[b] * r[a]) / 2
    return abs(total)


# ------------------------------------------------------------------------------------------------------------ sizes and what is seen
def turned(v, way):
    """points as seen along `way`: x to the right, y away from the eye, z up"""
    y = K.unit(np.asarray(way, float))
    x = K.unit(np.cross(y, (0, 0, 1)))
    return v @ np.stack([x, y, np.cross(x, y)], 1)


def before_it(sheet, others, way, step=.5, room=15., least=.15):
    """what of others ({name: (v, f)}) is met before a sheet when one looks along `way`, no more than `room` mm before it: {name: [mm2, by how much at most, where]}"""
    v = turned(sheet[0], way)
    lo, hi = v.min(0) - 2, v.max(0) + 2
    shape = tuple(np.ceil((hi - lo)[[0, 2]] / step).astype(int) + 1)
    first = lambda v, f: K.heights(v, f, (0, 2), lo[[0, 2]], step, shape)[1]
    mine, out = first(v, sheet[1]), {}
    for name, (p, g) in others.items():
        p = turned(p, way)
        d = mine - first(p, g)
        d = np.where((d > least) & (d < room), d, 0)
        if (d > 0).sum() * step ** 2 >= 1:
            i = np.unravel_index(d.argmax(), shape)
            at = np.array([lo[0] + i[0] * step, mine[i] - d[i], lo[2] + i[1] * step])
            out[name] = [r2((d > 0).sum() * step ** 2), r2(d.max()), place(np.linalg.solve(turned(np.eye(3), way).T, at))]
    return out


def platysma_cover():
    """what lies outside platysma below the jaw (z 1412), seen from in front, from 45 degrees, from the side and from above in front: only the nerves of
    the skin, which come through it, and the skin should. The most of the four views; a side is given as a left one"""
    over.newer(*OTHERS, 'muscle-mends')
    out = {}
    for name, key in (('left', 'FJ1558'), ('right', 'FJ1587')):
        S = K.Side(name)
        v, f = S.back(*MOVED[key])
        f = f[v[f][:, :, 2].max(1) < 1412]
        v, f = K.compact(v, f)
        near = over.beside(S, v.min(0) - 12, v.max(0) + 12, ('skin', f'{name}-platysma'))
        seen = {}
        for way in ((0, 1, 0), (-1, 1, 0), (-1, 0, 0), (-.3, 1, -1)):
            for part, r in before_it((v, f), near, way, room=8.).items():
                seen[part] = max(seen.get(part, [0]), r)
        out[name + ': mm2 seen before it, by how much at most, where'] = dict(sorted(seen.items(), key=lambda r: -r[1][0]))
    return out


def fingers_cover():
    """the outer face of the sheets on the fingers against the first two bones of each finger and the knuckle: how much of it lies in them"""
    out = {}
    for s in ('left', 'right'):
        v, f, _ = NEW[f'{s}-extensor-digitorum']
        own = K.pieces(f, len(v))
        for n, m in (('index', 'second'), ('middle', 'third'), ('ring', 'fourth'), ('little', 'fifth')):
            B = bone([f'{s}-{m}-metacarpal-bone', f'proximal-phalanx-of-{s}-{n}-finger', f'middle-phalanx-of-{s}-{n}-finger'], .4)
            k = min(np.unique(own), key=lambda k: np.linalg.norm(v[own == k].mean(0) - K.part(f'proximal-phalanx-of-{s}-{n}-finger')[0].mean(0)))
            g = f[own[f[:, 0]] == k]
            w = np.cross(v[g[:, 1]] - v[g[:, 0]], v[g[:, 2]] - v[g[:, 0]])
            a = np.linalg.norm(w, axis=1) / 2
            p, i = K.G.scatter(v, g, a, .4)
            d, up = B(p, 9.)
            face = (K.unit(w[i]) * up).sum(1) > .3
            out[f'{s} {n}'] = {'of its outer face in bone, mm2': r2((face & (d < 0)).sum() / len(p) * a.sum()), 'least distance of its outer face from bone': r2(d[face].min())}
    return out


def erector_size():
    """how longissimus and the tendon it starts from hold on the bones, and how much of multifidus is bare of them from behind"""
    out = {}
    touch = lambda v, f, b: (lambda c, a: r2(a[bone(b)(c, 9.)[0] < .5].sum()))(v[f].mean(1), np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2)
    for s, key in (('left', 'FJ1535M'), ('right', 'FJ1535')):
        tendon, M = NEW[f'{s}-erector-spinae'][:2], NEW[f'{s}-multifidus'][:2]
        whole_ = K.joined([MOVED[key] if sid == key else K.shape(sid) for sid, x in K.now.SHAPES.items() if x['part'] == f'{s}-erector-spinae'] + [tendon])
        lo, step, shape = (-60., 850.), .5, (241, 521)
        back = lambda m: K.heights(*m, (0, 2), lo, step, shape)[0]
        a, c = back(M), back(whole_)
        bare = np.isfinite(a) & ~(c > a)
        out[s] = {'contact with sacrum, hip bone and the vertebrae L4 and L5, mm2: longissimus now, before, and the tendon': [[touch(*m, b) for b in ('sacrum', f'{s}-hip-bone', 'fourth-lumbar-vertebra', 'fifth-lumbar-vertebra')] for m in (MOVED[key], K.source(key), tendon)],
                  'lowest point of longissimus now, before, and of the tendon': [r2(m[0][:, 2].min()) for m in (MOVED[key], K.source(key), tendon)],
                  'multifidus bare from behind, cm2 in z 850 to 870, 870 to 890 ... 1090 to 1110': [r2(bare[:, i:i + 40].sum() * step ** 2 / 100) for i in range(0, 520, 40)]}
    return out


def nerve_of_the_instep():
    """the deep fibular nerve where the tendon of the short extensor of the big toe crosses it: how much of the nerve lies above the tendon, seen from above the foot"""
    out = {}
    for name in ('left', 'right'):
        S = K.Side(name)
        near = lambda m, r=14.: K.compact(m[0], m[1][(np.linalg.norm(m[0][m[1]] - (94, -139, -19), axis=2) < r).all(1)])
        tendon, key = near(S.part('{s}-extensor-hallucis-brevis')), f'nerves:{name}-common-fibular-nerve'
        for tag, m in (('before', S.part('{s}-common-fibular-nerve')), ('now', S.back(*MOVED[key]))):
            got = before_it(tendon, {'nerve': near(m, 20.)}, (-.18, -.45, -.87), .1, 6., .02).get('nerve', [0, 0])
            out[f'{name}, {tag}: nerve above the tendon, mm2 and mm at most'] = got[:2]
    return out


def multifidus_size():
    """cross-sections; in the lower back beside the area of the disc at the same height, as the paper gives them"""
    out = {}
    V = {n: K.part(f'{n}-lumbar-vertebra')[0] for n in ('second', 'third', 'fourth', 'fifth')}
    V['sacrum'] = K.part('sacrum')[0]
    dv, df = K.part('spinal-discs')
    own = K.pieces(df, len(dv))
    told = {('second', 'third'): 'about 32 % of the disc (liu2024)', ('third', 'fourth'): 'about 40 %', ('fourth', 'fifth'): 'about 58 %; 5.2 +- 3.7 cm2 (varol2023lumbar)', ('fifth', 'sacrum'): 'about 78 %'}
    for (a, b), said in told.items():
        k = min(np.unique(own), key=lambda k: abs(dv[own == k][:, 2].mean() - (V[a][V[a][:, 1] < -70][:, 2].min() + V[b][V[b][:, 1] < -60][:, 2].max()) / 2))
        d, g = K.compact(dv, df[own[df[:, 0]] == k])
        h = d[:, 2].mean()
        disc = max(section(d, g, h + x) for x in (-2, 0, 2))
        cut = [section(*NEW[f'{s}-multifidus'][:2], h) for s in ('left', 'right')]
        out[f'{a} lumbar to {b}, z {h:.0f}'] = {'left and right, cm2': [r2(c / 100) for c in cut], 'share of the disc, %': [round(100 * c / disc) for c in cut], 'published': said}
    for h in (1400, 1418, 1435):
        out[f'neck, z {h}'] = {'left and right, cm2': [r2(section(*NEW[f'{s}-multifidus'][:2], h) / 100) for s in ('left', 'right')], 'published': '1.28 +- 0.35 cm2 together with the short rotators (varol2023neck)'}
    for s in ('left', 'right'):
        v, f, _ = NEW[f'{s}-multifidus']
        own = K.pieces(f, len(v))
        starts = [v[own == k][np.argsort(v[own == k][:, 2])[:8]] for k in np.unique(own)]
        out[f'{s}: lowest starts, z (the fourth opening of the sacrum lies at 839)'] = sorted(r2(q[:, 2].min()) for q in starts)[:6]
        out[f'{s}: bundles that start in the hip bone'] = sum(bool((bone(f'{s}-hip-bone')(q, 9.)[0] < 0).any()) for q in starts)
    out['empty room inside the outline of the bundles, % of the muscle, at z (left)'] = {h: empty_room(h) for h in (875, 909, 943, 973, 1007, 1040, 1100, 1200, 1300, 1418, 1432)}
    return out


def empty_room(z, step=.25):
    """in a cut through the left side: what within the outline round the bundles is neither muscle nor anything else, % of the muscle's own section"""
    v, f, _ = NEW['left-multifidus']
    own, y = K.pieces(f, len(v)), np.arange(-70, 20, step)
    rest = [K.part(p) for p in K.now.PARTS if p.endswith('-vertebra') or p in ('axis', 'sacrum', 'left-hip-bone', 'deep-spine-muscles', 'left-semispinalis', 'thoracolumbar-fascia', 'left-serratus-posterior-inferior', 'left-splenius')]
    rest += [MOVED[s] if s in MOVED else K.source(s) for s in ('FJ1526M', 'FJ1527M', 'FJ1528M', 'FJ1533M', 'FJ1534M', 'FJ1535M', 'FJ1543M', 'FJ1544M')] + [NEW['left-erector-spinae'][:2]]
    fill = lambda ms: K.filled([m for m in ms if m[0][:, 2].min() < z < m[0][:, 2].max()], (-4., float(z)), (step, 1.), (200, 1), y)[..., 0]
    mine = fill([K.compact(v, f[own[f[:, 0]] == k]) for k in np.unique(own)])
    a, b = np.mgrid[:mine.shape[0], :mine.shape[1]]
    within = np.all([e[0] * a + e[1] * b + e[2] <= 1e-9 for e in ConvexHull(np.argwhere(mine)).equations], 0)
    return round(100 * (within & ~mine & ~fill(rest)).sum() / mine.sum())


def linea_size():
    v, f, _ = NEW['linea-alba']
    out = {}
    for h, where in ((1120, 'above the navel'), (1060, 'above the navel'), (1000, 'above the navel'), (958, 'at the navel'), (900, 'below the navel'), (850, 'below the navel'), (830, 'below the navel'), (812, 'above the pubic joint')):
        s = K.compact(v, f[(v[f][:, :, 2].min(1) < h) & (v[f][:, :, 2].max(1) > h)])[0]
        near = {n: outline(*K.part(f'{n}-rectus-abdominis'), 2, h).reshape(-1, 3) for n in ('left', 'right')}
        out[f'z {h}, {where}'] = {'width': r2(np.ptp(s[:, 0])), 'gap between the straight muscles': r2(near['left'][:, 0].min() - near['right'][:, 0].max()), 'mean thickness': r2(section(v, f, h) / np.ptp(s[:, 0])),
                                  'its front behind (+) the front of the inner edges of the muscles': r2(s[:, 1].min() - np.mean([p[np.abs(p[:, 0]) < np.abs(p[:, 0]).min() + 4][:, 1].min() for p in near.values()])),
                                  'from its side to the muscle, left and right': [r2(K.Solid(v, f, 1.)(near[n], 20.)[0].min()) for n in ('left', 'right')]}
    c = np.array([v[np.abs(v[:, 2] - h) < 6].mean(0) for h in range(int(v[:, 2].min()) + 4, int(v[:, 2].max()), 8)])
    return {'length along its curve': r2(np.linalg.norm(np.diff(c, axis=0), axis=1).sum() + 8), 'published length': '262 to 375 (martonovich2026)', 'at heights': out,
            'published': 'width 15 to 16 above, 19 to 23 at the navel, 5 to 6 below (hubner2024); thickness 3, 1.5 to 5 (woxnerud2023)'}


def ribs_size():
    """thickness beside the breastbone, and how much of the lung shows between the first three ribs from in front"""
    v, f, _ = NEW['inner-intercostal-muscles']
    own, out = K.pieces(f, len(v)), {}
    st = bone('sternum')
    for name, (a, b) in {'space 1': (1283, 1309), 'space 2': (1256, 1274)}.items():
        c, n = v[f].mean(1), K.unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]))
        k = np.flatnonzero((n[:, 1] < -.4) & (c[:, 2] > a) & (c[:, 2] < b))
        k = k[(st(c[k], 40.)[0] > 4) & (st(c[k], 40.)[0] < 22)]
        d = rays(v, f, c[k] - n[k] * .01, -n[k])
        out[f'thickness beside the breastbone, {name}'] = r2(np.median(d[np.isfinite(d)])) if len(k) else None
    out['published'] = 'second space 4.2 (wallbridge2018)'
    x, z = np.meshgrid(np.arange(-95, 95, 1.5), np.arange(1252, 1330, 1.5))
    o = np.stack([x.ravel(), np.full(x.size, -400.), z.ravel()], 1)
    first = lambda m: rays(*m, o, K.A(0, 1, 0))
    chest = [p for p in K.now.PARTS if '-rib-' in p] + ['rib-cartilages', 'sternum', 'outer-intercostal-muscles', 'left-clavicle', 'right-clavicle']
    lung = first(K.part([p for p in K.now.PARTS if p.endswith('-lobe') and ('upper' in p or 'middle' in p or 'lower' in p)]))
    cover = first(K.part(chest))
    inner = first(K.part('inner-intercostal-muscles'))
    mine = first((v, f))
    v, f = K.part('rib-cartilages')
    own = K.pieces(f, len(v))
    top = sorted(np.unique(own[f[:, 0]]), key=lambda k: -v[own == k][:, 2].mean())[:2]
    rib = np.where(np.isfinite(first(K.joined([K.part(['left-rib-01', 'right-rib-01']), *(K.compact(v, f[own[f[:, 0]] == k]) for k in top)]))), z.ravel(), 1e9)
    seen = np.isfinite(lung) & (z.ravel() < np.repeat(rib.reshape(z.shape).min(0)[None], len(z), 0).ravel()) & (np.abs(x.ravel()) > 15)  # below the first rib
    out['lung seen from in front in the first two rib spaces, between the bones and the outer rib muscles, cm2: before, now'] = [r2((seen & (np.minimum(cover, inner) > lung)).sum() * .0225), r2((seen & (np.minimum(np.minimum(cover, inner), mine) > lung)).sum() * .0225)]
    return out


def nape_order():
    """from behind, inside the outline of trapezius: how often something of a deeper layer is met first"""
    x, z = np.meshgrid(np.arange(-45, 45.1, 1.), np.arange(1380, 1500, 1.))
    o = np.stack([x.ravel(), np.full(x.size, 150.), z.ravel()], 1)
    hit = lambda m: rays(*m, o, K.A(0, -1, 0))
    ids = {'trapezius': ['FJ1520', 'FJ1520M', 'FJ1521', 'FJ1521M', 'FJ1554', 'FJ1554M'], 'splenius': ['FJ1545', 'FJ1545M', 'FJ1546', 'FJ1546M'], 'semispinalis': ['FJ1538', 'FJ1538M']}
    deep = K.part([p for p in ('left-suboccipital-muscles', 'right-suboccipital-muscles', 'axis', 'atlas', 'third-cervical-vertebra', 'fourth-cervical-vertebra', 'deep-spine-muscles', 'left-multifidus', 'right-multifidus') if p in K.now.PARTS])
    out = {}
    for tag in ('before', 'now'):
        h = {n: hit(K.joined([MOVED[s] if tag == 'now' and s in MOVED else K.source(s) for s in ss])) for n, ss in ids.items()}
        h['deep'] = hit(deep if tag == 'before' else K.joined([deep, *(NEW[f'{s}-multifidus'][:2] for s in ('left', 'right'))]))
        T, S, M, D = (h[n] for n in ('trapezius', 'splenius', 'semispinalis', 'deep'))
        t = np.isfinite(T)
        out[tag] = {'of so many lines through trapezius': int(t.sum()), 'met before trapezius: suboccipital muscles, bone or multifidus': int((t & (D < T)).sum()), 'semispinalis': int((t & (M < T)).sum()), 'splenius': int((t & (S < T)).sum()),
                    'semispinalis before splenius': int((np.isfinite(S) & (M < S)).sum()), 'suboccipital muscles or bone before semispinalis': int((np.isfinite(M) & (D < M)).sum())}
    return out


def platysma_size():
    """how far platysma reaches below the line between the ends of the collarbone, square to it, in the middle of each of five equal shares of its length, as
    kim2023 measured it in the dissected neck: along the outer face of the sheet, and as seen straight from in front"""
    out = {}
    for name, key in (('left', 'FJ1558'), ('right', 'FJ1587')):
        S = K.Side(name)
        c = S.part('{s}-clavicle')[0]
        inner, outer = (c[k].mean(0) for k in (c[:, 0] < np.percentile(c[:, 0], .5), c[:, 0] > np.percentile(c[:, 0], 99.5)))
        u = K.unit((outer - inner) * (1, 0, 1))
        down = np.array([u[2], 0, -u[0]])
        for tag, m in (('now', S.back(*MOVED[key])), ('before', S.back(*K.source(key)))):
            row = []
            for share in (.9, .7, .5, .3, .1):
                o = inner * (1, 0, 1) + u * share * np.linalg.norm((outer - inner)[[0, 2]])
                q = outline(*m, u, o)
                t = np.arange(0, 130, .5)
                y = np.full(len(t), np.nan)
                for a, b in q:
                    r, w = sorted((((a - o) @ down, a[1]), ((b - o) @ down, b[1])))
                    k = (t >= r[0]) & (t <= w[0])
                    y[k] = np.fmin(y[k], r[1] + (w[1] - r[1]) * (t[k] - r[0]) / max(w[0] - r[0], 1e-9))
                k = np.isfinite(y)
                row.append([r2(np.hypot(np.diff(t[k]), np.diff(y[k])).sum()), r2(t[k].max())] if k.any() else [0, 0])
            out[f'{name}, {tag}: from the outer to the inner end, [along the sheet, as seen from in front]'] = row
    out['published'] = '83.6 +- 19.1, 80.1 +- 14.0, 74.8 +- 14.5, 67.2 +- 13.7, 54.6 +- 7.1 from the outer to the inner end (kim2023)'
    return out


def feet_size():
    out = {}
    for s in ('left', 'right'):
        for what in ('foot-dorsal-interossei', 'extensor-digitorum-brevis'):
            v, f, _ = NEW[f'{s}-{what}']
            own = K.pieces(f, len(v))
            ks = sorted(np.unique(own[f[:, 0]]), key=lambda k: abs(v[own == k][:, 0].mean()))
            out[f'{s}-{what}, cm3 from the inner side outward'] = [r2(K.G.volume(v, f[own[f[:, 0]] == k]) / 1000) for k in ks]
    out['published'] = 'first dorsal interosseous 4.0; extensor digitorum brevis 7.7, in one woman (franettovich2021)'
    return out


def strewn(v, f, z=400, step=.5):
    """points half a millimeter apart on the surface below a height"""
    f = f[v[f][:, :, 2].max(1) < z]
    return K.G.scatter(v, f, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2, step)[0]


def sartorius_size():
    out = {}
    for s, key in (('left', 'FJ1434M'), ('right', 'FJ1434')):
        v, u = (strewn(*m) for m in (MOVED[key], K.source(key)))
        k = bone(f'{s}-tibia')(v, 40.)[0] < 0
        out[f'{s}: length of its hold in the shin bone'] = r2(np.ptp(v[k][:, 2]))
        out[f'{s}: least distance from the shin bone in each 10 mm of height from z 260 to 340, now and before'] = [
            [r2(d[j].min()) if (j := (m[:, 2] >= z) & (m[:, 2] < z + 10)).any() else None for z in range(260, 340, 10)] for m in (v, u) for d in (bone(f'{s}-tibia')(m, 40.)[0],)]
        out[f'{s}: its section at z 360, 340, 320 and 310, cm2, now and before'] = [[r2(section(*m, h) / 100) for h in (360, 340, 320, 310)] for m in (MOVED[key], K.source(key))]
        S = K.Side(s)
        low = lambda v, f: K.compact(v, f[v[f][:, :, 2].max(1) < 400])
        out[f'{s}: gracilis and semitendinosus seen outside it from the inner side below z 400, mm2 and mm at most, now and before'] = [
            {n: r[:2] for n, r in before_it(low(*S.back(*m)), {p: S.part('{s}-' + p) for p in ('gracilis', 'semitendinosus')}, (1, .4, 0)).items()} for m in (MOVED[key], K.source(key))]
    out['published'] = '32, 26 to 37 (lee2014)'
    return out


SIZES = {f.__name__: f for f in (multifidus_size, erector_size, linea_size, ribs_size, nape_order, platysma_size, platysma_cover, feet_size, nerve_of_the_instep, sartorius_size, fingers_cover)}


def write():
    got = {n[:-5]: json.load(open(f'{KEPT}/{n}')) for n in sorted(os.listdir(KEPT))}
    name = lambda key: key.replace(':', '+')
    new, moved, sizes = ({k: got[name(k)] for k in ks if name(k) in got} for ks in (NEW, MOVED, SIZES))
    keys = set(MOVED)
    clash = {o: sorted(keys & {k[:-2] for k in np.load(p).files}) for o in OTHERS if os.path.exists(p := f'{K.ROOT}/models/body/{o}/reshaped.npz')}
    left = [k for k in (*NEW, *MOVED, *SIZES) if name(k) not in got]
    worst = sorted(((*r, pid) for pid, p in new.items() for r in p['overlaps over 0.5 mm, worst first']), reverse=True)
    grown = sorted(((a, b, other, at, p['part'], key) for key, p in moved.items() for a, b, other, at in p['overlaps over 0.5 mm, worst first: now, before'] if a > b + .3), reverse=True)
    out = {'summary': {
        'new objects': len(NEW), 'triangles of new objects': sum(len(f) for _, f, _ in NEW.values()), 'moved shapes': len(MOVED), 'their triangles, now and before': [sum(p['triangles'] for p in moved.values()), sum(p['before']['triangles'] for p in moved.values())],
        'new objects closed and turned outward': all(p['closed'] and p['turned outward'] for p in new.values()), 'edges of new objects through their own piece': {k: p['edges through its own piece'] for k, p in new.items()},
        'moved shapes that are open, and were before': {k: [not p['closed'], not p['before']['closed']] for k, p in moved.items() if not p['closed']},
        'points outside the skin, new and moved': [sum(p['skin']['points outside'] for p in new.values()), sum(p['skin']['points outside'] for p in moved.values())],
        'points in the layer of the skin: now, before': {k: [p['skin']['points in the layer'], p.get('skin, before', {}).get('points in the layer', 0), p['skin']['nearest to the skin']] for k, p in {**new, **moved}.items() if p['skin']['points in the layer']},
        'shapes another piece moves too': clash, 'not measured yet': left,
        'about the overlaps': 'taken at points strewn 1.5 mm apart on both surfaces: the same overlap can differ by some tenths of a millimeter between two versions of a shape'},
        'overlaps of new objects, worst first (mm, with, where, part)': worst, 'overlaps of moved shapes that have grown by more than 0.3 mm (now, before, with, where, part, shape)': grown,
        'sizes': sizes, 'new objects': new, 'moved shapes': moved}
    text = json.dumps(out, indent=1, ensure_ascii=False)
    import re
    text = re.sub(r'\[\s+([^\[\]{}]*?)\s+\]', lambda m: '[' + re.sub(r'\s*\n\s*', ' ', m[1]) + ']', text)  # short lists on one line
    open(f'{K.HERE}/measure.json', 'w').write(text)
    print('measure.json written;', 'not measured yet: ' + ', '.join(left) if left else 'everything measured')


if __name__ == '__main__':
    os.makedirs(KEPT, exist_ok=True)
    asked = sys.argv[1:] or [*NEW, *MOVED, *SIZES]
    assert set(asked) <= {*NEW, *MOVED, *SIZES, 'write'}, asked
    clean = dict(K.now.SHAPES), dict(over.CHANGED)
    for what in asked:
        if what == 'write':
            continue
        for d, kept in zip((K.now.SHAPES, over.CHANGED), clean):
            d.clear(), d.update(kept)
        got = SIZES[what]() if what in SIZES else new_part(what) if what in NEW else moved_shape(what)
        json.dump(got, open(f'{KEPT}/{what.replace(":", "+")}.json', 'w'), ensure_ascii=False)
        print(what, json.dumps(got, ensure_ascii=False)[:600], flush=True)
    write()
