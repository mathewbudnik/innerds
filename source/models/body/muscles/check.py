"""Measures muscles.glb, as written to disk, against the body it was made for, and writes measure.json.

    tools/blender-run.sh -P models/body/muscles/check.py

Needs tmp/parts.npz, which a full run of build.py writes. All lengths are in millimetres. The faces of the parts are searched
about every millimetre against bones and every two against everything else, not only at their corners.
"""
import json
import os
import re
import struct
import sys

import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
KIND = json.load(open(f'{ROOT}/research/body/bp3d-notes/groups.json'))
COUNTED, DIVIDED = 34000, 9000


# ------------------------------------------------------------------------------------------------------- the file itself
def read_glb(path):
    raw = open(path, 'rb').read()
    n = struct.unpack('<I', raw[12:16])[0]
    j, data = json.loads(raw[20:20 + n]), raw[28 + n:]

    def array(i):
        a = j['accessors'][i]
        view = j['bufferViews'][a['bufferView']]
        kind = {5126: np.float32, 5123: np.uint16, 5121: np.uint8, 5125: np.uint32}[a['componentType']]
        wide = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
        x = np.frombuffer(data, kind, a['count'] * wide, view.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, wide)
        return x / np.iinfo(kind).max if a.get('normalized') else x
    turn = lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1).astype(float)  # glTF has Y up
    parts = {}
    for node in j['nodes']:
        assert not {'matrix', 'translation', 'rotation', 'scale', 'children'} & set(node), node
        prim, = j['meshes'][node['mesh']]['primitives']
        at = prim['attributes']
        parts[node['name']] = dict(v=turn(array(at['POSITION'])) * 1000, n=turn(array(at['NORMAL'])), tendon=array(at['COLOR_0'])[:, 0],
                                   f=array(prim['indices']).reshape(-1, 3).astype(int), extras=node.get('extras', {}), attributes=sorted(at), material=prim.get('material'))
    return j, parts, len(raw)


doc, PART, size = read_glb(f'{HERE}/muscles.glb')
made = np.load(f'{HERE}/tmp/parts.npz')  # what build.py made: points, their places in the grid of fibres, that grid
divided = lambda pid: pid.endswith(('external-oblique', 'rectus-abdominis'))
r2 = lambda x, k=2: None if x is None or not np.isfinite(x) else round(float(x), k)
out = {}
count = lambda want: int(sum(len(p['f']) for pid, p in PART.items() if want(pid)))
out['file'] = {
    'parts': len(PART), 'megabytes': r2(size / 1e6), 'triangles': count(lambda q: True),
    'triangles counted against 34,000': count(lambda q: not divided(q)),
    'triangles in the divided originals (limit 9,000 a side)': {s: count(lambda q: divided(q) and q.startswith(s)) for s in ('left', 'right')},
    'extensions used': doc.get('extensionsUsed', []), 'materials': len(doc.get('materials', [])), 'textures': len(doc.get('textures', [])),
    'every part has "part" and "kind"': all(p['extras'].get('part') == pid and p['extras'].get('kind') == 'muscle' for pid, p in PART.items()),
    'attributes of every part': sorted({tuple(p['attributes']) for p in PART.values()})[0],
    'greatest difference from the built points, mm': r2(max(abs(p['v'] - made[f'{pid}/v']).max() for pid, p in PART.items()), 4),
}


# ----------------------------------------------------------------------------------------------------- one mesh at a time
def pieces(v, f):
    e, g = edges(f), np.arange(len(v))
    while True:
        low = g.copy()
        np.minimum.at(low, e[:, 0], g[e[:, 1]])
        np.minimum.at(low, e[:, 1], g[e[:, 0]])
        low = low[low]
        if (low == g).all():
            return len(np.unique(g))
        g = low


def spread(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {'median': r2(np.median(x)), '95 %': r2(np.percentile(x, 95)), 'greatest': r2(x.max())} if len(x) else None


out['meshes'] = {}
for pid, p in PART.items():
    v, f = p['v'], p['f']
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(c, axis=1) / 2
    side = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    _, used = np.unique(side, axis=0, return_counts=True)
    p['area'], p['fn'], p['tree'] = area, unit(c), plant(v, f)
    with_face = np.einsum('ijk,ik->ij', p['n'][f], p['fn'])
    x = crossings(v, f)
    p['points'], tri, share = strewn(v, f, 2.0)
    p['at'], p['grid'] = made[f'{pid}/at'], made[f'{pid}/grid']
    p['outer'] = (f[tri] < len(p['at'])).all(1)  # these lie on the outer face
    p['ways'], p['red'] = unit(np.einsum('kc,kcd->kd', share, p['n'][f[tri]])), (share * p['tendon'][f[tri]]).sum(1)
    out['meshes'][pid] = {
        'triangles': len(f), 'points': len(v), 'closed': bool((used == 2).all()), 'pieces': pieces(v, f), 'volume, cm3': r2(signed_volume(v, f) / 1000),
        'smallest triangle, mm2': r2(area.min(), 5), 'share of normals that agree with their triangle': r2((with_face > 0).mean(), 4),
        'pairs of triangles that cross': len(x), 'tendon share of the surface': r2((p['tendon'][f].mean(1) * area).sum() / area.sum())}


# -------------------------------------------------------------------------------------------------------- the neighbours
class Shape:
    """A shape of the body, or one of ours, that can say which points are inside it and how deep."""
    def __init__(self, v, f):
        self.lo, self.hi, self.v, self.f, self.kept = v.min(0), v.max(0), v, f, None

    @property
    def tree(self):
        self.kept = self.kept or plant(self.v, self.f)
        return self.kept

    def holds(self, p, apart):
        """The places of a part that lie inside this shape, and how deep: its faces are searched every `apart` mm."""
        v, f = p['v'], p['f']
        t = np.where(((v[f].max(1) > self.lo) & (v[f].min(1) < self.hi)).all(1))[0]
        t = t[near(v, f[t], self.tree)] if len(t) else t
        if not len(t):
            return np.zeros((0, 3)), np.zeros(0)
        q = strewn(v, f[t], apart)[0]
        return q, depth(self.tree, q)[0]


BODY = {}
for kind, names in KIND.items():
    if kind == 'skin':
        continue
    for name in sorted(set(names) - {''}):
        for e in bp3d.find(name):
            BODY[e['id']] = (name, kind, e)
shapes = {}


def shape(i):
    if i not in shapes:
        v, f = bp3d.arrays([BODY[i][2]])
        shapes[i] = Shape(v * 1000, f)
    return shapes[i]


def meets(p, i, slack=0):
    lo, hi = np.array(BODY[i][2]['bounds'], float)
    return (p.max(0) > lo - slack).all() and (p.min(0) < hi + slack).all()


GONE = re.compile(r'external oblique$', re.I)  # replaced by our two halves
ours = {pid: Shape(p['v'], p['f']) for pid, p in PART.items()}
out['depth in bone'], out['overlap with muscles'], out['overlap between our own parts'], out['overlap with vessels, nerves and organs'] = {}, {}, {}, {}


def account(p, q, d, apart):
    every = len(p['points']) * (2.0 / apart) ** 2
    return {'deepest': r2(d.max()), 'share of the surface, %': r2(100 * (d > .3).sum() / every, 1), 'where (x, y, z)': q[d.argmax()].round().astype(int).tolist()}


for pid, p in PART.items():
    bone, rest, soft = {}, {}, {}
    for i, (name, kind, e) in BODY.items():
        if GONE.search(name) or not meets(p['points'], i):
            continue
        q, d = shape(i).holds(p, 1.0 if kind == 'bones' else 2.0)
        if d.max(initial=0) > (.05 if kind == 'bones' else .3):
            {'bones': bone, 'muscles': rest}.get(kind, soft)[name] = account(p, q, d, 1.0 if kind == 'bones' else 2.0)
    order = lambda q: dict(sorted(q.items(), key=lambda t: -t[1]['deepest']))
    out['depth in bone'][pid] = {'deepest': max([q['deepest'] for q in bone.values()], default=0), 'bones': order(bone)}
    out['overlap with muscles'][pid], out['overlap with vessels, nerves and organs'][pid] = order(rest), order(soft)
    mine = {}
    for other, s in ours.items():
        if other != pid and (p['points'].max(0) > s.lo).all() and (p['points'].min(0) < s.hi).all():
            q, d = s.holds(p, 2.0)
            if d.max(initial=0) > .3:
                mine[other] = account(p, q, d, 2.0)
    out['overlap between our own parts'][pid] = order(mine)
print('CHECK neighbours done', flush=True)

# -------------------------------------------------------------------------------------------------------------- the skin
v, f = bp3d.arrays(bp3d.find('skin'))
v = v * 1000
mid = v[f].mean(1)
near = (mid[:, 2] > 760) & (abs(mid[:, 0]) < 240)
# It is one shell with an outer and an inner wall. From an outer face some rays escape without meeting the body again;
# from an inner one none can, but for stray ones through the eyes, the mouth or the nostrils.
whole = plant(v, f)
f, mid = f[near], mid[near]
n = unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]))
ways = unit(np.random.default_rng(1).normal(size=(24, 3)))
free = np.zeros(len(f), int)
for w in ways:
    d = np.where((n @ w)[:, None] < 0, w - 2 * (n @ w)[:, None] * n, w)
    ask = np.where(free < 3)[0]
    free[ask] += np.isnan(cast(whole, mid[ask] + n[ask] * .02, d[ask], 3000))
outer = free >= 3
OUTER, INNER = plant(v, f[outer]), plant(v, f[~outer])
out['skin'] = {}
for pid, p in PART.items():
    q = p['points']
    off, inner = abs(nearest(OUTER, q)[1]), nearest(INNER, q)[1]
    # Outside: rays leave without meeting the skin. Asked only of points near the surface.
    ask = np.where((off < 6) | (inner < 0))[0]
    escapes = np.zeros(len(q), int)
    for w in ways[:8]:
        escapes[ask] += np.isnan(cast(whole, q[ask], w, 3000))
    outside = escapes >= 2
    under = np.where(outside, -off, off)
    out['skin'][pid] = {'closest to the outer surface': r2(under.min()), 'where (x, y, z)': q[under.argmin()].round().astype(int).tolist(), 'median depth': r2(np.median(under)),
                        'points outside the body': int(outside.sum()), 'share of points inside the thickness of the skin, %': r2(100 * ((inner < -.02) & (inner > -4) & (off < 4)).mean(), 1)}
print('CHECK skin done', flush=True)

# ------------------------------------------------------------------------------------------ ends, lengths and thickness
own = lambda *names: {'own': names}
ATTACH = {  # part: (first row of the fibres, last row)
    'latissimus-dorsi': (['vertebra$', 'hip bone$', own('thoracolumbar-fascia')], ['humerus$']),
    'rectus-abdominis': (['hip bone$'], ['costal cartilage$', 'xiphoid', 'fifth rib$']),
    'quadratus-lumborum': (['hip bone$', 'fifth lumbar vertebra$'], ['twelfth rib$']),
    'masseter': (['zygomatic bone$', 'maxilla$', 'temporal bone$'], ['mandible$']),
    'temporalis': (['parietal bone$', 'frontal bone$', 'temporal bone$', 'sphenoid'], ['mandible$']),
    'lateral-pterygoid': (['sphenoid'], ['mandible$']),
    'medial-pterygoid': (['sphenoid', 'palatine bone$', 'maxilla$'], ['mandible$']),
    'epicranial-aponeurosis': ([own('left-frontal-belly-of-occipitofrontalis', 'right-frontal-belly-of-occipitofrontalis')], [own('left-occipital-belly-of-occipitofrontalis', 'right-occipital-belly-of-occipitofrontalis'), 'occipital bone$']),
    'frontal-belly-of-occipitofrontalis': ([own('orbicularis-oculi'), 'nasal bone$', 'frontal bone$'], [own('epicranial-aponeurosis')]),
    'occipital-belly-of-occipitofrontalis': (['occipital bone$', 'temporal bone$'], [own('epicranial-aponeurosis')]),
    'buccinator': (['maxilla$', 'mandible$', 'pterygomandibular raphe$', 'gingiva'], [own('orbicularis-oris')]),
    'levator-labii-superioris': (['maxilla$', 'zygomatic bone$'], [own('orbicularis-oris')]),
    'zygomaticus-minor': (['zygomatic bone$'], [own('orbicularis-oris')]),
    'zygomaticus-major': (['zygomatic bone$', 'temporal bone$'], [own('orbicularis-oris')]),
    'depressor-anguli-oris': (['mandible$'], [own('orbicularis-oris')]),
    'mentalis': (['mandible$'], ['^skin$']),
}
kept = {}


def target(side, want):
    """Everything an end may attach to: shapes of the same side or of the middle, and parts of ours."""
    key = json.dumps([side, want])
    if key not in kept:
        vs, fs, at = [], [], 0
        for w in want:
            if isinstance(w, dict):
                got = [(PART[q]['v'], PART[q]['f']) for name in w['own'] for q in (name, f'{side}-{name}') if q in PART]
            else:
                other = {'left': 'right', 'right': 'left'}.get(side, '-')
                es = [e for e in bp3d.search(w) if not re.search(rf'\b{other}\b', e['name'], re.I)]
                a, b = bp3d.arrays(es)
                got = [(a * 1000, b)]
            for a, b in got:
                vs.append(a)
                fs.append(b + at)
                at += len(a)
        kept[key] = plant(np.concatenate(vs), np.concatenate(fs))
    return kept[key]


def gap(tree, p):
    return abs(nearest(tree, p)[1])


def border_of(p, want):
    """Points every millimetre along the border of the outer face, where both ends of an edge are `want`ed."""
    outer = p['f'][(p['f'] < len(p['at'])).all(1)]
    e = border(outer)
    e = e[want[e].all(1)]
    if not len(e):
        return np.zeros((0, 3))
    a, b = p['v'][e[:, 0]], p['v'][e[:, 1]]
    return np.concatenate([i + (j - i) * np.linspace(0, 1, int(np.linalg.norm(j - i)) + 2)[:, None] for i, j in zip(a, b)])


def across(tree, p, n):
    """How thick a sheet is straight below points of its outer face: only where the ray leaves through the opposite face."""
    t = np.full(len(p), np.nan)
    for i, (a, d) in enumerate(zip(p, -n)):
        hit, m, _, far = tree.ray_cast(Vector(a + d * .02), Vector(d), 60)
        if hit is not None and m.dot(Vector(d)) > .7:
            t[i] = far + .02
    return t


out['ends'], out['fibres'], out['thickness'] = {}, {}, {}
for pid, p in PART.items():
    side, _, name = pid.partition('-') if pid.startswith(('left-', 'right-')) else ('', '', pid)
    g, at = p['grid'], p['at']
    if name in ATTACH:
        nv = g.shape[1]
        cut = name == 'rectus-abdominis'  # its top is cut out of the grid in the shape of three slips
        out['ends'][pid] = {}
        for label, row, want in (('origin', (at >= 0) & (at % nv == 0), ATTACH[name][0]), ('insertion', at < 0 if cut else (at >= 0) & (at % nv == nv - 1), ATTACH[name][1])):
            words = [', '.join(w['own']) + ' (ours)' if isinstance(w, dict) else re.sub(r'[\^$]|\\b', '', w).strip() for w in want]
            out['ends'][pid][label] = {'to': words, **spread(gap(target(side, want), border_of(p, row)))}
        long = np.linalg.norm(np.diff(g, axis=1), axis=2).sum(1)
        wide = lambda row: np.linalg.norm(np.diff(row, axis=0), axis=1).sum()
        out['fibres'][pid] = {'shortest': r2(long.min(), 1), 'median': r2(np.median(long), 1), 'longest': r2(long.max(), 1), 'width at the origin': r2(wide(g[:, 0]), 1), 'half way': r2(wide(g[:, nv // 2]), 1), 'at the insertion': r2(wide(g[:, -1]), 1)}
    # thickness: straight through the sheet from its outer face
    p['through'] = np.full(len(p['points']), np.nan)
    p['through'][p['outer']] = across(p['tree'], p['points'][p['outer']], p['ways'][p['outer']])
    flesh = p['outer'] & (p['red'] < .3)
    out['thickness'][pid] = {'all': spread(p['through']), 'flesh only': spread(p['through'][flesh]) if flesh.sum() > 5 else None}

# Ends that are not rows of fibres: borders told apart by where they lie, as (angle round the trunk, height).
low = lambda pts: pts[:, 2] < 935
fascia = PART['thoracolumbar-fascia']
tips = {}
for name in ('twelfth thoracic', 'first lumbar', 'second lumbar', 'third lumbar', 'fourth lumbar', 'fifth lumbar'):
    v = bp3d.arrays(bp3d.find(f'{name} vertebra'))[0] * 1000
    tips[name] = v[v[:, 1].argmax()]
q = border_of(fascia, np.full(len(fascia['at']), True))
out['ends']['thoracolumbar-fascia'] = {
    'tips of the spinous processes to the fascia': {k: r2(gap(fascia['tree'], t[None])[0]) for k, t in tips.items()},
    'border below z 935': {'to': ['hip bone', 'sacrum'], **spread(gap(target('', ['^sacrum', 'hip bone$']), q[low(q)]))}}
for side in ('left', 'right'):
    eo, sign = PART[f'{side}-external-oblique'], 1 if side == 'left' else -1
    ribs = ('fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth')
    of_rib = lambda r: [f'^{side} {r} rib$'] + ([f'^{side} {r} costal cartilage$'] if bp3d.search(f'^{side} {r} costal cartilage$') else [])
    hv = bp3d.arrays(bp3d.search(f'^{side} hip bone$'))[0] * 1000
    a = angle(hv * [sign, 1, 1])
    lip = np.array([(lambda q: q[q[:, 2].argmax()])(hv[abs(a - t) < 2]) for t in range(72, 112, 4)])  # the front half of the crest
    tubercle = nearest(target(side, ['hip bone$']), np.array([27.5 * sign, -138, 805.5]))[0]
    q = border_of(eo, eo['at'] < 0)
    cut = q[(abs(q[:, 0] * sign - np.interp(q[:, 2], *SEMILUNAR.T)) < 5) & (q[:, 1] < -120) & (q[:, 2] < 1080)]
    out['ends'][f'{side}-external-oblique'] = {
        'nearest point to each rib': {r: r2(np.nanmin(gap(target(side, of_rib(r)), eo['points']))) for r in ribs}, 'top of the front half of the iliac crest to the muscle': spread(gap(eo['tree'], lip)),
        'pubic tubercle to the muscle': r2(gap(eo['tree'], tubercle[None])[0]), 'cut edge at the linea semilunaris to the rectus': spread(gap(PART[f'{side}-rectus-abdominis']['tree'], cut))}
    for name, inside in (('internal-oblique', 0), ('transversus-abdominis', 4)):
        p = PART[f'{side}-{name}']
        q = border_of(p, np.full(len(p['at']), True))
        a, z = angle(q * [sign, 1, 1]), q[:, 2]
        out['ends'][f'{side}-{name}'] = {label: {'to': words, **spread(gap(target(side, want), q[where]))} for label, words, want, where in (
            ('back edge', ['thoracolumbar-fascia (ours)'], [own('thoracolumbar-fascia')], (a > 124) & (z > 965) & (z < 1016)),
            ('back edge to the internal oblique, which lies between it and the fascia', ['internal-oblique (ours)'], [own('internal-oblique')], (a > 124) & (z > 965) & (z < 1016) & (inside > 0)),
            ('iliac crest', ['hip bone'], ['hip bone$'], (a > 72) & (a < 117) & (z > 905) & (z < 962)),
            ('inguinal ligament', ['external-oblique (ours)'], [own('external-oblique')], (a > 56 + inside) & (a < 68) & (z < 893) & (z > 840)),
            ('its edge there to the internal oblique', ['internal-oblique (ours)'], [own('internal-oblique')], (a > 56 + inside) & (a < 68) & (z < 893) & (z > 840) & (inside > 0)),
            ('pubis', ['hip bone'], ['hip bone$'], z < 805.5),
            ('front edge', ['rectus-abdominis (ours)'], [own('rectus-abdominis')], (a < 42) & (z > 835) & (z < 1095)),
            ('upper edge at the seventh cartilage', ['costal cartilage'], ['seventh costal cartilage$'], (a > 33) & (a < 46) & (z > 1095))) if where.any()}
        out['ends'][f'{side}-{name}']['ribs to the upper edge'] = {r: r2(np.nanmin(gap(target(side, of_rib(r)), q[(z > 990)]))) for r in ribs[2:]}
    eye = PART[f'{side}-orbicularis-oculi']
    nu, nv = eye['grid'].shape[:2]
    q = border_of(eye, eye['at'] // nv == nu - 1)
    out['ends'][f'{side}-orbicularis-oculi'] = {'outer edge beside the nose': {'to': ['maxilla', 'frontal bone', 'nasal bone', 'lacrimal bone'], **spread(gap(target(side, ['maxilla$', 'frontal bone$', 'nasal bone$', 'lacrimal bone$']), q[abs(q[:, 0]) < 12]))}}
    quad, v = PART[f'{side}-quadratus-lumborum'], {}
    for r in ('first', 'second', 'third', 'fourth'):
        q = bp3d.arrays(bp3d.find(f'{r} lumbar vertebra'))[0] * 1000 * [sign, 1, 1]
        v[r] = r2(gap(quad['tree'], (q[q[:, 0].argmax()] * [sign, 1, 1])[None])[0])
    out['ends'][f'{side}-quadratus-lumborum']['tips of the lumbar transverse processes to its slips'] = v
straps = [q for q in PART if q.split('-', 1)[-1] in ('buccinator', 'levator-labii-superioris', 'zygomaticus-minor', 'zygomaticus-major', 'depressor-anguli-oris')]
out['ends']['orbicularis-oris'] = {'muscles that end in it': len(straps), 'their ends are off it by at most': r2(max(out['ends'][q]['insertion']['greatest'] for q in straps))}

# Beside published measurements, taken at the same place where the study names one. Source ids are those of sources.json.
def local(name, want):
    """Median thickness of the flesh at the outer points that `want` picks from x, z and the angle round the trunk."""
    got = {}
    for side, sign in (('left', 1), ('right', -1)):
        p = PART[f'{side}-{name}']
        v = p['points'] * [sign, 1, 1]
        got[side] = r2(np.nanmedian(p['through'][p['outer'] & want(v[:, 0], v[:, 2], angle(v)) & (p['red'] < .3)]), 1)
    return got


both = lambda get: {side: r2(get(f'{side}-'), 1) for side in ('left', 'right')}
fibre = lambda name, key: both(lambda q: out['fibres'][q + name][key])
volume = lambda name: both(lambda q: out['meshes'][q + name]['volume, cm3'])
thick = lambda name, key='median', of='flesh only': both(lambda q: out['thickness'][q + name][of][key])
flank = lambda x, z, a: (a > 55) & (a < 80) & (z > 980) & (z < 1015)  # front axillary line, midway between rib 12 and the crest
loin = lambda x, z, a: (a > 92) & (a < 108) & (z > 975) & (z < 995)  # further back, clear of the colon
near_navel = lambda q: abs(q['points'][abs(q['points'][:, 2] - 960) < 6, 0]).min()
out['beside published measurements (mm, cm3)'] = [dict(zip(('part', 'what', 'drawn', 'published', 'source'), row)) for row in [
    ('rectus-abdominis', 'thickness 2-3 cm above the navel', local('rectus-abdominis', lambda x, z, a: (x > 15) & (x < 40) & (z > 975) & (z < 995)), 'left 10.4 +/- 1.9, right 10.3 +/- 1.8 (75 men, ultrasound)', 'belly-wall-ultrasound-2016'),
    ('external-oblique', 'thickness at the front axillary line', local('external-oblique', flank), 'left 5.4 +/- 1.3, right 5.7 +/- 1.2 (75 men)', 'belly-wall-ultrasound-2016'),
    ('internal-oblique', 'thickness at the front axillary line', local('internal-oblique', flank), 'left 8.5 +/- 2.0, right 8.9 +/- 2.3 (75 men)', 'belly-wall-ultrasound-2016'),
    ('transversus-abdominis', 'thickness at the front axillary line', local('transversus-abdominis', flank), 'left 3.8 +/- 1.0, right 4.5 +/- 0.9 (75 men)', 'belly-wall-ultrasound-2016'),
    ('internal-oblique', 'thickness further back, clear of the colon', local('internal-oblique', loin), 'as above', 'belly-wall-ultrasound-2016'),
    ('transversus-abdominis', 'thickness further back, clear of the colon', local('transversus-abdominis', loin), 'as above', 'belly-wall-ultrasound-2016'),
    ('quadratus-lumborum', 'volume', volume('quadratus-lumborum'), '32.6 a side: 65.2 for both sides together, L1 to S1 (CT and MRI)', 'back-muscles-3d-2026'),
    ('rectus-abdominis', 'distance between the two muscles at the navel (width of the linea alba)', r2(sum(near_navel(PART[f'{q}-rectus-abdominis']) for q in ('left', 'right')), 1), '20.3 +/- 12.0 (120 adults, CT)', 'belly-wall-ct-2020'),
    ('rectus-abdominis', 'linea semilunaris from the midline at the navel', r2(np.interp(960, *SEMILUNAR.T), 1), 'about 70', 'gray-1918'),
    ('latissimus-dorsi', 'thickness of the flesh', thick('latissimus-dorsi'), '13.0 +/- 2.3 at rest (44 healthy adults, ultrasound)', 'latissimus-ultrasound-2019'),
    ('latissimus-dorsi', 'width of the tendon at the humerus', fibre('latissimus-dorsi', 'at the insertion'), '48.4 +/- 11.7 (32 tendons)', 'latissimus-tendon-2026'),
    ('thoracolumbar-fascia', 'thickness', out['thickness']['thoracolumbar-fascia']['all']['median'], '1.63 +/- 0.38 and 1.88 +/- 0.60 on the two sides (46 weightlifters)', 'fascia-ultrasound-2025'),
    ('masseter', 'thickness of the thickest twentieth', thick('masseter', '95 %'), '9.7 +/- 1.5 at rest (20 men); 11.8 +/- 1.2 at rest (25 men)', 'masseter-ultrasound-1991, masseter-ultrasound-2001'),
    ('masseter', 'volume', volume('masseter'), '17.6 falling to 16.1 in ten years (93 adults, CT); 29.5 (12 adults, MRI)', 'chewing-muscles-ct-2026, chewing-muscles-mri-2009'),
    ('temporalis', 'volume', volume('temporalis'), '20.1 falling to 16.3 in ten years (93 adults, CT)', 'chewing-muscles-ct-2026'),
    ('lateral-pterygoid', 'volume', volume('lateral-pterygoid'), '9.5 left, 10.2 right (12 adults, MRI)', 'chewing-muscles-mri-2009'),
    ('medial-pterygoid', 'volume', volume('medial-pterygoid'), '8.7 left, 8.9 right (12 adults, MRI)', 'chewing-muscles-mri-2009'),
    ('frontal-belly-of-occipitofrontalis', 'thickness', thick('frontal-belly-of-occipitofrontalis'), '0.35 (93 men, ultrasound)', 'forehead-ultrasound-2025'),
    ('occipital-belly-of-occipitofrontalis', 'width', fibre('occipital-belly-of-occipitofrontalis', 'half way'), '60.9 +/- 8.7 (26 half heads)', 'occipital-belly-2015'),
    ('occipital-belly-of-occipitofrontalis', 'height', fibre('occipital-belly-of-occipitofrontalis', 'median'), '31.7 +/- 7.5 (26 half heads)', 'occipital-belly-2015'),
    ('orbicularis-oculi', 'thickness', thick('orbicularis-oculi'), '1.56 +/- 0.45 (52 adults, ultrasound); 0.74 +/- 0.11 in the upper lid', 'eye-ring-ultrasound-2025, upper-lid-ultrasound-2007'),
    ('levator-labii-superioris', 'length', fibre('levator-labii-superioris', 'median'), '24.7 (20 half faces)', 'levator-labii-1997'),
    ('levator-labii-superioris', 'width at the origin', fibre('levator-labii-superioris', 'width at the origin'), '16.0', 'levator-labii-1997'),
    ('levator-labii-superioris', 'width at the insertion', fibre('levator-labii-superioris', 'at the insertion'), '11.2', 'levator-labii-1997'),
    ('levator-labii-superioris', 'thickness of the thickest twentieth', thick('levator-labii-superioris', '95 %'), '3.57', 'levator-labii-1997'),
    ('zygomaticus-major', 'length', fibre('zygomaticus-major', 'median'), '41.8 +/- 6.2 (75 older patients, CT)', 'zygomaticus-major-ct-2026'),
    ('zygomaticus-major', 'width at the origin', fibre('zygomaticus-major', 'width at the origin'), '6.0 +/- 1.4', 'zygomaticus-major-ct-2026'),
    ('zygomaticus-major', 'width at the insertion', fibre('zygomaticus-major', 'at the insertion'), '4.4 +/- 1.4', 'zygomaticus-major-ct-2026'),
    ('depressor-anguli-oris', 'width at the origin', fibre('depressor-anguli-oris', 'width at the origin'), '39 (10 half faces)', 'depressor-anguli-2021'),
    ('mentalis', 'length', fibre('mentalis', 'median'), '18.0 +/- 3.9 (44 muscles)', 'mentalis-2021'),
    ('mentalis', 'width half way', fibre('mentalis', 'half way'), '10.9 +/- 3.0', 'mentalis-2021'),
    ('mentalis', 'thickness of the thickest twentieth', thick('mentalis', '95 %'), '4.0 +/- 1.4', 'mentalis-2021'),
    ('buccinator, epicranial-aponeurosis, occipital-belly-of-occipitofrontalis', 'thickness', 'see "thickness"', 'none found', ''),
]]

# Are the bones on the two sides mirror images? Each left bone against the mirrored right one, each middle bone against itself.
sides = out['left and right: distance of a bone from the mirror image of its partner, or of itself in the middle'] = {}
pairs = ['hip bone', 'humerus', 'scapula', 'temporal bone', 'zygomatic bone', 'maxilla', 'parietal bone', 'nasal bone', 'palatine bone', 'lacrimal bone']
pairs += [f'{r} rib' for r in ('fifth', 'sixth', 'seventh', 'eighth', 'ninth', 'tenth', 'eleventh', 'twelfth')] + [f'{r} costal cartilage' for r in ('fifth', 'sixth', 'seventh')]
for name in pairs + ['mandible', 'frontal bone', 'occipital bone', 'sphenoid', 'sacrum', 'skin']:
    (v, _), (w, g) = (bp3d.arrays(bp3d.search(rf'^{side} {name}$' if name in pairs else rf'^{name}\b')) for side in ('left', 'right'))
    sides[name] = spread(gap(plant(w * [-1000, 1000, 1000], g), v[::max(1, len(v) // 6000)] * 1000))
json.dump(out, open(f'{HERE}/measure.json', 'w'), indent=1)

# ----------------------------------------------------------------------------------------------------- a short account
print('CHECK', out['file'])
for q in out['beside published measurements (mm, cm3)']:
    print('BESIDE', *q.values(), sep=' | ')
for pid in PART:
    m, b, s, t = out['meshes'][pid], out['depth in bone'][pid], out['skin'][pid], out['thickness'][pid]
    flags = [k for k, bad in (('OPEN', not m['closed']), ('PIECES', m['pieces'] > 1), ('ZERO', m['smallest triangle, mm2'] < 1e-3), ('INWARD', m['volume, cm3'] <= 0), ('BONE', b['deepest'] > 1), ('OUTSIDE', s['points outside the body'] > 0)) if bad]
    ends = {k: (q.get('median'), q.get('greatest')) for k, q in out['ends'].get(pid, {}).items() if isinstance(q, dict) and 'greatest' in q}
    print('CHECK', pid, '| x', m['pairs of triangles that cross'], '| least', m['smallest triangle, mm2'], '| normals', m['share of normals that agree with their triangle'], '| bone', b['deepest'], next(iter(b['bones']), ''), '| skin', s['closest to the outer surface'], s['share of points inside the thickness of the skin, %'], '| thick', t['all'], '| ends', ends, *flags)
for title in ('overlap with muscles', 'overlap between our own parts', 'overlap with vessels, nerves and organs'):
    for pid, q in out[title].items():
        big = {k: (w['deepest'], w['share of the surface, %'], w['where (x, y, z)']) for k, w in q.items() if w['deepest'] > 1}
        if big:
            print('OVERLAP', title[13:], '|', pid, big)
