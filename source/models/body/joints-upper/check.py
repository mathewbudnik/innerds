"""Measures joints-upper.glb as it is on disk against the body as the map will show it: the snapshot in models/body/now with every shape that this piece
and the others have changed since (their reshaped.npz) in its new place. Millimetres.

    python3 models/body/joints-upper/check.py [part ...]      measures these parts (the ligaments of a shoulder, an elbow and the two long bands of the spine under the name of the lump they were cut from) (all without names) and writes measure.json once all are measured

For every part: is its skin closed, turned outward, free of empty triangles and of places where it crosses itself; its sizes beside published ones; how its ends
grip their bones; how deep it and any of the 2,132 shapes of the body lie in each other (over 0.5 mm, worst first); how far it stays from the skin. Then what became of the shapes that were moved to make room."""
import glob, json, os, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
os.environ.setdefault('NUMBA_NUM_THREADS', '3'); os.environ.setdefault('NUMBA_CACHE_DIR', f'{HERE}/tmp/numba'); sys.dont_write_bytecode = True     # before numba is loaded, or it writes beside the neighbors' scripts
import numba as nb
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
sys.path[1:1] = [f'{ROOT}/tools', f'{ROOT}/models/body/nerves']     # after this folder: the nerves have a check.py too, which runs and writes when it is loaded
import body_now as now, bp3d, geom as G  # noqa: E402
A = lambda *p: np.array(p, float); unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12); KEPT = f'{HERE}/tmp/measured'; MOVED = {}
for q in sorted(glob.glob(f'{ROOT}/models/body/*/reshaped.npz')): d = np.load(q); MOVED.update({k[:-2]: (d[k], d[k[:-1] + 'f']) for k in d.files if k.endswith('|v')})
key = lambda sid: ':'.join(sid.split(':')[:2]); raw = lambda sid: MOVED.get(key(sid)) or now.shape(sid)     # metres

# a point on each shape of a part (left side), to know them by
SHAPES = {'spine-ligaments': {'anterior longitudinal': (-.65, -67, 1240), 'supraspinous': (-.65, 1, 1240)}, 'nuchal-ligament': {'sheet': (-.65, -40, 1450)},
          'shoulder-ligaments': {'coracoacromial': (142, -84, 1338), 'trapezoid': (120, -74, 1341), 'conoid': (108, -66, 1336), 'acromioclavicular': (145, -65, 1352), 'capsule': (150, -58, 1296), 'coracohumeral': (155, -92, 1336)},
          'elbow-ligaments': {'ulnar collateral': (191, -69, 1031), 'ulnar transverse': (199, -62, 1026), 'annular': (232, -83, 1028), 'radial collateral': (242.6, -69, 1041), 'radial collateral to the ulna': (237, -58, 1038)},
          'wrist-disc': {'disc': (244, -113, 810)}, 'extensor-retinaculum': {'band': (258, -93, 812)}, 'hand-sesamoids': {'inner': (295.6, -146, 763.6), 'outer': (297.8, -151.9, 766.8)}, 'adductor-pollicis': {'end': (296, -144, 765)}, 'jaw-disc': {'disc': (45, -98, 1503)}}
SHAPES.update({'posterior-longitudinal-ligament': {'posterior longitudinal': (-1, -50, 1150)}, 'transverse-ligament-of-atlas': {'transverse': (-.6, -62, 1469)}, 'alar-ligament': {'alar': (8, -74, 1481)}, 'glenoid-labrum': {'labrum': (150, -70, 1325)}, 'subacromial-bursa': {'bursa': (180, -80, 1336)},
               'temporomandibular-ligament': {'temporomandibular': (55, -102, 1495)}, 'sphenomandibular-ligament': {'sphenomandibular': (34, -100, 1486)}, 'stylomandibular-ligament': {'stylomandibular': (39, -95, 1468)}})
# the ligaments between the arches of the vertebrae, by their middles, from the second neck vertebra down
ARCH = ['axis'] + [f'{x}-cervical-vertebra' for x in 'third fourth fifth sixth seventh'.split()] + [f'{x}-thoracic-vertebra' for x in 'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split()] + [f'{x}-lumbar-vertebra' for x in 'first second third fourth fifth'.split()] + ['sacrum']
SHAPES['ligamenta-flava'] = {f'{a} to {b}': (-1, y, z) for a, b, y, z in zip(ARCH, ARCH[1:], (-57, -59, -62, -64, -62, -56, -50, -43, -36, -27, -22, -18, -20, -24, -29, -36, -45, -56, -64, -66, -61, -51, -39), (1441, 1427, 1415, 1402, 1389, 1373, 1356, 1336, 1316, 1291, 1263, 1231, 1202, 1174, 1148, 1122, 1086, 1058, 1031, 1003, 977, 951, 921))}
CUT = json.load(open(f'{HERE}/cut.json'))     # parts that were one lump until 2026-12-29: they are measured together, under the name of the lump
# the bones each shape has to hold on to
ONE = {'mandible', 'sphenoid-bone', 'occipital-bone', 'spinal-discs', *ARCH, 'atlas'}     # these have no left and right
HOLDS = {'posterior longitudinal': ['axis', 'spinal-discs', 'sacrum'], 'transverse': ['atlas'], 'alar': ['axis', 'occipital-bone'], 'labrum': ['scapula'], 'temporomandibular': ['temporal-bone', 'mandible'], 'sphenomandibular': ['sphenoid-bone', 'mandible'], 'stylomandibular': ['temporal-bone', 'mandible'], **{f'{a} to {b}': [a, b] for a, b in zip(ARCH, ARCH[1:])},
         'coracoacromial': ['scapula'], 'trapezoid': ['scapula', 'clavicle'], 'conoid': ['scapula', 'clavicle'], 'acromioclavicular': ['clavicle', 'scapula'], 'capsule': ['scapula', 'humerus'], 'coracohumeral': ['scapula', 'humerus', 'supraspinatus', 'subscapularis'],
         'ulnar collateral': ['humerus', 'ulna'], 'ulnar transverse': ['ulna'], 'annular': ['ulna'], 'radial collateral': ['humerus'], 'radial collateral to the ulna': ['humerus', 'ulna'], 'band': ['radius', 'pisiform', 'triquetral']}


def glb(path):
    raw = open(path, 'rb').read(); n = struct.unpack('<I', raw[12:16])[0]; j, data = json.loads(raw[20:20 + n]), raw[28 + n:]
    def arr(i):
        a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; t = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a['componentType']]; k = {'SCALAR': 1, 'VEC3': 3}[a['type']]
        return np.frombuffer(data, t, a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    for q in j['nodes']:
        assert not {'matrix', 'rotation', 'scale', 'translation'} & set(q), 'a transform is left in the file'
        for m in j['meshes'][q['mesh']]['primitives']: x = arr(m['attributes']['POSITION']).astype(float) * 1000; yield q['extras'], np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1), arr(m['indices']).reshape(-1, 3).astype(int)


def welded(v, f, at=3):
    u, i = np.unique(v.round(at), axis=0, return_inverse=True); f = i.ravel()[f]; return u, f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


area = lambda v, f: np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2


@nb.njit(cache=True, parallel=True)
def _crossings(p, q, ep, a, b, c, tri):
    """edges that pass through a triangle of the same mesh with which they share no corner"""
    out = np.zeros(len(p), np.int64)
    for i in nb.prange(len(p)):
        d = q[i] - p[i]
        for t in range(len(a)):
            if ep[i, 0] == tri[t, 0] or ep[i, 0] == tri[t, 1] or ep[i, 0] == tri[t, 2] or ep[i, 1] == tri[t, 0] or ep[i, 1] == tri[t, 1] or ep[i, 1] == tri[t, 2]: continue
            e1, e2 = b[t] - a[t], c[t] - a[t]; h0, h1, h2 = d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]; det = e1[0] * h0 + e1[1] * h1 + e1[2] * h2
            if abs(det) < 1e-12: continue
            s = p[i] - a[t]; u = (s[0] * h0 + s[1] * h1 + s[2] * h2) / det
            if u < 0 or u > 1: continue
            k0, k1, k2 = s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]; w = (d[0] * k0 + d[1] * k1 + d[2] * k2) / det
            if w < 0 or u + w > 1: continue
            x = (e2[0] * k0 + e2[1] * k1 + e2[2] * k2) / det
            if 0 < x < 1: out[i] += 1
    return out


def crossings(v, f):
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); n = _crossings(v[e[:, 0]], v[e[:, 1]], e, v[f[:, 0]], v[f[:, 1]], v[f[:, 2]], f); return e[n > 0]


_solid = {}
def shape(sid):
    if sid not in _solid:
        if len(_solid) > 25: _solid.clear()
        v, f = raw(sid); _solid[sid] = welded(v * 1000, f, 2)
    return _solid[sid]


def part_of_body(pid):
    q = [raw(k) for k, s in now.SHAPES.items() if s['part'] in pid.split()]; n = np.cumsum([0] + [len(v) for v, _ in q]); return welded(np.vstack([v for v, _ in q]) * 1000, np.vstack([f + k for (_, f), k in zip(q, n)]), 2)


def field(v, f, near=None, reach=3.):
    """distance field of a shape, of its triangles near some points only"""
    n = G.pseudo_normals(v, f); a = area(v, f); ok = a > 1e-7
    if near is not None: c = v[f].mean(1); r = np.linalg.norm(v[f] - c[:, None], axis=2).max(1); ok &= near.query(c)[0] < r + reach
    f, a, n = f[ok], a[ok], (n[ok] if len(n) == len(ok) else n)
    if not len(f): return None
    p, i = G.scatter(v, f, a, 1.); F = G.Field.__new__(G.Field); F.names = ['']; F.load((p, i, v[f], n, np.zeros(len(f), int))); return F


def section(v, f, at, n):
    """a cut through a closed skin: its area, its greatest width and the direction of that"""
    at, n = np.asarray(at, float), unit(np.asarray(n, float)); s = (v - at) @ n; q = f[(s[f].min(1) < 0) & (s[f].max(1) >= 0)]; total = np.zeros(3); P = []
    for t in q:
        x = [v[a] + (v[b] - v[a]) * s[a] / (s[a] - s[b]) for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if (s[a] < 0) != (s[b] < 0)]; o = np.cross(v[t[1]] - v[t[0]], v[t[2]] - v[t[0]])
        if len(x) == 2: a, b = x if np.cross(n, o) @ (x[1] - x[0]) > 0 else x[::-1]; total += np.cross(a - at, b - at); P += [a, b]
    if not P: return 0., 0., A(0, 0, 0)
    P = np.array(P); e1 = unit(np.cross(n, A(.3, .5, .8))); e2 = np.cross(n, e1); t = np.linspace(0, np.pi, 60)[:, None]; D = np.cos(t) * e1 + np.sin(t) * e2; w = np.ptp(P @ D.T, axis=0); return abs(total @ n) / 2, w.max(), D[w.argmax()]


def through(v, f, p):
    """thickness of a sheet at the places nearest to p: from face to face along its own normal"""
    p = np.atleast_2d(p); c = v[f].mean(1); n = unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])); i = cKDTree(c).query(p)[1]; return G.rays(v, f, c[i] - n[i] * .01, -n[i])[1] + .01


def grip(v, f, bone):
    """where a shape sinks into a bone: for every separate place its middle, its extent and how deep it goes"""
    a = area(v, f); p, _ = G.scatter(v, f, a, .4); p = np.vstack([p, v]); d = bone(p, reach=6.)[0]; q, e = p[d < .05], d[d < .05]
    if not len(q): return [dict(gap=round(float(d.min()), 2))]
    pairs = cKDTree(q).query_pairs(1.5, output_type='ndarray'); n, l = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), (len(q),) * 2), directed=False); out = []
    for k in range(n):
        x = q[l == k]
        if len(x) < 12: continue
        c = x.mean(0); w = np.linalg.svd(x - c, full_matrices=False)[2]; out.append(dict(middle=c.round(1).tolist(), extent=[round(float(np.ptp((x - c) @ w[i])), 1) for i in (0, 1)], deep=round(float(-e[l == k].min()), 2)))
    return sorted(out, key=lambda x: -x['extent'][0])[:4]


points = lambda k, s: raw(k)[0] if key(k) in MOVED else np.asarray(now._V[s['v'][0]:s['v'][0] + s['v'][1]])
BOX = {k: (p.min(0) * 1000, p.max(0) * 1000) for k, s in now.SHAPES.items() for p in [points(k, s)] if len(p)}     # a shape that a piece has taken out is empty


def overlaps(v, f, names, but):
    """every shape of the body that lies in this part, or this part in it, by more than half a millimetre: {part: (depth, place, which of my shapes, room)};
    room: how far the neighbor keeps from the nearest bone or disc round that place (negative: it runs inside the bone in the source itself)"""
    a = area(v, f); p, i = G.scatter(v, f, a, .6); own = field(v, f); tree = cKDTree(p); lo, hi = v.min(0), v.max(0); out = {}
    for sid, (b0, b1) in BOX.items():
        if (b0 > hi).any() or (b1 < lo).any() or now.SHAPES[sid]['part'] in ('skin', *but): continue
        q, g = shape(sid); F = field(q, g, tree, 2.5); here = ((p > b0) & (p < b1)).all(1); deep = []
        if F is None:
            some = p[here][::max(1, here.sum() // 40)]
            if len(some) and G.inside(q, g, some).mean() > .5: deep.append((9., some[0], names[i[here][0]]))
        else:
            d = np.full(len(p), 9.); d[here] = F(p[here], reach=6.)[0]; k = np.argsort(d)[:200]; k = k[d[k] < -.4]
            if len(k): k = k[G.inside(q, g, p[k])]
            if len(k): deep.append((-d[k[0]], p[k[0]], names[i[k[0]]]))
            near = g[tree.query(q[g].mean(1))[0] < np.linalg.norm(q[g] - q[g].mean(1)[:, None], axis=2).max(1) + 2.5]; y, _ = G.scatter(q, near, area(q, near), .6); y = y[((y > lo) & (y < hi)).all(1)]
            if len(y):
                d = own(y, reach=6.)[0]; k = np.argsort(d)[:200]; k = k[d[k] < -.4]
                if len(k): k = k[G.inside(v, f, y[k])]
                if len(k): deep.append((-d[k[0]], y[k[0]], names[i[tree.query(y[k[0]])[1]]]))
        if deep:
            m = max(deep, key=lambda x: x[0]); part = now.SHAPES[sid]['part']; x = (round(float(m[0]), 2), m[1].round(0).tolist(), str(m[2]))
            if x[0] > max(.5, out.get(part, (0,))[0]):
                room = None
                if now.SHAPES[sid]['material'] not in ('bone', 'cartilage'):
                    at = cKDTree(m[1][None]); w, _ = G.scatter(q, k := g[at.query(q[g].mean(1))[0] < 8], area(q, k), .5); w = w[np.linalg.norm(w - m[1], axis=1) < max(4, m[0] + 1.5)]; gaps = []
                    for b, (c0, c1) in BOX.items():
                        if len(w) and now.SHAPES[b]['material'] in ('bone', 'cartilage') and (c0 - 6 < m[1]).all() and (c1 + 6 > m[1]).all() and (B := field(*shape(b), at, 8.)) is not None: gaps.append(float(B(w, reach=9.)[0].min()))
                    room = round(min(gaps), 1) if gaps else None
                out[part] = x + (room,)
    return dict(sorted(out.items(), key=lambda y: -y[1][0]))


def skin(v, f):
    """distance to the inner face of the skin, which is a shell (negative: so deep in the skin), and whether the body closes round every point (rays to four sides meet the skin)"""
    q, g = part_of_body('skin'); lo, hi = v.min(0) - 60, v.max(0) + 60; c = q[g]; k = ((c.max(1) > lo) & (c.min(1) < hi)).all(1); p, _ = G.scatter(v, f, area(v, f), 2.); F = field(q, g[k]); d = F(np.vstack([p, v]), reach=70.)[0]; some = p[::max(1, len(p) // 250)]
    return round(float(d.min()), 1), bool(np.mean([(G.rays(q, g, some, np.repeat(A(*x)[None], len(some), 0))[0] > 0).all() for x in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]) == 1)


def rim(v, f, bone):
    """the places where a shape sinks into a bone"""
    p, _ = G.scatter(v, f, area(v, f), .5); return p[bone(p, reach=6.)[0] < .05]


# ---------------------------------------------------------------- sizes beside published ones (left side, or the right side mirrored)
def sizes(kind, S, bone, holds):
    """what was measured, in mm, with the published range: mean and twice its spread both ways, or the lowest and highest of several means; every range is that of the study named beside it"""
    out = []; add = lambda what, x, lo=None, hi=None, src='': out.append(dict(what=what, mm=round(float(x), 2), **({} if lo is None else dict(published=[lo, hi], source=src, within=bool(lo <= x <= hi)))))
    ends = lambda n, b, k=0: A(*holds[n][b][k]['middle'])
    def middle(n, a, b):     # a cut across the fibres half way between two ends: width, mean thickness, area
        c, d = (a + b) / 2, b - a; v, f = S[n]; near = cKDTree(v).query(c)[1]; s, w, _ = section(v, f, v[near], d); return w, s / w, s
    if kind == 'shoulder-ligaments':
        q = holds['coracoacromial']['scapula']; cor, acr = sorted(q[:2], key=lambda x: x['middle'][0]); w, t, _ = middle('coracoacromial', A(*cor['middle']), A(*acr['middle']))
        add('coracoacromial: length between its ends', np.linalg.norm(A(*cor['middle']) - A(*acr['middle'])), 23, 44, 'coracoacromial2019, coracoacromial2009'); add('coracoacromial: end on the coracoid', cor['extent'][0], 11, 49, 'coracoacromial2019'); add('coracoacromial: end on the acromion', acr['extent'][0], 4.6, 20.6, 'coracoacromial2019'); add('coracoacromial: mean thickness', t, .6, 1.9, 'coracoacromial2019, coracoacromial2009')
        tip = S['clavicle'][:, 0].max()
        for n, cl, co, far, src in (('trapezoid', ((8, 29.5), (5.7, 20)), ((10.9, 26), (5, 16)), (15.5, 32.8), 'rios2007'), ('conoid', ((10, 30), (3, 11)), ((10, 18), (3, 12.5)), (23.2, 46.4), 'clavicle2022')):     # that review's range for the trapezoid (9 to 24) does not hold its own mean, 25.3: so the two groups of rios2007, 25.4 and 22.9, SD 3.7
            for b, size in (('clavicle', cl), ('scapula', co)): e = holds[n][b][0]['extent']; add(f'{n}: end on the {b}, long', e[0], *size[0], 'clavicle2022'); add(f'{n}: end on the {b}, wide', e[1], *size[1], 'clavicle2022')
            add(f'{n}: middle of its end to the outer end of the clavicle', tip - ends(n, 'clavicle')[0], *far, src)
        v = S['acromioclavicular'][0]; add('acromioclavicular: reach from the end of the clavicle inward', tip - v[:, 0].min(), 2.9, 10.5, 'clavicle2022')
        w, t, s = middle('coracohumeral', ends('coracohumeral', 'scapula'), ends('coracohumeral', 'humerus')); add('coracohumeral: cut across, square mm', s, 16, 66, 'coracohumeral2020'); q, g = S['coracohumeral']; add('coracohumeral: thickness at its thickest place', np.percentile(through(q, g, q), 95), 1.5, 4.2, 'coracohumeral2020')
        for x, lo in (('supraspinatus', 3), ('subscapularis', 5)): add(f'coracohumeral: merges with the {x} over', holds['coracohumeral'][x][0]['extent'][0], lo, 22, 'coracohumeral2025')
        for place, p, lo, hi, src in (('in front', (147, -96, 1308), .8, 2., 'capsule2023'), ('behind', (152, -51, 1318), .8, 1.6, 'capsule2021'), ('below', (146, -73, 1291), .8, 3.2, 'capsule2018, capsule2023')): add(f'capsule: thickness {place}', np.median(through(*S['capsule'], np.array(p) + np.random.default_rng(0).normal(0, 2, (15, 3)))), lo, hi, src)
        q = bone.points('scapula'); c = A(142.6, -66.9, 1308.7); q = q[(abs((q - c) @ A(.853, -.439, .281)) < 3) & (np.linalg.norm(q - c, axis=1) < 26)]; n, g = S['axillary nerve']; p, _ = G.scatter(n, g, area(n, g), .5); add('axillary nerve: to the lowest point of the rim of the socket (published mean 12.4, axillary2004)', cKDTree(p).query(q[q[:, 2].argmin()])[0])
        d = field(*S['capsule'])(p, reach=20.)[0]; k = (p[:, 0] > 138) & (p[:, 0] < 152) & (d < 9); add('axillary nerve beneath the joint: to the capsule, nearest', d[k].min()); add('axillary nerve beneath the joint: to the capsule, mean (published mean 2.5, axillary2004)', d[k].mean())
    if kind == 'elbow-ligaments':
        v, f = S['ulnar collateral']; h = ends('ulnar collateral', 'humerus'); front = v[v[:, 1] < np.percentile(v[:, 1], 12)]; add('ulnar collateral: front bundle, from the epicondyle to the tubercle of the ulna', np.linalg.norm(h - A(197.7, -69.7, 1023)), 18, 31, 'ucl2018, ucl2005')
        s, w, _ = section(v, f, A(*v[cKDTree(v).query(A(194, -68, 1032))[1]]), A(.6, 0, -.8)); add('ulnar collateral: width half way', w); add('ulnar collateral: thickness, front', np.median(through(v, f, front)))
        v, f = S['annular']; q = v[v[:, 1] < v[:, 1].min() + 3]; add('annular: height in front', np.ptp(q[:, 2]), 8.1, 10.9, 'annular2018'); add('annular: thickness', np.median(through(v, f, q)))
        for n, b in (('radial collateral', None), ('radial collateral to the ulna', 'ulna')): v = S[n][0]; add(f'{n}: length', np.linalg.norm(v[v[:, 2].argmax()] - v[v[:, 2].argmin()]))
        add('radial collateral: hold on the humerus, long', holds['radial collateral']['humerus'][0]['extent'][0], 6.4, 12.5, 'rcl2014'); n = 'radial collateral to the ulna'; r = rim(*S[n], bone('humerus')); c = r.mean(0); across = unit(np.cross(S[n][0].mean(0) - c, bone('humerus')(c[None])[1][0])); add(f'{n}: hold on the humerus, wide', np.ptp(r @ across), .6, 4.7, 'lucl2017'); foot = rim(*S[n], bone('ulna')); top = bone.points('radius')[:, 2].max()
        add(f'{n}: hold on the ulna, long', holds[n]['ulna'][0]['extent'][0], 7.5, 11, 'lucl2013'); add(f'{n}: upper end of that hold below the head of the radius (published mean 13.6, lucl2013)', top - foot[:, 2].max()); add(f'{n}: lower end of it (published mean 23, lucl2013)', top - foot[:, 2].min())
    if kind == 'wrist-disc':
        v, f = S['disc']; add('from the radius to the ulna', np.ptp(v[:, 0]), 11.7, 26.3, 'tfcc2025'); add('front to back along the radius', np.ptp(v[v[:, 0] > 249][:, 1]), 3.6, 15.6, 'tfcc2025'); add('thickness in the middle', np.median(through(v, f, np.array([(245, -114, 810)]) + np.random.default_rng(0).normal(0, 1, (15, 3)))), .6, 1.6, 'tfcc2025b')
    if kind == 'extensor-retinaculum':
        v, f = S['band']; turn = lambda q: (lambda t: np.where(t > 5.2, t - 2 * np.pi, t))(np.arctan2(q[..., 1] + 117, q[..., 0] - 254) % (2 * np.pi)); a = turn(v); q, _ = G.scatter(v, f, area(v, f), .3); b = turn(q); way = lambda x, y: G.arc(np.array([q[abs(b - t) < .1].mean(0) for t in np.linspace(x, y, 24)]))[-1]     # evenly scattered points, so that the line through their middles is smooth
        x, y = S['tips']; near = lambda t: q[abs(b - t) < .1].mean(0); add('from one styloid process to the other, straight across', np.linalg.norm(near(turn(x)) - near(turn(y))), 46.7, 53.9, 'retinaculum2026'); add('the same along its curve', way(turn(x), turn(y)))
        add('along its curve from the ridge on the back of the radius to the styloid process of the ulna (that study: its two strips together 44.4, so that its width between the processes is the straight one)', way(turn(S['ridge']), turn(y))); add('whole length, on to the pisiform bone', way(a.min() + .1, a.max() - .1) + 4)
        # heights along the forearm, after the dissections; the 13.6 mm seen in MRI (retinaculum2013) is not followed
        for name, tip, up, down, total in (('thumb side', x, (18.1, 29.7), (.6, 11), (22.1, 37.3)), ('little finger side', y, (-.4, 5.2), (12.7, 23.1), (14.5, 26.1))):
            t = float(np.clip(turn(tip), a.min() + .12, a.max() - .12)); z = q[abs(b - t) < .07][:, 2]; add(f'{name}: above the tip of the {"radius" if tip is x else "ulna"}', z.max() - tip[2], *up, 'retinaculum2022'); add(f'{name}: below it', tip[2] - z.min(), *down, 'retinaculum2022'); add(f'{name}: height', np.ptp(z), *total, 'retinaculum2022')
            if tip is x: add('thumb side: height, beside a second study', np.ptp(z), 20.1, 33.5, 'retinaculum2024')
        c = A(256, -99, 810); s, w, _ = section(v, f, v[cKDTree(v).query(c)[1]], A(1, 0, .22)); add('height at the middle', w, 26.6, 34.6, 'retinaculum2026'); add('mean thickness', s / w, 1., 2.3, 'retinaculum2013')
        e, g = S['ulnar groove']; add('extensor carpi ulnaris: how far up the ulna the band covers it', q[(abs(b - turn(e)) < .07)][:, 2].max() - e[2])
    if kind == 'hand-sesamoids':
        for n, (a, sa, b, sb) in dict(inner=(4.9, .7, 4., .7), outer=(5.2, 1., 3.7, .8)).items():
            v, f = S[n]; w = np.ptp((v - v.mean(0)) @ np.linalg.svd(v - v.mean(0), full_matrices=False)[2].T, axis=0); add(f'{n}: length', w[0], a - 2 * sa, a + 2 * sa, 'sesamoid2025'); add(f'{n}: width', w[1], b - 2 * sb, b + 2 * sb, 'sesamoid2025'); add(f'{n}: gap to the bone of the thumb', bone('first-metacarpal-bone')(np.vstack([v, v[f].mean(1)]), reach=9.)[0].min())
            p, _ = G.scatter(v, f, area(v, f), .3); out_ = p[bone('first-metacarpal-bone')(p, reach=12.)[0] > 1.2]; add(f'{n}: share of its face away from that bone that lies in the tendon', np.mean(np.min([T(out_, reach=6.)[0] for T in S['tendon']], 0) < .05))
    if kind == 'adductor-pollicis': v, f = S['end']; add('length', np.linalg.norm(v[v[:, 2].argmax()] - v[v[:, 2].argmin()])); add('thickness, median', np.median(through(v, f, v)))
    if kind == 'jaw-disc':
        v, f = S['disc']; add('front to back', np.ptp(v[:, 1]), 7.8, 13.8, 'jaw2022'); add('inner to outer side', np.ptp(v[:, 0]), 5.1, 15.1, 'jaw2022'); c = v.mean(0); s, w, _ = section(v, f, A(46, c[1], c[2]), A(1, 0, 0)); add('cut from front to back, square mm', s, 5.3, 37.7, 'jaw2022'); order = np.argsort(v[:, 1] * -1 + 0)
        for place, p in (('front', v[np.argsort(v[:, 1])[:40]].mean(0) + A(0, 1.2, 1)), ('middle', A(46, c[1], v[:, 2].max())), ('back', v[np.argsort(-v[:, 1])[:40]].mean(0) + A(0, -.6, 1.2))): add(f'thickness, {place}', np.median(through(v, f, p + np.random.default_rng(0).normal(0, .8, (15, 3)))))
        p, _ = G.scatter(v, f, area(v, f), .5); add('gap to the head of the jaw', bone('mandible', side=False)(p, reach=9.)[0].min()); add('gap to the skull', bone('temporal-bone')(p, reach=9.)[0].min())
        for place, x in (('inner end', v[:, 0].min() + 2.2), ('outer end', v[:, 0].max() - 2.2)): add(f'thickness, {place}', np.median(through(v, f, np.c_[np.full(15, x), np.random.default_rng(0).normal(c[1], 1.5, 15), np.full(15, v[:, 2].max())])))
        h, g = S['head']; o = unit(np.cross(h[g[:, 1]] - h[g[:, 0]], h[g[:, 2]] - h[g[:, 0]])); q = h[g].mean(1); d = bone('temporal-bone')(q, reach=20.)[0]; k = (q[:, 2] > 1489) & (q[:, 0] > v[:, 0].min()) & (q[:, 0] < v[:, 0].max())
        for place, w, lo, hi in (('above', o[:, 2] > .8, 1.24, 3.56), ('in front', o[:, 1] < -.6, .76, 2.84), ('behind', o[:, 1] > .6, .8, 3.4)): add(f'room between the head of the jaw and the skull {place}, narrowest', d[k & w].min(), lo, hi, 'jawspace2015')
    if kind == 'spine-ligaments':
        v, f = S['anterior longitudinal']
        for name, z, lo, hi, src in (('second neck vertebra (published mean 3.8 between the first two, panjabi1991)', 1446, None, None, ''), ('fifth (published mean 7.5 from the third down, panjabi1991)', 1408, None, None, ''), ('seventh (published mean 7.5, panjabi1991)', 1379, None, None, ''), ('sixth chest vertebra', 1225, 7.6, 31.2, 'thoracic2025'), ('ninth', 1150, 7.6, 31.2, 'thoracic2025'), ('first loin vertebra', 1045, 14.7, 31.1, 'all1998'), ('fourth loin vertebra', 962, None, None, '')):
            q = v[abs(v[:, 2] - z) < 6]; d = np.linalg.svd(q[abs(q[:, 0] + .65) < 2.6] - q[abs(q[:, 0] + .65) < 2.6].mean(0), full_matrices=False)[2][0]; s, w, _ = section(v, f, A(-.65, q[:, 1].mean(), z), d); add(f'front band at the {name}: width', w, lo, hi, src); add(f'front band at the {name}: mean thickness', s / w, *((.29, 1.65, 'thoracic2025') if 'chest' in name or name == 'ninth' else ()))
        N = ' '.join(k for k in now.PARTS if k.endswith('-vertebra')) + ' spinal-discs sacrum'; o = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); p, _ = G.scatter(v, f[o[:, 1] < 0], area(v, f[o[:, 1] < 0]), 2.); p = p[(p[:, 2] > 900) & (p[:, 2] < 1100)]; k = (p[:, 2] // 3).astype(int); lo, hi = np.full(k.max() + 1, 99.), np.full(k.max() + 1, -99.); np.minimum.at(lo, k, p[:, 0]); np.maximum.at(hi, k, p[:, 0])
        d = field(*part_of_body(N), cKDTree(p), 6.)(p, reach=9.)[0]; e = np.minimum(p[:, 0] - lo[k], hi[k] - p[:, 0]); add('front band in the loins: its face over the bone, outer 2 mm', np.median(d[e < 2])); add('front band in the loins: its face over the bone, middle', np.median(d[e > 8]))
        q = v[v[:, 2] < v[:, 2].min() + 4]; add('front band: its last 4 mm over the sacrum, highest', bone('sacrum', side=False)(q, reach=9.)[0].max())
        add('front band at the upper edge of the sacrum: thickness', np.median(through(v, f, A(-.65, -90, 896) + np.random.default_rng(0).normal(0, 1.5, (15, 3)))), 1.2, 2.5, 'sacral2017, sacral2016')
        v, f = S['supraspinous']
        for name, z, lo, hi, tl, th, src in (('sixth chest vertebra', 1214, 5.2, 15.6, .6, 2.4, 'thoracic2025'), ('second loin vertebra', 1000, 7.7, 11.9, None, None, 'interspinous2021')): q = v[abs(v[:, 2] - z) < 8]; s, w, _ = section(v, f, A(-.65, q[:, 1].mean(), z), A(0, 0, 1)); add(f'rear band at the {name}: width', w, lo, hi, src); add(f'rear band at the {name}: mean thickness', s / w, *((tl, th, src) if tl else ()))
    if kind == 'posterior-longitudinal-ligament':
        v, f = S['posterior longitudinal']; cut = lambda z: (lambda s, w, _: (w, s / w))(*section(v, f, A(-.65, v[abs(v[:, 2] - z) < 4][:, 1].mean(), z), A(0, 0, 1)))
        for name, z, lo, hi, src in (('disc between the fifth and sixth neck vertebra (published about 10, pllneck1994)', 1398, None, None, ''), ('fifth neck vertebra (published about 5, pllneck1994)', 1406, None, None, ''), ('disc below the first loin vertebra', 1037, 22.6, 34.6, 'plllumbar2018'), ('disc below the third loin vertebra', 977, 22.9, 36.9, 'plllumbar2018'), ('disc above the sacrum', 917, 21.3, 43.7, 'plllumbar2018'), ('first loin vertebra (published mean 7.8, plllumbar2018b)', 1052, None, None, ''), ('fifth loin vertebra (published mean 1.9, plllumbar2018b)', 931, None, None, '')): add(f'width at the {name}', cut(z)[0], lo, hi, src)
        q = np.array([cut(z) for z in np.arange(1110, 1340, 4.)]); add('mean width in the chest', q[:, 0].mean(), 7.8, 16.2, 'thoracic2025'); add('mean thickness in the chest', q[:, 1].mean(), 1.19, 2.27, 'thoracic2025')
    if kind == 'ligamenta-flava':
        size = {k: (np.ptp(v[:, 2]), np.ptp(v[:, 0]), np.percentile(through(v, f, v[abs(v[:, 2] - np.median(v[:, 2])) < 3]), 80)) for k, (v, f) in S.items()}; k = list(size); loin, chest = k[18:23], k[6:17]
        for i, what, l, c in ((0, 'height', (14, 22), (None, None)), (1, 'width', (11, 23), (0, 27)), (2, 'thickness', (3.5, 6), (.2, 8.7))): add(f'loins: mean {what}', np.mean([size[x][i] for x in loin]), *l, 'flavalumbar2008'); add(f'chest: mean {what}', np.mean([size[x][i] for x in chest]), *c, 'thoracic2025' if c[0] is not None else '')
        add('chest: mean length between its two ends on the bone', np.mean([np.linalg.norm(ends(x, x.split(' to ')[0]) - ends(x, x.split(' to ')[1])) for x in chest]), 4.9, 15, 'thoracic2025'); add('neck: thickness between the sixth and seventh vertebra', size[k[4]][2], .93, 1.89, 'flavaneck2021'); add('neck: mean height', np.mean([size[x][0] for x in k[:5]]))
    if kind == 'transverse-ligament-of-atlas':
        v, f = S['transverse']; add('length', np.ptp(v[:, 0]), 13.8, 27, 'tla2013'); add('height in the middle', np.ptp(v[abs(v[:, 0] + .65) < 1.5][:, 2]), 6.1, 8.5, 'tla2013'); add('thickness in the middle', np.median(through(v, f, v[abs(v[:, 0] + .65) < 3])), 1.3, 4.3, 'tla2013, tla1998')
    if kind == 'alar-ligament':
        v, f = S['alar']; a, b = ends('alar', 'axis'), ends('alar', 'occipital-bone'); add('length between its ends', np.linalg.norm(a - b), 4, 13, 'alar2007, alar1987'); s, w, _ = section(v, f, v.mean(0), b - a); add('cut across: greatest width (published 6, alar1987)', w); add('cut across: mean thickness (published 3 at most, alar1987)', s / w)
    if kind == 'glenoid-labrum':
        v, f = S['labrum']; c, n = A(142.6, -66.9, 1308.7), A(.853, -.439, .281); n /= np.linalg.norm(n); h = (v - c) @ n; r = np.linalg.norm(v - c - h[:, None] * n, axis=1); up = v[:, 2]
        for name, k in (('top', up > up.max() - 4), ('bottom', up < up.min() + 4)): add(f'{name}: height of its section', np.ptp(h[k])); add(f'{name}: breadth of its section', np.ptp(r[k]))
        add('gap to the head of the humerus', bone('humerus')(np.vstack([v, v[f].mean(1)]), reach=9.)[0].min())
    if kind == 'subacromial-bursa':
        v, f = S['bursa']; q = bone.points('scapula'); q = q[(q[:, 2] > 1342) & (q[:, 0] > 150)]; corner = q[np.argmax(q[:, 0] - q[:, 1])]; add('from the front outer corner of the acromion to its farthest edge (published at least 20, bursa1998)', np.linalg.norm(v - corner, axis=1).max()); add('thickness, median', np.median(through(v, f, v))); n, g = S['axillary nerve']; p, _ = G.scatter(n, g, area(n, g), .5); add('gap to the axillary nerve', cKDTree(p).query(v)[0].min())
    if kind in ('temporomandibular-ligament', 'sphenomandibular-ligament', 'stylomandibular-ligament'):
        k = kind.rsplit('-', 1)[0]; v, f = S[k]; a, b = (ends(k, x) for x in HOLDS[k]); add('length between its ends', np.linalg.norm(a - b)); s, w, _ = section(v, f, v[cKDTree(v).query((a + b) / 2)[1]], b - a); add('width half way', w); add('mean thickness half way', s / w)
    if kind == 'nuchal-ligament':
        v, f = S['sheet']; add('height', np.ptp(v[:, 2])); add('thickness of the sheet', np.median(through(v, f, A(-.65, -40, 1452) + np.random.default_rng(0).normal(0, 2, (15, 3))))); q = v[abs(v[:, 2] - 1440) < 8]; add('thickness of the free edge', np.ptp(q[:, 0])); add('front to back at the second neck vertebra', np.ptp(q[:, 1]))
    return out


def measure(pid, v, f, kind):
    m = -1 if pid.startswith('right') else 1; base = pid.split('-', 1)[1] if pid.split('-')[0] in ('left', 'right') else pid; v, f = welded(v, f); e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    n, l = connected_components(coo_matrix((np.ones(len(f) * 3), (f.ravel(), f[:, [1, 2, 0]].ravel())), (len(v),) * 2), directed=False); want = SHAPES[base]; assert n == len(want), (pid, n)
    seeds = {k: int(l[np.linalg.norm(v * (m, 1, 1) - np.asarray(p), axis=1).argmin()]) for k, p in want.items()}; assert len(set(seeds.values())) == n, (pid, seeds); which = {i: k for k, i in seeds.items()}; names = np.array([which[i] for i in l[f[:, 0]]]); bad = crossings(v, f); own = [x for x in bad if l[x[0]] >= 0]; inner = {k: 0 for k in want}
    for k in want: g = f[names == k]; inner[k] = len(crossings(v, g))
    out = dict(kind=kind, triangles=len(f), closed=bool((np.unique(e, axis=0, return_counts=True)[1] == 2).all()), outward=all(G.volume(v, f[names == k]) > 0 for k in want), smallest_triangle_mm2=round(float(area(v, f).min()), 4), edges_crossing_own_skin=inner, volume_mm3={k: round(G.volume(v, f[names == k])) for k in want})
    S = {}; fields = {}; side = pid.split('-')[0]
    def bone(b, side=True):
        if b not in fields: q, g = part_of_body(f"{pid.split('-')[0]}-{b}" if side else b); fields[b] = field(q * (m, 1, 1), g[:, ::m])
        return fields[b]
    bone.points = lambda b: part_of_body(f'{side}-{b}')[0] * (m, 1, 1); mine = lambda pid: (lambda q, g: (q * (m, 1, 1), g[:, ::m]))(*part_of_body(pid))
    for k in want: g = f[names == k]; used, i = np.unique(g, return_inverse=True); S[k] = v[used] * (m, 1, 1), i.reshape(-1, 3)[:, ::m]
    holds = {k: {b: grip(*S[k], bone(b, side=b not in ONE)) for b in HOLDS.get(k, ())} for k in want}
    if base == 'spine-ligaments':
        N = ['atlas', 'axis'] + [f'{x}-{y}-vertebra' for y, xs in (('cervical', 'third fourth fifth sixth seventh'), ('thoracic', 'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'), ('lumbar', 'first second third fourth fifth')) for x in xs.split()]
        for k, B in (('anterior longitudinal', ['occipital-bone'] + N + ['sacrum']), ('supraspinous', N[6:23])): holds[k] = {b: dict(deep=round(float(-d.min()), 2), gap=round(float(max(d.min(), 0)), 2)) for b in B for d in [bone(b, side=False)(np.vstack([S[k][0], G.scatter(*S[k], area(*S[k]), .5)[0]]), reach=9.)[0]]}
    if base == 'nuchal-ligament': holds['sheet'] = {b: dict(deep=round(float(-d.min()), 2), gap=round(float(max(d.min(), 0)), 2)) for b in ['occipital-bone', 'atlas', 'axis'] + [f'{x}-cervical-vertebra' for x in ('third', 'fourth', 'fifth', 'sixth', 'seventh')] for d in [bone(b, side=False)(np.vstack([S['sheet'][0], G.scatter(*S['sheet'], area(*S['sheet']), .5)[0]]), reach=9.)[0]]}
    if base == 'extensor-retinaculum': r, u = (part_of_body(f'{side}-{b}')[0] * (m, 1, 1) for b in ('radius', 'ulna')); r = r[r[:, 0] > 272]; S['tips'] = r[r[:, 2].argmin()], u[u[:, 2].argmin()]; q = bone.points('radius'); q = q[(q[:, 2] > 812) & (q[:, 2] < 820) & (q[:, 0] > 255) & (q[:, 0] < 270)]; S['ridge'] = q[q[:, 1].argmax()]; e = bone.points('extensor-carpi-ulnaris'); e = e[abs(e[:, 2] - S['tips'][1][2]) < 2].mean(0); S['ulnar groove'] = A(e[0], e[1], S['tips'][1][2]), None
    if base == 'adductor-pollicis': holds['end'] = {'first bone of the thumb': grip(*S['end'], bone(f'proximal-phalanx-of-{side}-thumb', side=False))}
    if base == 'hand-sesamoids': S['tendon'] = [field(*mine(f'{side}-{x}')) for x in ('adductor-pollicis', 'flexor-pollicis-brevis')] + [field(q * (m, 1, 1), g[:, ::m]) for x, q, g in glb(f'{HERE}/joints-upper.glb') for q, g in [welded(q, g)] if x['part'] == f'{side}-adductor-pollicis']
    if base == 'jaw-disc': q, g = mine('mandible'); S['head'] = q, g[(q[g][:, :, 0].min(1) > 30) & (q[g][:, :, 2].min(1) > 1485) & (q[g][:, :, 1].min(1) > -112)]
    if base == 'subacromial-bursa': S['axillary nerve'] = mine(f'{side}-axillary-nerve')
    if base == 'shoulder-ligaments': q = part_of_body(f'{side}-clavicle')[0] * (m, 1, 1); S['clavicle'] = q[q[:, 0] > 100]; S['axillary nerve'] = mine(f'{side}-axillary-nerve')
    out['ends in their bones'] = {k: x for k, x in holds.items() if x}; out['sizes'] = sizes(base, S, bone, holds); out['nearest to the skin'], out['inside the skin'] = skin(v, f); out['overlaps over 0.5 mm (depth, place, which of its shapes, room between that neighbor and the bone there)'] = overlaps(v, f, names, parts_of(pid)); return out


def parts_of(pid):
    """the names a shape goes by: its own and, for a lump, those of the parts that are now cut from it"""
    s, b = pid.split('-', 1) if pid.split('-')[0] in ('left', 'right') else ('', pid); return [pid] + [s + '-' * bool(s) + n for n, (lump, _) in CUT.items() if lump == b]


def joined():
    """the parts of the file, those that were cut from one lump put together again: (what it carries, points, triangles), under the old name of the lump"""
    out = {}
    for x, v, f in glb(f'{HERE}/joints-upper.glb'):
        s, b = x['part'].split('-', 1) if x['part'].split('-')[0] in ('left', 'right') else ('', x['part']); k = s + '-' * bool(s) + CUT[b][0] if b in CUT else x['part']; v0, f0 = out[k][1:] if k in out else (np.zeros((0, 3)), np.zeros((0, 3), int)); out[k] = {**x, 'part': k}, np.vstack([v0, v]), np.vstack([f0, f + len(v0)])
    return list(out.values())


def made_room():
    """the shapes of the body that this piece moved: how far at most (points against the shape as it was), triangles before and after, and edges that do not join two triangles, before and after"""
    d = np.load(f'{HERE}/reshaped.npz'); out = {}; loose = lambda v, f: int((np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)[1] != 2).sum())
    for k in sorted({q[:-2] for q in d.files}):
        sid = next(s for s in now.SHAPES if key(s) == k) if ':' in k else k; v0, f0 = now.shape(sid) if ':' in k else bp3d.arrays(k); a, b = welded(v0 * 1000, f0, 4), welded(d[k + '|v'] * 1000, d[k + '|f'], 4); far = np.linalg.norm(d[k + '|v'] - v0, axis=1).max() * 1000 if len(v0) == len(d[k + '|v']) else abs(field(*a)(b[0], reach=15.)[0]).max()
        out[k] = dict(part=now.SHAPES.get(sid, {'part': 'joined into a trunk'})['part'], moved_by_at_most=round(float(far), 1), triangles=[len(f0), len(d[k + '|f'])], loose_edges=[loose(*a), loose(*b)])
    return out


if __name__ == '__main__':
    os.makedirs(KEPT, exist_ok=True); want = sys.argv[1:]; order = []; PATH = f'{HERE}/joints-upper.glb'; O = 'overlaps over 0.5 mm (depth, place, which of its shapes, room between that neighbor and the bone there)'
    for x, v, f in joined():
        order.append((x['part'], len(f)))
        if want and x['part'] not in want: continue
        r = measure(x['part'], v, f, x['kind']); json.dump(r, open(f"{KEPT}/{x['part']}.json", 'w')); print(x['part'], r['triangles'], 'triangles, closed', r['closed'], 'outward', r['outward'], 'crossing itself', r['edges_crossing_own_skin'], '| skin', r['nearest to the skin'], r['inside the skin'], flush=True)
        for s in r['sizes']: print('    ', s['what'], s['mm'], '' if 'published' not in s else f"published {s['published']} {'ok' if s['within'] else 'OUTSIDE'}")
        for k, b in r['ends in their bones'].items(): print('    ', k, json.dumps(b)[:420])
        for k, o in r[O].items(): print('      ', o[0], k, o[1], o[2], '' if o[3] is None else f'| room {o[3]}')
    if all(os.path.exists(q := f'{KEPT}/{p}.json') and os.path.getmtime(q) > os.path.getmtime(PATH) for p, _ in order):     # nothing measured on an older file
        P = {p: json.load(open(f'{KEPT}/{p}.json')) for p, _ in order}; sizes = [(p, s) for p, x in P.items() for s in x['sizes'] if 'published' in s]; worst = sorted(((o[0], p, k) for p, x in P.items() for k, o in x[O].items()), reverse=True); room = made_room()
        json.dump(dict(parts=sum(1 for _ in glb(PATH)), measured_together={p: parts_of(p)[1:] for p in P if len(parts_of(p)) > 1}, triangles=sum(n for _, n in order), all_closed=all(x['closed'] for x in P.values()), all_outward=all(x['outward'] for x in P.values()), edges_crossing_own_skin=sum(sum(x['edges_crossing_own_skin'].values()) for x in P.values()), all_inside_the_skin=all(x['inside the skin'] for x in P.values()),
                       sizes_with_a_published_range=len(sizes), inside_it=sum(s['within'] for _, s in sizes), outside_it=[f"{p}: {s['what']} {s['mm']}, published {s['published']} ({s['source']})" for p, s in sizes if not s['within']], deepest_overlaps=worst[:40], shapes_moved_to_make_room=room, measured=P), open(f'{HERE}/measure.json', 'w'), indent=1)
        print(len(P), 'parts,', sum(n for _, n in order), 'triangles;', sum(s['within'] for _, s in sizes), 'of', len(sizes), 'sizes inside their published range; measure.json written'); [print('  ', k, x) for k, x in room.items()]
