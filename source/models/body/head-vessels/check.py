"""Measures head-vessels.glb, as written to disk, against the body it was made for, and writes measure.json. All lengths in mm.

    python3 models/body/head-vessels/check.py        (after build.py; about a minute)

Every number about shape, width and place comes from the meshes in the file. The centre lines that build.py stored in tmp/lines.pkl in the same run only say which vessel a point
of a mesh belongs to and where to cut across it; how well they agree with the meshes is measured too ("lines").
"""
import json, pickle, struct
from routes import *
from tubes import unit

r1 = lambda x, k=1: round(float(x), k) + 0.
xyz = lambda p: [r1(x) for x in np.asarray(p)]
LINES = {n: q for t in pickle.load(open(f'{HERE}/tmp/lines.pkl', 'rb')).values() for n, q in t.items()}; S = Scene(True); out = {}; BY = {str(k.src): k for k in S.shapes}
SOURCE = lambda i: BY[i] if i in BY else Shape(i, np.array([[0] * 3] * 2), lambda: mesh(i), i)
for n, q in LINES.items():
    if q['end'][0] == 'face': q['end'] = 'face', n.replace(*(('left', 'right') if n[0] == 'l' else ('right', 'left')))      # ends on the flat face that it shares with the same vessel of the other side


def half(q, i, u):
    """half-width of a vessel at the places i of its line toward u: as far as it reaches that way (a vessel pressed flat reaches less far one way and farther the other)"""
    if q['flat'] is None: return q['r'][i]
    e, c = q['flat'][0][i], ((u * q['flat'][1][i]).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1), 1e-9)) ** 2; return q['r'][i] * np.sqrt(c / e + (1 - c) * e)


def read_glb(path):
    raw = open(path, 'rb').read(); n = struct.unpack('<I', raw[12:16])[0]; j, data = json.loads(raw[20:20 + n]), raw[28 + n:]
    def array(i):
        a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; kind = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a['componentType']]; k = {'SCALAR': 1, 'VEC3': 3}[a['type']]
        return np.frombuffer(data, kind, a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    up = lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1).astype(float)      # glTF has Y up
    return j, len(raw), {q['name']: dict(v=up(array(m['attributes']['POSITION'])) * 1000, n=up(array(m['attributes']['NORMAL'])), f=array(m['indices']).reshape(-1, 3).astype(int), has=sorted(m['attributes']), extras=q.get('extras', {}))
                         for q in j['nodes'] for m in [j['meshes'][q['mesh']]['primitives'][0]]}


# ---------------------------------------------------------------- the file and its meshes
doc, size, PART = read_glb(f'{HERE}/head-vessels.glb'); faults = []; least, thin, away = 1e9, 1e9, []; pieces = {}; twice = {}
for pid, m in PART.items():
    c = np.cross(m['v'][m['f'][:, 1]] - m['v'][m['f'][:, 0]], m['v'][m['f'][:, 2]] - m['v'][m['f'][:, 0]]); c /= np.linalg.norm(c, axis=1)[:, None]; g = (m['n'][m['f']] * c[:, None]).sum(2).min(1); away += [[r1(np.degrees(np.arccos(g[i])), 0), pid, xyz(m['v'][m['f'][i]].mean(0))] for i in np.nonzero(g < 0)[0]]
    raw = len(m['v']); v, i = np.unique(np.round(m['v'], 4), axis=0, return_inverse=True); f = i.ravel()[m['f']]; num = np.bincount(i.ravel()); twice[pid] = raw - len(v); m['v'], m['f'] = v, f      # end faces have their own copies of the points along their rim
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); key = e[:, 0] * len(v) + e[:, 1]; back = e[:, 1] * len(v) + e[:, 0]
    if len(np.unique(key)) != len(key) or not np.isin(back, key).all(): faults.append(f'{pid}: not closed')
    if num.max() > 2 or len(np.unique(f)) != len(v): faults.append(f'{pid}: loose points, or places with more than two points')
    n, l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v),) * 2), directed=False); pieces[pid] = n
    if min(volume(v, f[l[f[:, 0]] == k]) for k in range(n)) <= 0: faults.append(f'{pid}: turned inside out')
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); ar = np.linalg.norm(c, axis=1) / 2; long = np.max([np.linalg.norm(v[f[:, a]] - v[f[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 0); least, thin = min(least, ar.min()), min(thin, (2 * ar / long).min())
    if m['extras'].get('part') != pid or m['extras'].get('kind') != ('artery' if 'arter' in pid else 'vein'): faults.append(f'{pid}: properties')
total = sum(len(m['f']) for m in PART.values()); parts = json.load(open(f'{HERE}/parts.json')); ids = {p['id'] for p in parts}
out['file'] = {'parts': len(PART), 'same parts in parts.json': ids == set(PART), 'triangles': total, 'triangles allowed': 60000, 'megabytes': r1(size / 1e6, 2), 'extensions': doc.get('extensionsUsed', []), 'textures': len(doc.get('textures', [])), 'nodes with a transform': sum(bool({'matrix', 'translation', 'rotation', 'scale'} & set(q)) for q in doc['nodes']),
               'attributes': sorted({a for m in PART.values() for a in m['has']}), 'faults (not closed, loose points, inside out, wrong properties)': faults, 'points doubled along the edges of the end faces, which have their own shading': twice, 'faces shaded from behind (a stored normal more than 90 degrees away from the face): angle, part, place': sorted(away, reverse=True), 'smallest face, mm2': r1(least, 4), 'least height of a face': r1(thin, 3), 'closed pieces per part': pieces, 'triangles per part': {k: len(m['f']) for k, m in PART.items()}}
PT = {k: np.vstack([m['v'], m['v'][m['f']].mean(1)]) for k, m in PART.items()}                          # corners and middles of all faces

# ---------------------------------------------------------------- which vessel every point belongs to
OWN = {}; AT = {}
for pid, x in PT.items():
    names = [n for n, q in LINES.items() if q['part'] == pid]; D, I = [], []
    for n in names: d, i = cKDTree(LINES[n]['p']).query(x); D.append(d - LINES[n]['r'][i]); I.append(i)
    k = np.argmin(D, 0); OWN[pid] = np.array(names)[k]; AT[pid] = np.array(I)[k, np.arange(len(x))]
S_ = {n: arc(q['p']) for n, q in LINES.items()}; KID = {n: [] for n in LINES}                              # KID: (place along the vessel, half-width of the opening) of everything that springs from it
for n, q in LINES.items():
    for e, end in (('start', 0), ('end', -1)):
        if isinstance(q[e], tuple) and q[e][0] == 'hole': o = q[e][1]; i = nearest(LINES[o]['p'], q['p'][end])[0]; KID[o].append((S_[o][i], q['r'][end]))


def across(pid, p, t, wide=1.):
    """the cross-section of a part's mesh nearest to p: its middle and mean half-width"""
    L = cuts(PART[pid]['v'], PART[pid]['f'], p, t); return min(L, key=lambda c: np.linalg.norm(c[0] - p)) if L else None


def width(n, where):
    """mean diameter of a vessel's mesh round a place: a fraction of its length, or a test of the points of its line"""
    q = LINES[n]; s = S_[n] / S_[n][-1]; i = int(np.abs(s - where).argmin()) if np.ndim(where) == 0 and not callable(where) else int(where(q['p'])); t = tangent(q['p']); c = [across(q['part'], q['p'][j], t[j]) for j in range(max(i - 4, 1), min(i + 5, len(s) - 1), 2)]; return 2 * float(np.median([x[1] for x in c if x])), q['p'][i]


# ---------------------------------------------------------------- the stored lines against the meshes; bends and pinches
rows = []; bends = []; necks = []
for n, q in LINES.items():
    p, r, s = q['p'], q['r'], S_[n]; t = tangent(p); i = np.arange(0, len(p), 2); m = (s[i] > 1.2 * r[0]) & (s[-1] - s[i] > 1.2 * r[-1])      # from the wall of its parent on, forks included: middle distance from the line to the mesh in 16 directions
    for e in ('start', 'end'):
        if isinstance(q[e], tuple) and q[e][0] == 'hole': o = LINES[q[e][1]]; d, j = cKDTree(o['p']).query(p[i]); m &= d > o['r'][j] + .3
        if isinstance(q[e], tuple) and q[e][0] == 'sunk': m &= SOURCE(q[e][1])(p[i])[0] > .3
    i = i[m]; N = np.cross(t[i], np.eye(3)[np.abs(t[i]).argmin(1)]); N /= np.linalg.norm(N, axis=1)[:, None]; a = np.arange(16) * np.pi / 8; d = np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * np.cross(t[i], N)[:, None]; x = np.zeros(16 * len(i)); o, d = np.repeat(p[i], 16, 0), d.reshape(-1, 3)
    for pid in [q['part'], *[LINES[q[e][1]]['part'] for e in ('start', 'end') if isinstance(q[e], tuple) and q[e][1] in LINES]] * 2:                                     # out through the vessel's own mesh, and through that of its parent where the two meet
        v, f = PART[pid]['v'], PART[pid]['f']; f = f[((v[f] > p.min(0) - 6) & (v[f] < p.max(0) + 6)).all((1, 2))]; c, t_ = rays(v, f, o + d * (x + 1e-4)[:, None], d); x = np.where(c % 2 == 1, x + 1e-4 + t_, x)
    if q['flat'] is not None: e, c = q['flat'][0][i][:, None], (d.reshape(-1, 16, 3) * q['flat'][1][i][:, None]).sum(2) ** 2; x = (x.reshape(-1, 16) * np.sqrt(e * c + (1 - c) / e)).ravel()
    w = np.median(x.reshape(-1, 16), 1) / r[i]; k = int(w.argmin()); necks.append([r1(w[k], 2), n, xyz(p[i[k]])])
    root = lambda e, x: LINES[q[e][1]]['r'][nearest(LINES[q[e][1]]['p'], x)[0]] if isinstance(q[e], tuple) and q[e][1] in LINES else 0.
    a0, a1 = 3 * root('start', p[0]) + 4 * r[0], 3 * root('end', p[-1]) + 4 * r[-1]; j = [i for i in range(len(p)) if s[i] > a0 and s[-1] - s[i] > a1 and all(abs(s[i] - a) > 3 * r[i] + 2.5 * b for a, b in KID[n])][::3]; W = []
    for i in j:
        c = across(q['part'], p[i], t[i])
        if c: W.append((i, np.linalg.norm(c[0] - p[i]), c[1] - r[i], c[1]))
    w = np.array(W).reshape(-1, 4); rows.append([n, w[:, 1].max(initial=0), np.abs(w[:, 2]).max(initial=0)] + [min([w[k, 3] / np.median(w[np.abs(s[w[:, 0].astype(int)] - s[int(w[k, 0])]) < 6, 3]) for k in range(len(w))], default=1)])
    u = resample(p, .8); g = np.linalg.norm(np.gradient(tangent(u), arc(u), axis=0), axis=1) * np.interp(arc(u) / arc(u)[-1], s / s[-1], r); k = 3 + int(g[3:-3].argmax()); bends.append((r1(1 / max(g[k], 1e-3)), n, xyz(u[k])))
FOLD = [('foot of the external jugular vein, the last 10 mm above the subclavian vein', 'external-jugular-vein', 'external jugular', 10.), ('fork of facial vein, common facial vein and front division', 'face-veins', 'front division', 6.)]; folds = {}
crease = []                                                                                             # edges folded by more than a right angle, away from openings between parts and from ends that are hidden in another vessel
for pid, m in PART.items():
    v, f = m['v'], m['f']; hide = cKDTree(np.vstack([x['v'] for k, x in PART.items() if k != pid])).query(v)[0] < 2e-3; ends = np.zeros(len(v), bool)
    for n, q in LINES.items():
        if q['part'] != pid: continue
        for e, end in (('start', 0), ('end', -1)):
            if q[e] in ('cap', 'cap2') or q[e][0] in ('butt', 'face'): hide |= np.linalg.norm(v - q['p'][end], axis=1) < 1.5 * q['r'][end]
            if q[e][0] == 'sunk': ends |= SOURCE(q[e][1])(v)[0] < .1
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); c /= np.linalg.norm(c, axis=1)[:, None]; e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); o = np.lexsort(e.T); t = np.tile(np.arange(len(f)), 3)[o].reshape(-1, 2); g = (c[t[:, 0]] * c[t[:, 1]]).sum(1); k = np.nonzero((g < 0) & ~(hide | ends)[f[t]].any((1, 2)))[0]
    for what, part, n, reach in FOLD:
        sd, _, rest = pid.partition('-')
        if rest == part: x = v[e[o][::2]].mean(1); j = (np.linalg.norm(x - LINES[f'{sd} {n}']['p'][-1], axis=1) < reach) & ~(hide | ends)[f[t]].any((1, 2)); a = np.degrees(np.arccos(np.clip(g[j], -1, 1))); folds[f'{sd}, {what}'] = [r1(x, 0) for x in np.sort(a)[::-1][:3]]
    crease += [[r1(np.degrees(np.arccos(g[i]))), pid, xyz(v[e[o][2 * i]].mean(0)), r1(np.linalg.norm(np.diff(v[e[o][2 * i]], axis=0)), 2)] for i in k]
out['lines'] = {'middle of the mesh away from the stored line, most': [r1(max(rows, key=lambda x: x[1])[1], 2), max(rows, key=lambda x: x[1])[0]], 'half-width of the mesh other than stored, most': [r1(max(rows, key=lambda x: x[2])[2], 2), max(rows, key=lambda x: x[2])[0]]}
out['shape'] = {'tightest bends of a centre line, as multiples of the half-width there (under 1 it would fold)': sorted(bends)[:8], 'narrowest places: width against the usual width within 6 mm (forks left out)': [[r1(x[3], 2), x[0]] for x in sorted(rows, key=lambda x: x[3])[:5]],
                'narrowest places, forks included: distance from the line to the mesh as a share of the half-width meant': sorted(necks)[:6], 'edges folded by more than 90 degrees, away from openings and hidden ends: angle, part, place, length': sorted(crease, reverse=True), 'sharpest folds between neighboring faces, degrees': folds, 'length of all vessels together, m': r1(sum(s[-1] for s in S_.values()) / 1000, 2)}


# ---------------------------------------------------------------- joins with the source
def beside(pid, name, i, lo, hi):
    """the old stretch of a vessel in the source and the same stretch in the file, cut across at the same places: greatest step in the middle and in the half-width"""
    p, r = profile(i); v, f = mesh(i); t = tangent(soften(p, 2)); R = []
    for k in range(len(p)):
        if not lo < p[k, 2] < hi: continue
        a, b = ([c for c in cuts(*x, p[k], t[k]) if c[1] < 2 * r[k]] for x in ((v, f), (PART[pid]['v'], PART[pid]['f'])))   # (where a bend is so tight that the plane cuts it twice, the double loop is passed over)
        if a and b: a, b = (min(L, key=lambda c: np.linalg.norm(c[0] - p[k])) for L in (a, b)); R.append((np.linalg.norm(a[0] - b[0]), b[1] - a[1], p[k, 2]))
    R = np.array(R); w = v[(v[:, 2] > lo) & (v[:, 2] < hi)]; d = np.abs(Shape(pid, np.array([[0] * 3] * 2), lambda: (PART[pid]['v'], PART[pid]['f']), pid)(w)[0])
    return {'part': pid, 'source': i, 'heights compared': [r1(R[:, 2].min()), r1(R[:, 2].max())], 'cuts': len(R), 'step in the centre line, most': r1(R[:, 0].max(), 2), 'step in the half-width, most': r1(R[np.abs(R[:, 1]).argmax(), 1], 2), 'points of the source\'s surface to the new surface: middle, 95 of 100, most': [r1(x, 2) for x in np.percentile(d, [50, 95, 100])], 'in the 6 mm next to the join: centre line, half-width': None}, R


def seam(pid, name, i, lo, hi, cut):
    """the same, with the 6 mm next to the place where the new vessel leaves the line of the source's shape, and the bend and the change of width there"""
    row, R = beside(pid, name, i, lo, hi); m = np.abs(R[:, 2] - cut) < 7; row['in the 6 mm next to the join: centre line, half-width'] = [r1(R[m, 0].max(), 2), r1(np.abs(R[m, 1]).max(), 2)] if m.any() else None
    q = LINES[name]; p, r, s = q['p'], q['r'], S_[name]; k = int(np.abs(p[:, 2] - cut).argmin()); at_s = lambda x: int(np.abs(s - s[k] - x).argmin()); u = lambda a, b: (p[at_s(b)] - p[at_s(a)]) / np.linalg.norm(p[at_s(b)] - p[at_s(a)])
    row |= {'place of the join': xyz(p[k]), 'bend there, degrees between the 5 mm before and the 5 mm after': r1(np.degrees(np.arccos(np.clip(u(-5, 0) @ u(0, 5), -1, 1)))), 'half-width 5 mm before, there, 5 mm after': [r1(r[at_s(x)], 2) for x in (-5, 0, 5)]}; return row


J = []
for sd, a, b, c, d, z in (('right', 'FJ3564', 'FJ1682', 'FJ1725', 'FJ3585', (1333, 1340.5)), ('left', 'FJ3483', 'FJ1682M', 'FJ1725M', 'FJ3485', (1318, 1347))):
    J += [seam(f'{sd}-carotid-artery', f'{sd} carotid', a, *z, z[1]), seam(f'{sd}-carotid-artery', f'{sd} carotid', b, 1512, 1533, 1511.6), seam('vertebral-arteries', 'left vertebral, basilar' if sd == 'left' else 'right vertebral', c, 1401, 1502, 1400), seam(f'{sd}-jugular-vein', f'{sd} jugular', d, 1345, 1351, 1351)]
p, r = profile('FJ1672'); b, w = profile('FJ1844'); mid = resample(p, n=40), resample(b, n=40); m = (mid[0] + mid[1]) / 2; t = tangent(m); R = []
for k in range(6, 36):
    c = across('vertebral-arteries', m[k], t[k]); R.append((np.linalg.norm(c[0] - m[k]), 2 * c[1], 2 * np.interp(k / 39, arc(p) / arc(p)[-1], r), 2 * np.interp(k / 39, arc(b) / arc(b)[-1], w), np.linalg.norm(mid[0][k] - mid[1][k])))
R = np.array(R); out['joins with the source'] = {'old stretches drawn again': J, 'basilar artery (the source has it twice, one tube beside the other; drawn once, on the middle line of the two)': {'step from the middle line, most': r1(R[:, 0].max(), 2), 'the two tubes of the source are this far apart': [r1(R[:, 4].min(), 2), r1(R[:, 4].max(), 2)], 'diameter here': [r1(R[:, 1].min(), 2), r1(R[:, 1].max(), 2)], 'diameters in the source': [[r1(R[:, k].min(), 2), r1(R[:, k].max(), 2)] for k in (2, 3)]}}


def hidden(pid, near, reach, stay, src=()):
    """an end that must be hidden in the vessels which stay: how far its outermost point stands out of them (0: none), beside the same for the end of the source's own shape"""
    g = lambda x: float(np.min([SOURCE(i)(x)[0] for i in stay], 0).max()); a = PART[pid]['v']; a = a[np.linalg.norm(a - near, axis=1) < reach]; o = [mesh(i)[0] for i in src]; o = [x[np.linalg.norm(x - near, axis=1) < reach] for x in o]
    return r1(max(g(a), 0), 2), [r1(max(g(x), 0), 2) for x in o if len(x)]


def foot(pid, line, i):
    """a vessel that stands on the wall of one that stays: how deep its closed end lies beneath that wall, all round (all numbers must be over 0)"""
    v, f = PART[pid]['v'], PART[pid]['f']; d = SOURCE(i)(v)[0]; m = (np.linalg.norm(v - line, axis=1) < 9) & (d < 0); return {'points of its end beneath the wall': int(m.sum()), 'beneath the wall by, least and most': [r1(-d[m].max(), 2), r1(-d[m].min(), 2)]}


E = {}; feet = {}
for sd, c, j, ic, sub, ex, m in (('right', ('FJ3564', ['FJ3417', 'FJ3579', 'FJ3411'], 5.), ('FJ3585', ['FJ3583', 'FJ3587']), 'FJ1682', 'FJ3579', 'FJ3587', ''), ('left', ('FJ3483', ['FJ3411', 'FJ3417'], 5.), ('FJ3485', ['FJ3482', 'FJ3486']), 'FJ1682M', 'FJ3479', 'FJ3486', 'M')):
    q = LINES[f'{sd} carotid']['p']; E[f'{sd} common carotid, low end'] = hidden(f'{sd}-carotid-artery', q[0], c[2], c[1], [c[0]]); E[f'{sd} internal carotid, top'] = hidden(f'{sd}-carotid-artery', q[-1], 2.2, [f'FJ1654{m}', f'FJ1692{m}'], [ic]); q = LINES[f'{sd} jugular']['p']; E[f'{sd} jugular, low end'] = hidden(f'{sd}-jugular-vein', q[-1], 4.6, j[1], [j[0]])
    q = LINES['left vertebral, basilar' if sd == 'left' else 'right vertebral']['p']; feet[f'{sd} vertebral on the subclavian artery'] = foot('vertebral-arteries', q[0], sub); q = LINES[f'{sd} external jugular']['p']; feet[f'{sd} external jugular on the subclavian vein'] = foot(f'{sd}-external-jugular-vein', q[-1], ex)
q = LINES['left vertebral, basilar']['p']; E['basilar, right fork'] = hidden('vertebral-arteries', q[-1], 1.3, ['FJ1723']); E['basilar, left fork'] = hidden('vertebral-arteries', LINES['basilar, left fork']['p'][-1], 1.3, ['FJ1723M'])
top = Shape('', np.array([[0] * 3] * 2), lambda: (PART['vertebral-arteries']['v'], PART['vertebral-arteries']['f']), ''); E['free ends of the posterior cerebral arteries of the source out of the fork of the basilar artery that covers them'] = [r1(max(top(v[v[:, 2] < 1530.2])[0].max(), 0), 2) for v in (mesh('FJ1723M')[0], mesh('FJ1723')[0])]
out['joins with the source']['ends hidden in vessels that stay: how far they stand out of them (the same for the source\'s own shape)'] = E; out['joins with the source']['vessels that spring from, or open into, a vessel that stays'] = feet
rim = {}
for n, q in LINES.items():                                                                              # openings between two of my parts: the same points on both sides
    for e, end in (('start', 0), ('end', -1)):
        if isinstance(q[e], tuple) and q[e][1] in LINES and LINES[q[e][1]]['part'] != q['part']:
            a, b = PART[q['part']]['v'], PART[LINES[q[e][1]]['part']]['v']; a = a[np.linalg.norm(a - q['p'][end], axis=1) < 5 * LINES[q[e][1]]['r'].max()]; d = cKDTree(b).query(a)[0]; rim[f'{n}, {e}'] = int((d < 2e-3).sum())
out['joins between the new parts'] = {'openings': len(rim), 'points that both parts share along the edge, fewest': min(rim.items(), key=lambda x: x[1]), 'without a shared edge': [k for k, x in rim.items() if x < 5]}

# ---------------------------------------------------------------- level of the fork
zz = lambda z: lambda p: np.abs(p[:, 2] - z).argmin()
thy = BY[next(k.src for k in S.shapes if k.name == 'Thyroid cartilage')]; tv = thy.vf[0]; y0, y1 = tv[:, 1].min(), tv[:, 1].max(); C4 = next(k for k in S.shapes if k.name == 'Fourth cervical vertebra').box[:, 2]; HY = next(k for k in S.shapes if k.name == 'Hyoid bone').box[:, 2]; fork = {}
for sd, s in SIDE.items():
    m = (np.sign(tv[:, 0] + .65) == s) & (tv[:, 1] > y0 + .3 * (y1 - y0)) & (tv[:, 1] < y0 + .62 * (y1 - y0)); lam = tv[m, 2].max(); A, B = (PART[f'{sd}-{n}'] for n in ('carotid-artery', 'external-carotid-artery')); a, b = LINES[f'{sd} carotid']['p'], LINES[f'{sd} external carotid']['p']
    for z in np.arange(1416, 1436, .1):
        q = np.linspace(a[np.abs(a[:, 2] - z).argmin()], b[np.abs(b[:, 2] - z).argmin()], 25); q[:, 2] = z
        if not (inside(A['v'], A['f'], q) | inside(B['v'], B['f'], q)).all(): break
    way = lambda p: (lambda k, a: p[np.abs(a - a[k] - 10).argmin()] - p[k])(int(np.abs(p[:, 2] - z).argmin()), arc(p)); u, v = way(a), way(b); W = [width(f'{sd} {n}', zz(h))[0] for n, h in (('carotid', 1404), ('carotid', 1446), ('external carotid', 1431))]
    fork[sd] = {'the wall between the two arteries starts at height': r1(z), 'upper border of the plate of the thyroid cartilage': r1(lam), 'fourth neck vertebra, from and to': [r1(x) for x in C4], 'hyoid bone, from and to': [r1(x) for x in HY], 'above the thyroid cartilage by': r1(z - lam), 'the external carotid leaves at height': r1(b[0, 2]), 'angle between the first 10 mm of the two, degrees': r1(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))), 0), 'width of the internal carotid (height 1446) and of the external (1431) as a share of the common (1404)': [r1(W[1] / W[0], 2), r1(W[2] / W[0], 2)]}
out['fork of the common carotid'] = {**fork, 'published': 'upper border of the thyroid cartilage, level with the fourth neck vertebra (gray-1918, pp. 549 to 551); in 147 people (294 forks) about equally often at C3, between C3 and C4, and at C4 (27, 26 and 26 %), 39 % level with the hyoid, 24.5 % between hyoid and thyroid cartilage, 14 % at its upper border (manta-2024); angle 48.5 +- 6.3 degrees in young, 63.6 +- 15.4 in older adults (the fork here is narrower, because the jaw muscles and the throat leave the external carotid no room further forward), internal to common .81 +- .06 and .77 +- .12, external to common .81 and .75 (thomas-2005)'}

# ---------------------------------------------------------------- widths beside published ones
def jaw(p): m = np.nonzero(p[:, 1] < -124.5)[0]; return m[p[m[:40], 2].argmin()]                          # where the facial artery turns round the lower border of the jaw
WIDE = [  # vessel, where, published mean, spread, source, remark
    ('carotid', zz(1390), 'common carotid', 6.5, .98, 'krejza-2006', 'men, open channel; the source\'s own low end is 7.3 to 7.9 wide'), ('carotid', zz(1415), 'carotid bulb', 7.59, 1., 'baz-2021', ''), ('carotid', zz(1450), 'internal carotid, in the neck', 5.1, .87, 'krejza-2006', 'men, open channel'), ('carotid', zz(1520), 'internal carotid, inside the skull', None, None, None, 'the width is the source\'s own'),
    ('external carotid', .16, 'external carotid, 14 mm from its start', 5.2, None, 'sasikumar-2023', 'men; beyond the roots of its first branches'), ('superior thyroid', .3, 'superior thyroid', 3.5, 1.17, 'ozgur-2009', 'outer width at its start; its branches to the gland 1.4 to 2.1'), ('ascending pharyngeal', .1, 'ascending pharyngeal', 1.5, None, 'cavalcanti-2009', ''), ('lingual', .2, 'lingual', 2.1, .5, 'dinca-2026', 'open channel'),
    ('occipital', .12, 'occipital', 2.05, None, 'muthana-2023', 'at the groove of the digastric muscle'), ('posterior auricular', .12, 'posterior auricular', 1.45, None, 'wen-2026', ''), ('facial', jaw, 'facial, at the border of the jaw', 2.47, None, 'pourani-2025', 'men'), ('facial', lambda p: np.abs(p[:, 2] - 1482).argmin(), 'facial, at the wing of the nose', 1.46, None, 'pourani-2025', ''),
    ('facial', .97, 'angular', .8, None, 'metilda-2024', ''), ('submental', .15, 'submental', .94, None, 'metilda-2024', ''), ('inferior labial', .2, 'inferior labial', 1.3, None, 'metilda-2024', ''), ('superior labial', .2, 'superior labial', 1.6, None, 'metilda-2024', ''), ('lateral nasal', .3, 'lateral nasal', .74, None, 'metilda-2024', ''),
    ('superficial temporal', zz(1506), 'superficial temporal, at the arch', 1.88, None, 'nguyen-2026', '2.67 in salman-2026'), ('superficial temporal', zz(1556), 'its frontal branch', 1.25, None, 'nguyen-2026', ''), ('parietal', .3, 'its parietal branch', 1.13, None, 'nguyen-2026', ''), ('transverse facial', .25, 'transverse facial', 1., .4, 'koziej-2019', '1.78 in salman-2026'),
    ('maxillary', .3, 'maxillary, on the lateral pterygoid muscle', 3.05, .35, 'li-2020', '3.1 +- .4 and 3.0 +- .3 by two ways of reaching it, outer width in 25 cadavers'), ('maxillary', .85, 'maxillary, in the pterygopalatine fossa', 1.9, None, 'lovasz-2023', '2.19 +- .34 in akpinar-2026, 1.73 +- .30 in oz-2022; drawn narrower, because it stops there'), ('middle meningeal', .08, 'middle meningeal', 2.1, None, 'senol-2025', ''), ('inferior alveolar', .1, 'inferior alveolar', .95, .19, 'sarikaya-2026', ''), ('infraorbital', .82, 'infraorbital, at its opening below the eye', 1.5, 1.09, 'zhou-2026', ''), ('inferior thyroid', .3, 'inferior thyroid', 2., None, 'qu-2001', 'over 2; the source\'s own stretch of it is 1.5 to 1.7'),
    ('vertebral', .06, 'vertebral, first stretch', 4.1, None, 'pu-2025', '4.3 left, 3.9 right; the old stretch is 3.2 wide in the source, and the new one tapers into it'), ('jugular', zz(1410), 'internal jugular, middle of the neck', 6.45, None, 'vanzandwijk-2022', 'lying down; 6.3 +- .5 left, 6.6 +- .6 right'), ('external jugular', .5, 'external jugular', 9.3, None, 'rusu-2023', 'the mean given there after stickle-1997, 50 anesthetized patients with heart disease; drawn narrower, because this vein varies much and only 7 to 8 mm lie between the muscle and the skin along its upper third'), ('posterior auricular vein', .2, 'posterior auricular vein', None, None, None, 'normally small; 1.5 in one patient in whom it had grown (kim-2024)'), ('retromandibular', zz(1540), 'superficial temporal vein', 1.3, None, 'nokovitch-2021', 'from .5 to 2'),
    ('facial vein', .08, 'common facial vein, near its end', 5.9, 1.8, 'patel-2021', ''), ('facial vein', .45, 'facial vein, on the face', 2.3, None, 'pistoia-2023', '3.4 to 4.8 mm2 across'), ('superior petrosal', .5, 'superior petrosal sinus', 1.05, .4, 'matur-2026', '1.08 +- .44 right, 1.03 +- .37 left'), ('cavernous, inferior petrosal', .15, 'inferior petrosal sinus', 1.5, .54, 'matur-2026', '1.40 +- .51 right, 1.57 +- .56 left; 2.8 in children and adolescents in colasurdo-2026'), ('superficial middle cerebral', .3, 'superficial middle cerebral vein', 1.99, .5, 'naidoo-2021', ''),
    ('superior anastomotic', .15, 'superior anastomotic vein', 2.7, None, 'brannigan-2024', '2.1 to 3.3'), ('inferior anastomotic', .85, 'inferior anastomotic vein, near the sinus', 3.87, 1.1, 'chin-2026', 'men'), ('superior cerebral 4', .1, 'superior cerebral vein, near the sinus', 1.25, None, 'juskys-2022', '1.4 right, 1.1 left'), ('internal cerebral', .25, 'internal cerebral vein, near its end', 2.05, .47, 'hou-2021', '1.49 +- .39 at its start'), ('basal', .12, 'basal vein, near its end', 1.65, .61, 'hou-2021', '')]
SINUS = [('sagittal, right transverse, right sigmoid', lambda p: np.linalg.norm(p - [MID, -20, 1611], axis=1).argmin(), 'superior sagittal sinus, behind', 6.73, 2.34, 'kamasak-2026', '6.4 +- 1.0 in paudel-2024, at most 7.3 in boddu-2018'), ('sagittal, right transverse, right sigmoid', lambda p: np.linalg.norm(p - [-47, -20, 1518], axis=1).argmin(), 'right transverse sinus', 5.33, 2.05, 'kamasak-2026', 'at most 7.5 on the larger side in boddu-2018'),
         ('left transverse, left sigmoid', lambda p: np.linalg.norm(p - [46, -20, 1518], axis=1).argmin(), 'left transverse sinus', 5.71, 2.45, 'kamasak-2026', ''), ('sagittal, right transverse, right sigmoid', lambda p: np.linalg.norm(p - [-54, -57, 1507], axis=1).argmin(), 'right sigmoid sinus', 8.8, None, 'boddu-2018', 'the widest place, in 20 patients with raised pressure inside the skull'), ('left transverse, left sigmoid', lambda p: np.linalg.norm(p - [52, -57, 1507], axis=1).argmin(), 'left sigmoid sinus', 8.8, None, 'boddu-2018', 'the widest place, in 20 patients with raised pressure inside the skull'),
         ('great cerebral', .8, 'great cerebral vein, near its end', 3.29, None, 'hou-2021', '2.89 +- 1.07 by 3.75 +- 1.56, as a circle of the same area'), ('straight', .12, 'straight sinus, near its start', 4.13, None, 'hou-2021', '5.55 +- 1.88 by 3.08 +- .94, as a circle of the same area'), ('straight', .5, 'straight sinus, middle', 3., .8, 'paudel-2024', ''), ('inferior sagittal', .2, 'inferior sagittal sinus', None, None, None, 'no published width found')]
table = []
for n, where, label, mean, sd_, src, say in WIDE:
    got = []
    for sd in SIDE: name = next(x for x in (f'{sd} {n}', 'left vertebral, basilar') if x in LINES); got.append(width(name, where)[0])
    table.append({'vessel': label, 'diameter here, left and right': [r1(x, 2) for x in got], 'published': mean, 'spread': sd_, 'source': src, 'remark': say})
for n, where, label, mean, sd_, src, say in SINUS: table.append({'vessel': label, 'diameter here (of a circle as large as the cross-section)': r1(width(n, where)[0], 2), 'published': mean, 'spread': sd_, 'source': src, 'remark': say})
out['widths'] = table; L = lambda n, k=0: r1(S_[n][-1], k)
g, t = LINES['great cerebral']['p'], LINES['straight']['p']; gt = np.vstack([g, t[1:]]); at_s = arc(gt); top = int(np.where(gt[:, 1] < -30, gt[:, 2], 0).argmax()); near_ = lambda x: gt[np.abs(at_s - at_s[top] - x).argmin()] - gt[top]; bend_ = np.degrees(np.arccos(near_(-8) @ near_(8) / np.linalg.norm(near_(-8)) / np.linalg.norm(near_(8)))); sss = LINES['sagittal, right transverse, right sigmoid']['p']
out['lengths'] = {'common carotid, from its low end to the fork, left and right': [r1(S_[f'{sd} carotid'][nearest(LINES[f'{sd} carotid']['p'], LINES[f'{sd} external carotid']['p'][0])[0]], 0) for sd in SIDE], 'occipital (132 in muthana-2023)': [L(f'{sd} occipital') for sd in SIDE], 'great cerebral vein (9.3 +- 4.8, 1.5 to 41.8 in hou-2021)': L('great cerebral', 1),
                  'straight sinus (43.6 in hou-2021)': L('straight', 1), 'internal cerebral vein (36.9 in hou-2021)': [L(f'{sd} internal cerebral', 1) for sd in SIDE], 'internal jugular vein, with the old stretch': [L(f'{sd} jugular') for sd in SIDE], 'superior sagittal sinus, from the foramen cecum to the confluence (321 to 357, mean 338.8 in bruno-2017)': r1(S_['sagittal, right transverse, right sigmoid'][nearest(sss, np.array([-2.6, -2.8, 1518.2]))[0]], 0), 'the same channel to the opening of the right jugular vein': L('sagittal, right transverse, right sigmoid')}


# ---------------------------------------------------------------- bones and cartilages
def runs(n, i, gap=3.):
    """stretches of a vessel, from the places along it that are touched"""
    s = np.unique(np.round(S_[n][i], 2)); k = np.r_[0, np.nonzero(np.diff(s) > gap)[0] + 1, len(s)]; return max((s[b - 1] - s[a] for a, b in zip(k[:-1], k[1:])), default=0.)


OLD = {n: [SOURCE(i) for i in l] for n, l in (('left carotid', ('FJ3483', 'FJ1682M')), ('right carotid', ('FJ3564', 'FJ1682')), ('left vertebral, basilar', ('FJ1725M', 'FJ1672', 'FJ1844')), ('right vertebral', ('FJ1725', 'FJ1672', 'FJ1844')), ('left jugular', ('FJ3485',)), ('right jugular', ('FJ3585',)))}
kept = lambda n, x: n in OLD and min(o(x[None])[0][0] for o in OLD[n]) < .15                            # is this place of a vessel in (or on) the old stretch that the source gave it?
CANAL = [('^(left|right) carotid$', 'temporal', 'carotid canal (in this body only its mouth is open; behind it the bone is solid)'), ('^(left|right) carotid$', 'sphenoid', 'groove beside the hollow of the pituitary gland'), ('vertebral', 'vertebra|axis|atlas', 'holes of the neck vertebrae and the groove on the atlas'), ('vertebral', 'occipital', 'great opening of the skull'), ('(left|right) jugular$|sigmoid|petrosal', 'temporal|occipital', 'jugular opening and the grooves that lead to it'), ('middle meningeal$', 'sphenoid', 'spinous hole (a pit in this body, closed above by about 4 mm of bone)'), ('middle meningeal', 'temporal|parietal|frontal', 'groove on the inside of the skull'),
         ('inferior alveolar', 'mandible', 'canal of the lower jaw (solid bone in this body)'), ('infraorbital', 'maxilla|zygomatic|sphenoid', 'canal under the eye socket (solid bone in this body)'), ('sagittal|transverse, left', 'parietal|frontal|occipital|temporal', 'groove on the inside of the skull'), ('petrosal|cavernous', 'temporal|sphenoid|occipital', 'groove on the inside of the skull')]
found = []
for pid, x in PT.items():
    for k in S.shapes:
        if k.kind not in ('bone', 'tooth', 'cartilage'): continue
        i = np.nonzero(((x > k.box[0]) & (x < k.box[1])).all(1))[0]
        if not len(i): continue
        d = k(x[i])[0]; m = d < -.1
        if not m.any(): continue
        m[m] = inside(*k.vf, x[i[m]])
        for n in np.unique(OWN[pid][i[m]]): j = i[m & (OWN[pid][i] == n)]; e = -k(x[j])[0]; found.append({'vessel': str(n), 'bone': k.name, 'deepest': r1(e.max(), 2), 'longest stretch': r1(runs(n, AT[pid][j])), 'at': xyz(x[j[e.argmax()]]), 'where the source has its own vessel': bool(kept(n, x[j[e.argmax()]])), 'way': next((c for a, b, c in CANAL if re.search(a, n) and re.search(b, k.name, re.I)), None)})
found.sort(key=lambda q: -q['deepest'])

def hole(i, near):
    """the highest level at which an opening in a bone, near this place, has a closed edge: its middle and half-width"""
    v, f = mesh(i); L = [(z, c) for z in np.arange(1498, 1504.1, .5) for c in cuts(v, f, np.array([0, 0, z + .01]), np.array([0, 0, 1.])) if .8 < c[1] < 3.5 and np.linalg.norm(c[0][:2] - near) < 2.5]; return max(L, key=lambda x: x[0])


mouth = {}
for sd, i, m in (('left', 'FJ3281', 1), ('right', 'FJ3386', -1)):
    for n, b, near, what in (('carotid', i, (29.1, -85), 'mouth of the carotid canal'), ('middle meningeal', 'FJ3394', (28.8, -97), 'spinous hole')): z, c = hole(b, flip(m, [*near, 0])[0, :2]); q = LINES[f'{sd} {n}']; k = zz(z)(q['p'][:-60]); mouth[f'{sd} {n}, {what}'] = {'middle of the opening': xyz([*c[0][:2], z]), 'its half-width': r1(c[1]), 'middle of the artery at that height': xyz(q['p'][k]), 'half-width of the artery': r1(q['r'][k]), 'distance of the middles': r1(np.linalg.norm(q['p'][k, :2] - c[0][:2]))}
out['bones'] = {'openings in the base of the skull': mouth, 'points of the meshes tested': int(sum(map(len, PT.values()))), 'inside a bone or cartilage by more than .1 mm but not in a way that it uses': [{k: v for k, v in q.items() if k != 'way'} for q in found if not q['way']], 'in a canal, hole or groove that it uses': [q for q in found if q['way']]}

# ---------------------------------------------------------------- cover of skin
skin = {}
for pid, x in PT.items():
    d = -S.skin(x)[0]
    for n in np.unique(OWN[pid]): m = OWN[pid] == n; j = d[m].argmin(); skin[str(n)] = [r1(d[m].min()), r1(np.median(d[m])), xyz(x[m][j])]
OUTER = 'facial|temporal|occipital|auricular|labial|nasal|parietal|submental|jugular|retromandib|front division'
out['skin'] = {'outside the skin': [k for k, v in skin.items() if v[0] < 0], 'cover over the wall: least, middle, and where it is least': dict(sorted(((k, v) for k, v in skin.items() if re.search(OUTER, k) and not re.search('petrosal|cerebral|sinus|sagittal|transverse, ', k)), key=lambda x: x[1][0])), 'published': {'facial artery': '6.3 at the border of the jaw, 8.0 at the corner of the mouth, 8.0 at the wing of the nose (pourani-2025)', 'facial vein': 'about 10 at the jaw, 9 to 10 on the cheek, 4 to 5 at the nose (pistoia-2023)'}}
depth = lambda n, z: r1(-S.skin(LINES[n]['p'][[zz(z)(LINES[n]['p'])]])[0][0] - LINES[n]['r'][zz(z)(LINES[n]['p'])])
out['skin']['facial artery here at the jaw, the corner of the mouth, the wing of the nose, left and right'] = [[r1(-S.skin(LINES[f'{sd} facial']['p'][[k(LINES[f'{sd} facial']['p'])]])[0][0] - 1.2) for k in (jaw, lambda p: np.abs(p[:, 1] + 155).argmin(), zz(1482))] for sd in SIDE]

# ---------------------------------------------------------------- what lies over what in the neck
LAYER = [('carotid', 'digastric|stylohyoid|omohyoid|sternothyroid|sternohyoid|sternocleidomastoid'), ('external carotid', 'digastric|stylohyoid|sternocleidomastoid'), ('superior thyroid', 'omohyoid|sternothyroid'), ('lingual', 'digastric|stylohyoid|hyoglossus'), ('facial', 'digastric|stylohyoid'), ('occipital', 'digastric|sternocleidomastoid'),
         ('jugular', 'digastric|omohyoid|sternohyoid|sternocleidomastoid'), ('facial vein', 'digastric|sternocleidomastoid'), ('external jugular', 'omohyoid|sternocleidomastoid'), ('anterior jugular', 'sternocleidomastoid|sternohyoid')]
layer = {}
for sd in SIDE:
    for n, pat in LAYER:
        q = LINES[f'{sd} {n}']['p'][::2]; ds = np.gradient(arc(q)); d, g = S.skin(q); by = {}
        for k in S.shapes:
            m = re.fullmatch(f'{sd} ({pat})', k.name, re.I)
            if m: o = rays(*k.vf, q, g)[1] < -d; w = by.setdefault(m[1].lower(), np.zeros((3, len(q)), bool)); i = inside(*k.vf, q); w |= np.stack([o & ~i, ~o & ~i & (rays(*k.vf, q, -g)[1] < 25), i])
        layer[f'{sd} {n}'] = {k: {t: [r1(ds[x].sum(), 0), r1(q[x, 2].min(), 0), r1(q[x, 2].max(), 0)] for t, x in zip(('over the vessel', 'beneath it', 'round its middle'), (w[0] & ~w[2], w[1] & ~w[0] & ~w[2], w[2])) if x.any()} for k, w in by.items()}
out['layers of the neck: where a muscle lies over a vessel (between it and the nearest skin), beneath it (within 25 mm) or round its middle: length, lowest and highest place'] = layer

# ---------------------------------------------------------------- the places that each must pass
P = {}; gap = lambda k, n, i: float(k(LINES[n]['p'][i])[0].min()); get = lambda pat: next(k for k in S.shapes if re.fullmatch(pat, k.name, re.I))
for sd, s in SIDE.items():
    R = P[sd] = {}; p, r = LINES[f'{sd} facial']['p'], LINES[f'{sd} facial']['r']; k = jaw(p); mv = get(f'{sd}-masseter').vf[0]; jv = get('mandible').vf[0]; b = jv[(np.abs(jv[:, 1] - p[k, 1]) < 1.5) & (np.sign(jv[:, 0] + .65) == s)]
    R['facial artery round the lower border of the jaw'] = {'lowest place': xyz(p[k]), 'lowest point of the jaw there, height': r1(b[:, 2].min()), 'wall to bone': r1(gap(get('mandible'), f'{sd} facial', slice(k - 6, k + 7)) - r[k], 2), 'wall of the artery to the nearest point of the masseter': r1((get(f'{sd}-masseter')(p[k - 25:k + 26])[0] - r[k - 25:k + 26]).min())}
    v = LINES[f'{sd} facial vein']['p']; row = []
    for z in range(1443, 1463, 3): e = mv[np.abs(mv[:, 2] - z) < 1.6][:, 1].min(); a, b = (q[i + np.abs(q[i:, 2] - z).argmin()] for q, i in ((p, k), (v, int(np.nonzero(v[:, 1] < -116)[0][0])))); row.append([z, r1(e - a[1]), r1(e - b[1])])
    R['facial artery and facial vein at the front edge of the masseter: height, middle of the artery in front of the edge by, middle of the vein in front (+) or behind it on the muscle (-) by'] = row
    n = f'{sd} superficial temporal'; p, r = LINES[n]['p'], LINES[n]['r']; tb = get(f'{sd} temporal bone'); d = tb(p)[0]; m = (p[:, 2] > 1498) & (p[:, 2] < 1524); k = np.nonzero(m)[0][d[m].argmin()]; ear = get('external ear'); e = ear(p[[k]])[0][0]
    arch = tb.vf[0]; arch = arch[(np.abs(arch[:, 1] - p[k, 1]) < 1) & (arch[:, 0] * s > 55)]; R['superficial temporal artery over the root of the zygomatic arch'] = {'place': xyz(p[k]), 'the arch there, from and to height': [r1(arch[:, 2].min()), r1(arch[:, 2].max())], 'wall to bone': r1(d[k] - r[k], 2), 'in front of the tragus by': r1(ear.vf[0][(ear.vf[0][:, 0] * s > 65.5) & (np.abs(ear.vf[0][:, 2] - p[k, 2]) < 3)][:, 1].min() - p[k, 1]), 'published': '10.9 +- 4.1 mm in front of the tragus (nguyen-2026)', 'to the ear': r1(e - r[k]), 'cover of skin': r1(-S.skin(p[[k]])[0][0] - r[k])}
    n = f'{sd} occipital'; p, r = LINES[n]['p'], LINES[n]['r']; g = get(f'{sd}-greater-occipital-nerve'); d = g(p, 60)[0]; m = p[:, 2] > 1494; k = np.nonzero(m)[0][d[m].argmin()]; oc = get('occipital bone').vf[0]; ini = oc[(np.abs(oc[:, 0]) < 4) & (oc[:, 2] < 1540)]; ini = ini[ini[:, 1].argmax()]
    R['occipital artery with the greater occipital nerve'] = {'nearest place': xyz(p[k]), 'wall to nerve': r1(d[k] - r[k], 2), 'length with the nerve within 6 mm': r1((np.diff(S_[n])[(d[:-1] < 6) & m[:-1]]).sum()), 'from the midline at the nuchal line (z 1504)': r1(abs(p[np.nonzero(m)[0][np.abs(p[m, 2] - 1504).argmin()], 0] + .65)), 'published': '41 +- 2 mm from the midline at the nuchal line (wang-2023); the nerve lies over the artery where they cross (shimizu-2007)', 'at the crossing the wall of the nerve is nearer to the skin than the middle of the artery by': r1(S.skin((p[k] - g(p[[k]], 60)[1][0] * d[k])[None])[0][0] - S.skin(p[[k]])[0][0]), 'wall to the occipital muscle at z 1506, 1510, 1514, 1518': [r1(get(f'{sd}-occipital-belly-of-occipitofrontalis')(p[[j]])[0][0] - r[j], 2) for j in (np.nonzero(m)[0][np.abs(p[m, 2] - z).argmin()] for z in (1506, 1510, 1514, 1518))], 'above the outer knob of the skull by': r1(p[k, 2] - ini[2]), 'wall to skull': r1(get('occipital bone')(p[[k]])[0][0] - r[k])}
    n = f'{sd} external jugular'; p, r = LINES[n]['p'], LINES[n]['r']; M = get(f'{sd} sternocleidomastoid'); d = M(p)[0]; g = S.skin(p)[1]; h = half(LINES[n], np.arange(len(p)), M(p)[1]); over = np.isfinite(rays(*M.vf, p, -g)[1]) & (rays(*M.vf, p, -g)[1] < 9); under = rays(*M.vf, p, g)[1] < -S.skin(p)[0]; f = over & ~under; ds = np.r_[np.diff(S_[n]), 0]
    R['external jugular vein on the outside of the sternocleidomastoid'] = {'length over the muscle': r1(ds[f].sum()), 'heights': [r1(p[f, 2].min()), r1(p[f, 2].max())], 'length beneath it': r1(ds[under & ~over].sum()), 'wall to muscle, middle value over the muscle': r1(np.median((d - h)[f]), 2), 'pressed in, most': r1((h - d)[f].max(), 2), 'leaves its hind border at height': r1(p[f, 2].min()), 'height, room between the muscle and the outer face of the skin, thickness of the vein': [[z, r1((d - S.skin(p)[0])[zz(z)(p)]), r1(2 * h[zz(z)(p)])] for z in range(1410, 1446, 5)]}
    v, p = LINES[f'{sd} retromandibular']['p'], LINES[f'{sd} superficial temporal']['p']; R['superficial temporal vein against the artery, from the arch upward'] = {'height, how far the vein lies behind the artery, distance of the middles': [[z, r1(v[np.abs(v[:, 2] - z).argmin(), 1] - p[np.abs(p[:, 2] - z).argmin(), 1]), r1(cKDTree(p).query(v[np.abs(v[:, 2] - z).argmin()])[0])] for z in (1504, 1508, 1512, 1520, 1530, 1540)], 'published': 'vein behind the artery in 86 of 100, 4.2 +- 3.7 mm from it (nguyen-2026)'}
    v, a = LINES[f'{sd} retromandibular']['p'], np.vstack([LINES[f'{sd} external carotid']['p'], LINES[f'{sd} superficial temporal']['p']]); fn = get(f'{sd}-facial-nerve').vf[0]; row = []
    for z in range(1454, 1496, 4):
        q = v[zz(z)(v)]; c = a[zz(z)(a)]; w = fn[(np.linalg.norm(fn[:, 1:] - q[1:], axis=1) < 5) & (np.sign(fn[:, 0]) == s)]; row.append([z, r1(abs(q[0]) - abs(c[0])), r1((np.abs(w[:, 0]) - abs(q[0])).mean()) if len(w) else None])
    R['retromandibular vein between external carotid and facial nerve: height, further out than the artery by, facial nerve further out than the vein by (none: no branch within 5 mm)'] = row
    c, j = LINES[f'{sd} carotid'], LINES[f'{sd} jugular']; row = []
    for z in range(1350, 1496, 12): a, b = zz(z)(c['p']), zz(z)(j['p']); u = j['p'][b] - c['p'][a]; row.append([z, r1(s * u[0]), r1(u[1]), r1(np.degrees(np.arctan2(u[1], s * u[0])), 0), r1(np.linalg.norm(u) - c['r'][a] - half(j, b, u))])
    R['internal jugular vein beside the common and the internal carotid artery: height, further out by, further back by, degrees behind straight outward, gap between the walls'] = row; R['published place of the vein'] = 'outward of the artery at the upper border of the thyroid cartilage (z 1420 here), moving in front of it further down (200 patients, qin-2010); in front, outward or between the two in 187 of 188 patients (turba-2005); of 104 veins 42 outward and forward, 39 outward, 22 outward and back, 1 behind (goswami-2025)'
    R['common carotid artery and the sternothyroid muscle: height, depth of its wall in the muscle'] = [[z, r1(max(0, c['r'][i] - min(k(c['p'][[i]], 14.)[0][0] for k in S.shapes if k.name.lower() == f'{sd} sternothyroid')))] for z in range(1340, 1404, 6) for i in [zz(z)(c['p'])]]
    vg = get(f'{sd}-vagus-nerve').vf; c, j = c['p'], j['p']; row = []; lar = []; rc, rj = LINES[f'{sd} carotid']['r'], LINES[f'{sd} jugular']
    for z in range(1366, 1496, 8):
        a, b = zz(z)(c), zz(z)(j); L_ = cuts(*vg, np.array([0, 0, z + .01]), np.array([0, 0, 1.])); w, e = min(L_, key=lambda x: np.linalg.norm(x[0][:2] - (c[a, :2] + j[b, :2]) / 2) - 3 * x[1]); u = (j[b] - c[a])[:2]; h = np.array([-u[1], u[0]]) / np.linalg.norm(u); h *= np.sign(h[1])
        row.append([z, r1((w[:2] - c[a, :2]) @ u / (u @ u), 2), r1((w[:2] - c[a, :2]) @ h), r1(np.linalg.norm(w - c[a]) - rc[a] - e), r1(np.linalg.norm(w - j[b]) - half(rj, b, w - j[b]) - e)])
        lar += [[z, r1(s * (x[0] - c[a, 0])), r1(x[1] - c[a, 1]), r1(np.linalg.norm(x - c[a]) - rc[a] - y)] for x, y in L_ if y < .8 and 1440 < z < 1480 and -9 < s * (x[0] - c[a, 0]) < 1]
    R['vagus nerve between carotid (0) and jugular vein (1): height, share of the way, behind the line between them by, gap to the wall of the artery, of the vein (published: behind and between the two, gray-1918, pp. 648 and 911)'] = row; R['superior laryngeal nerve against the middle of the internal carotid: height, further out by, further back by, gap to its wall (published: behind the internal carotid and down the side of the throat, gray-1918, p. 912)'] = lar
    # the platysma over the facial vessels, along the straight way to the skin
    pl = get(f'{sd} platysma'); row = {}
    for n in ('facial vein', 'facial'):
        q = LINES[f'{sd} {n}']; p = q['p']; i = np.nonzero((p[:, 1] < -106) & (p[:, 1] > -142) & (np.abs(p[:, 0]) > 33))[0][::2]; g = S.skin(p[i])[1]; w = half(q, i, g); t = np.arange(-3, 9, .1); x = np.array([(lambda m: t[np.nonzero(m)[0].max()] if m.any() else np.nan)(inside(*pl.vf, p[a] + np.outer(t, b))) for a, b in zip(i, g)]) - w; m = np.isfinite(x)
        row[n] = {'places tested': len(i), 'without muscle on the way': int((~m).sum()), 'outer face of the muscle outside the wall of the vessel by, least and middle': [r1(x[m].min(), 2), r1(np.median(x[m]), 2)], 'where least': xyz(p[i[m]][x[m].argmin()])}
    R['platysma over the facial vessels at the jaw'] = row
    # the middle meningeal artery lies between the arteries of the brain and the bone
    row = []
    for n in ('middle meningeal', 'middle meningeal back'):
        p, r = LINES[f'{sd} {n}']['p'], LINES[f'{sd} {n}']['r']; g = S.skin(p)[1]
        for k in S.shapes:
            if k.kind != 'vessel' or not re.search('temporal|sulcus|frontal|parietal|cerebral|angular', k.name, re.I) or not re.search('artery|branch', k.name, re.I) or (k.box[1] < p.min(0) - 4).any() or (k.box[0] > p.max(0) + 4).any(): continue
            y, w = profile(k.src); d, j_ = cKDTree(y).query(p); m = d - w[j_] - r; i = int(m.argmin())
            if m[i] < 2: row.append([r1((p[i] - y[j_[i]]) @ g[i]), r1(m[i], 2), n, k.name, xyz(p[i])])
    R['middle meningeal artery where it crosses the arteries of the brain: nearer to the skull than they are by (middle to middle), gap between the walls'] = sorted(row)
    # the carotid artery inside the cavernous sinus
    A, B = PART[f'{sd}-carotid-artery'], PART['venous-sinuses']; x = A['v'][A['v'][:, 2] > 1511]; R['internal carotid artery in the cavernous sinus: from front to back, share of its wall that lies inside the sinus'] = [[f'y {y + 3} to {y}', r1(inside(B['v'], B['f'], x[m]).mean(), 2)] for y in range(-116, -95, 3) for m in [(x[:, 1] > y) & (x[:, 1] <= y + 3)] if m.any()]
P['arteries of the lips at the midline: distance between the ends of the two sides, bend where they meet, degrees'] = {n: (lambda a, b: [r1(np.linalg.norm(a[-1] - b[-1]), 3), r1(np.degrees(np.arccos(np.clip(unit(a[-1] - a[-4]) @ unit(b[-4] - b[-1]), -1, 1))), 0)])(*(LINES[f'{sd} {n} labial']['p'] for sd in SIDE)) for n in ('superior', 'inferior')}
root = LINES['sagittal, right transverse, right sigmoid']['p']; rr = LINES['sagittal, right transverse, right sigmoid']['r']; m = (root[:, 2] > 1540) & (np.arange(len(root)) < np.nonzero(root[:, 0] < -6)[0][0]); bone = np.min([k(root[m])[0] for k in S.skull()], 0); cut_ = [across('venous-sinuses', root[i], tangent(root)[i])[0] for i in np.nonzero(m)[0][::12]]
P['superior sagittal sinus'] = {'starts at': xyz(root[0]), 'top of the crista galli': xyz(max(mesh('FJ3199')[0], key=lambda x: x[2] - 9 * (abs(x[0] - MID) > 2))), 'middle of the mesh away from the plane between the halves of the brain (x -0.6), most': r1(np.abs(np.array(cut_)[:, 0] - MID).max(), 2), 'gap between its wall and the inner face of the vault, least, middle and most (negative: in its groove)': [r1(x, 2) for x in np.percentile(bone - rr[m], [0, 50, 100])], 'where the gap is widest': xyz(root[m][(bone - rr[m]).argmax()]), 'runs on into the right transverse sinus': bool(root[-1, 0] < -20)}


def groove(p, wide=9.):
    """the inner face of the skull above and below a place of a transverse sinus: height of the bottom of the groove (where the bone lies farthest behind the bridge between its two lips) against the middle of the sinus, and its depth"""
    d = p - np.array([0., -75, 0]); d[2] = 0; d /= np.linalg.norm(d); h = np.arange(-wide, wide + .1, .5); t = np.min([rays(*k.vf, p - d * 8 + np.outer(h, [0, 0, 1]), d)[1] for k in S.skull()], 0); e = np.zeros(len(h))
    for i in range(len(h)): e[i] = t[i] - min(np.interp(h[i], [h[a], h[b]], [t[a], t[b]]) for a in range(i + 1) for b in range(i, len(h)) if a < b)
    return h[e.argmax()], e.max()


tent = mesh('FJ1843')[0]; q = tent[:, :2] - [-.65, -55]; far = np.linalg.norm(q, axis=1); turn = np.degrees(np.arctan2(-q[:, 0], q[:, 1])); edge = []       # the attached edge of the tentorium, which the source has on the right side only
for lo in range(4, 64, 6): m = (turn >= lo) & (turn < lo + 6); edge.append(tent[m][far[m] > far[m].max() - 1.5].mean(0))
P['transverse sinuses'] = {}
for sd, n in (('right', 'sagittal, right transverse, right sigmoid'), ('left', 'left transverse, left sigmoid')):
    p, r = LINES[n]['p'], LINES[n]['r']; g = []
    for x in (11, 16, 21, 26, 32, 38, 44, 50): i = np.abs(p - SIDE[sd] * np.array([x, 0, 0]) + .65 * np.array([1, 0, 0]))[:, 0] + 99 * (p[:, 1] < -30) + 99 * (p[:, 2] > 1521); i = int(i.argmin()); a, b = groove(p[i]); g.append([x, r1(p[i, 2]), r1(r[i]), r1(a), r1(b)])
    B = PART['venous-sinuses']; turn_ = []
    for x in (14, 20, 28, 36, 44, 50):
        i = int((np.abs(p[:, 0] - SIDE[sd] * x + .65) + 99 * (p[:, 1] < -34) + 99 * (p[:, 2] > 1523)).argmin()); y = tangent(p)[i]; away = min((k(p[[i]], 20.) for k in S.skull()), key=lambda d: d[0][0])[1][0]; away = unit(away - away @ y * y); a = np.arange(48) * np.pi / 24; d = np.cos(a)[:, None] * away + np.sin(a)[:, None] * np.cross(y, away); w = rays(B['v'], B['f'], np.repeat(p[[i]], 48, 0), d)[1]; turn_.append([x, r1(np.degrees(np.angle((w * np.exp(3j * a)).sum())) / 3, 0)])
    P['transverse sinuses'][sd] = {'distance from the midline, corner of the three-sided cross-section turned from the direction straight away from the bone by, degrees (60: the flat side would point there)': turn_, 'distance from the midline, height of the middle line, half-width, bottom of the groove in the occipital bone above (+) or below (-) it by, depth of the groove': g}
p, r = LINES['sagittal, right transverse, right sigmoid']['p'], LINES['sagittal, right transverse, right sigmoid']['r']
P['transverse sinuses']['right']['attached edge of the source\'s tentorium: place, distance to the wall of the sinus (negative: the edge runs into the sinus)'] = [[xyz(x), r1((lambda d: d.min() - r[d.argmin()])(np.linalg.norm(p - x, axis=1)))] for x in edge]
p = LINES['straight']['p']; row = []
for y in range(-40, -9, 6): m = (np.abs(tent[:, 1] - y) < 1.2) & (tent[:, 0] > -6); row.append([y, r1(p[np.abs(p[:, 1] - y).argmin(), 2]), r1(tent[m, 2].mean())])
gal = LINES['great cerebral']; P['great cerebral vein'] = {'from': xyz(gal['p'][0]), 'top of its bend behind the corpus callosum': xyz(gt[top]), 'angle between the 8 mm before the top and the 8 mm after it, degrees': r1(bend_, 0), 'published': '77.2 +- 18.0 degrees, 25 to 111, between this vein and the straight sinus (hou-2021)', 'wall to the corpus callosum, least': r1(min((k(gal['p'])[0] - gal['r']).min() for k in S.shapes if re.search('corpus callosum|splenium', k.name, re.I)), 2)}
P['basal vein beside the posterior cerebral artery: from front to back, vein nearer to the midline than the artery by, above it by'] = pb = {}
for sd, s in SIDE.items():
    pc = np.vstack([profile(i + ('M' if s > 0 else ''))[0] for i in ('FJ1714', 'FJ1723')]); bv = LINES[f'{sd} basal']['p']; pb[sd] = [[y, r1(s * (pc[j, 0] - bv[i, 0])), r1(bv[i, 2] - pc[j, 2])] for y in range(-96, -58, 6) for i in [int(np.abs(bv[:, 1] - y).argmin())] for j in [int(np.linalg.norm(pc - bv[i], axis=1).argmin())]]; pb[f'{sd}, wall to the peduncle of the midbrain at the same places'] = [[y, r1(min(k(bv[[i]], 14.)[0][0] for k in S.shapes if k.name == 'Peduncle of midbrain') - LINES[f'{sd} basal']['r'][i])] for y in range(-96, -58, 6) for i in [int(np.abs(bv[:, 1] - y).argmin())]]
P['straight sinus'] = {'starts at the end of the great cerebral vein, gap': r1(np.linalg.norm(p[0] - LINES['great cerebral']['p'][-1]), 2), 'from': xyz(p[0]), 'ends in the confluence, at the start of the left transverse sinus': xyz(p[-1]), 'falls backwards by, degrees': r1(np.degrees(np.arctan2(p[0, 2] - p[-1, 2], p[-1, 1] - p[0, 1]))), 'place from front to back, height of the sinus, height of the inner edge of the tentorium beside it': row}
out['passing places'] = P

# ---------------------------------------------------------------- overlaps with everything else
STRETCH = "the source's own stretch, kept on its own line: there the source's shapes overlap one another"
WHY = [  # vessel, shape, why the overlap is left
    ('carotid$|jugular$|vertebral|basilar|inferior thyroid', 'aorta|brachiocephalic|subclavian|cerebral artery|cerebellar artery|pontine artery|spinal artery|ophthalmic artery|communicating artery|choroidal artery|central branch|thyrocervical|transverse cervical artery|inferior thyroid artery', 'joins: the vessel springs from this one, runs on into it or gives it off'),
    ('right carotid$', 'sternothyroid', 'the source starts this artery inside the muscle; the new stretch leaves it on a gentle curve and lies behind it from z 1368 up, between muscle and thyroid gland, which touch one another'), ('vertebral', 'pons|medulla', 'the basilar artery runs on the middle line of the two tubes that the source has for it, which press into the brain stem as well'),
    ('sagittal|transverse, |straight|petrosal', 'tentorium', 'the sinuses run in the attached edge of the tentorium'), ('cavernous', 'nerve', 'these nerves run in the wall of the cavernous sinus'), ('cavernous', 'ophthalmic artery|communicating', 'these arteries spring from the carotid artery where it leaves the roof of the sinus'), ('internal cerebral', 'choroid plexus', 'this vein runs beside the choroid plexus in the roof of the third ventricle, as in life'), ('superior thyroid|inferior thyroid', 'thyroid-gland', 'the vessel ends in or runs through what it supplies or drains'), ('lingual', 'tongue|glossus|constrictor', 'the vessel ends in or runs through what it supplies or drains'),
    ('carotid$', 'thyroid-gland', 'the artery lies against the side of the thyroid gland, as it does in life, in a gap narrower than itself'),
    ('', 'parotid', 'the vessel runs in or along the parotid gland, as it does in life'), ('', 'lymph-node', 'lymph nodes, modeled earlier, that lie along this vessel in life'), ('', 'platysma', 'the vessel runs beneath the platysma, which lies directly on bone, muscle or gland here'),
    ('labial|facial|nasal|alveolar|submental', 'buccinator|orbicularis|levator|zygomaticus|depressor|mentalis|nasalis', 'the thin muscles of the face leave less room than the vessel is wide'), ('vertebral', 'longus|intertransversarii|scalenus', 'on its way into the hole of the sixth neck vertebra it passes between small muscles that touch one another'),
    ('jugular', 'thoracic-duct', 'the duct, modeled earlier, opens into the angle between this vein and the subclavian vein'), ('facial$', 'submandibular gland|palatine-tonsil|gingiva', 'the gland under the jaw on one side, the tonsil and the gum on the other leave less room than the artery is wide'),
    ('jugular|carotid|superior thyroid|inferior thyroid|facial vein|front division|occipital|posterior auricular|lingual|pharyngeal', 'cleido|omohyoid|sternohyoid|sternothyroid|thyrohyoid|digastric|stylo|splenius|longissimus|longus|salpingo|palat|constrictor|trapezius|semispinalis|scalenus', 'muscles of the neck that touch one another or the next vessel: no gap as wide as the vessel is left'),
    ('maxillary|alveolar|meningeal|transverse facial|facial vein|infraorbital|external carotid', 'pterygoid|masseter|temporalis', 'the vessel lies on this muscle, in a gap narrower than itself'), ('meningeal', 'external ear', 'the root of the ear reaches into the side wall of the skull in the source'), ('temporal|parietal|frontal|retromandibular|auricular|occipital|transverse facial', 'temporalis|belly|aponeurosis|external ear', 'the scalp and the skin before and behind the ear are only 2 to 4 mm thick here'),
    ('cerebral|anastomotic|basal|sagittal|straight|transverse, |petrosal|cavernous|meningeal', 'gyrus|lobe|lobule|colliculus|callosum|peduncle|fornix|stria|thalamus|cerebell|medulla|pons|insula', 'between brain and skull, or between two parts of the brain, the gap is narrower than the vessel'), ('cerebral|anastomotic|sagittal|transverse, |petrosal|cavernous|meningeal|straight', 'artery$|branch of', 'crosses a small artery on the surface of the brain'), ('external jugular', 'superficial cervical artery', 'crosses this small artery'),
    ('', 'nerve|plexus|sympathetic', 'lies against this nerve, modeled earlier'), ('', 'cartilage', 'touches this cartilage')]
MORE = 'intervertebral disk|tentorium|parahippocampal|thalamus$|fornix|stria |colliculus|optic (tract|chiasm)|membrane|lacrimal (gland|sac)|raphe|ligament|amygdala|corona|habenula'
SMALL = [Shape(e['name'], np.array(e['bounds'], float), (lambda e: lambda: mesh(e))(e), e['id']) for e in bp3d.CATALOG if e['name'] and re.search(MORE, e['name'], re.I) and e['id'] not in BY and e['bounds'][1][2] > LOW and not re.search('sinuses|of (left|right) (lens|eye)|disk of (third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth) thoracic|lumbar', e['name'])]
GONE = {i for p in parts for i in p.get('in_place_of', ())}; ALL = [k for k in S.shapes + SMALL if k.src not in GONE and k.kind not in ('bone', 'tooth')]
KEPT = {n: cKDTree(np.vstack([resample(profile(o.src)[0], .5) for o in OLD[n]])).query(q['p'])[0] < .35 if n in OLD else np.zeros(len(q['p']), bool) for n, q in LINES.items()}      # points of a line that lie on the source's own line
rows = []
for n, q in LINES.items():
    p, r = q['p'], q['r']; lo, hi_ = (p - r[:, None]).min(0), (p + r[:, None]).max(0); ds = np.gradient(S_[n])
    for k in ALL:
        if (k.box[1] < lo).any() or (k.box[0] > hi_).any(): continue
        d, g = k(p, 14.); m = d < -.01; d = half(q, np.arange(len(p)), g) - d          # m: the line itself inside the shape: confirmed by counting the walls crossed
        if m.any(): d[np.nonzero(m)[0][~inside(*k.vf, p[m])]] = 0
        m = d > .5
        for old in (True, False):
            x = m & (KEPT[n] == old)
            if x.any(): j = np.where(x, d, -1).argmax(); rows.append((float(d[j]), n, k.name, float(ds[x].sum()), xyz(p[j]), old))
rows.sort(reverse=True); group = {}
for d, n, w, l, at_, old in rows: g = next((c for a, b, c in WHY[:1] if re.search(a, n) and re.search(b, w, re.I)), None) or (STRETCH if old else next((c for a, b, c in WHY if re.search(a, n) and re.search(b, w, re.I)), 'NOT EXPLAINED')); group.setdefault(g, []).append([r1(d), n, w, r1(l, 0), at_])
out['overlaps over .5 mm: how far the vessel would have to move to be clear, vessel, what it presses into, over which length, where'] = {k: v for k, v in sorted(group.items(), key=lambda x: (x[0] != 'NOT EXPLAINED', -x[1][0][0]))}
gone = {}; MINE = {k[:-2] for k in np.load(f'{HERE}/reshaped.npz').files}
for key, (v, f) in moved(True).items():
    if key not in MINE or not len(f): continue
    x = np.vstack([v, v[f].mean(1)]); row = []
    for pid, m in PART.items():
        if (m['v'].max(0) + 3 < x.min(0)).any() or (m['v'].min(0) - 3 > x.max(0)).any(): continue
        i = ((x > m['v'].min(0) - 3) & (x < m['v'].max(0) + 3)).all(1); d = Shape(pid, np.array([[0] * 3] * 2), lambda: (m['v'], m['f']), pid)(x[i], 14.)[0]
        if d.min(initial=9) < .5: row.append([r1(d.min(), 2), pid, xyz(x[i][d.argmin()])])
    gone[NAMED.get(key) or key.split(':')[1]] = {'triangles': len(f), 'least distance to the new vessels, where under .5 (negative: inside)': sorted(row)}
out['nerves, nodes and small arteries moved out of the way (reshaped.npz)'] = gone
near_ = []
K = list(LINES)
for i, a in enumerate(K):
    A = LINES[a]; T = cKDTree(A['p'])
    for b in K[i + 1:]:
        B = LINES[b]; q, w = B['p'], B['r']
        if (q.min(0) - 9 > A['p'].max(0)).any() or (q.max(0) + 9 < A['p'].min(0)).any() or any(isinstance(X[e], tuple) and X[e][0] == 'butt' and X[e][1] == y for X, y in ((A, b), (B, a)) for e in ('start', 'end')): continue
        d, j = T.query(q); g = d - half(B, np.arange(len(q)), q - A['p'][j]) - half(A, j, q - A['p'][j]); m = np.ones(len(q), bool); joint = [X['p'][e] for X, Y in ((A, b), (B, a)) for e, k in ((0, 'start'), (-1, 'end')) if isinstance(X[k], tuple)]
        for c in joint: m &= np.linalg.norm(q - c, axis=1) > 14 if np.linalg.norm(q - c, axis=1).min() < 5 and cKDTree(A['p']).query(c)[0] < 5 else True
        if m.any() and g[m].min() < 0: k = np.nonzero(m)[0][g[m].argmin()]; near_.append([r1(-g[k], 2), a, b, xyz(q[k])])
out['new vessels pressing into one another away from their joins (the carotid artery runs inside the cavernous sinus, as in life)'] = sorted(near_, reverse=True)

# ---------------------------------------------------------------- where the free ends stop
tips = {}
for n, q in LINES.items():
    for e, end in (('start', 0), ('end', -1)):
        if q[e] != 'tip': continue
        x = q['p'][[end]]; c = sorted((float(k(x, 30.)[0][0]), k.name) for k in ALL + [k for k in S.shapes if k.kind == 'bone'] if ((k.box[0] < x[0] + 8) & (k.box[1] > x[0] - 8)).all())[:2]; tips[n] = [xyz(x[0]), r1(-S.skin(x)[0][0]), [[w, r1(d)] for d, w in c]]
out['free ends: place, depth under the skin, the two nearest shapes and the distance to them (negative: inside)'] = tips
json.dump(out, open(f'{HERE}/measure.json', 'w'), indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, 'item') else str(x))
if __name__ == '__main__': print(json.dumps({k: out[k] for k in ('file', 'lines', 'shape')}, indent=1, ensure_ascii=False, default=str)[:3500])
