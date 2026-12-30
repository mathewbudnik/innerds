"""The body round the pelvis (mm): every shape of the source and of the pieces modelled before that a vessel can meet, as distance fields, and lines measured on it."""
import json, os, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
os.makedirs(HERE + '/tmp', exist_ok=True); os.environ.setdefault('NUMBA_CACHE_DIR', HERE + '/tmp/numba'); sys.dont_write_bytecode = True
sys.path += [ROOT + '/models/body/nerves', ROOT + '/models/body', ROOT + '/tools']      # last, so that no build.py or check.py in there is ever taken for the one here
import numpy as np
import geom as G
import parts as PARTS

LO, HI = (-170, -200, 690), (170, 40, 1000)
OUT = ('Skin', 'Pubic hair', 'Left external oblique', 'Right external oblique')      # wrap round everything; the second pair is not shown on the page
# shapes of the source that this piece stands for
REPLACED = {'left-iliac-arteries': ['FJ3464', 'FJ3466', 'FJ3468'], 'right-iliac-arteries': ['FJ3565', 'FJ3567', 'FJ3569'], 'left-femoral-artery': ['FJ2078'], 'right-femoral-artery': ['FJ2158'], 'aorta': [], 'small-aorta-branches': []}
ENTRY = {e['id']: e for e in G.bp3d.CATALOG}
LATE = ('joints-lower', 'joints-upper', 'muscle-mends', 'belly')      # pieces made at the same time as this one, which change shapes of the source too


def read_glb(path):
    raw = open(path, 'rb').read(); n = struct.unpack('<I', raw[12:16])[0]; j, data = json.loads(raw[20:20 + n]), raw[28 + n:]
    def array(i):
        a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; kind = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a['componentType']]; k = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[a['type']]
        return np.frombuffer(data, kind, a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    up = lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1).astype(float)
    return {q['name']: (up(array(m['attributes']['POSITION'])) * 1000, array(m['indices']).reshape(-1, 3).astype(int), q.get('extras', {})) for q in j['nodes'] if 'mesh' in q for m in [j['meshes'][q['mesh']]['primitives'][0]]}


def weld(v, f, e=.01):
    _, a, b = np.unique(np.round(v / e).astype(np.int64), axis=0, return_index=True, return_inverse=True); f = b.ravel()[f]; return v[a], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


class Shape:
    def __init__(s, key, v, f, kind, name, part): s.key, s.v, s.f, s.kind, s.name, s.part = key, v, f, kind, name, part; s.lo, s.hi = v.min(0), v.max(0); s._F = None
    @property
    def F(s):
        if s._F is None:
            s._F = F = field(s.v, s.f)
            if (np.unique(np.sort(np.vstack([s.f[:, [0, 1]], s.f[:, [1, 2]], s.f[:, [2, 0]]]), 1), axis=0, return_counts=True)[1] != 2).any():
                def sure(p, reach=np.inf):
                    """some shapes of the source, such as the bands of the colon, have a crack, and beside it the nearest face does not tell inside from outside"""
                    d, g = F(p, reach=reach)
                    for i in np.nonzero(d < 0)[0]:
                        if not round(winding(s.v, s.f, np.atleast_2d(p)[i])): d[i], g[i] = -d[i], -g[i]
                    return d, g
                s._F = sure
        return s._F


def winding(v, f, q):
    """how often a shape goes round a place: 0 outside it"""
    a, b, c = (v[f[:, k]] - q for k in range(3)); x, y, z = (np.linalg.norm(o, axis=1) for o in (a, b, c)); return float(np.arctan2((a * np.cross(b, c)).sum(1), x * y * z + (a * b).sum(1) * z + (b * c).sum(1) * x + (c * a).sum(1) * y).sum() / 2 / np.pi)


def field(v, f, step=1.5):
    """signed distance to a closed shape, within the region. The faces to look at are found by points spread evenly over all of them (geom.py's own scatter gives a sliver one point only and errs there by up to .5 mm)"""
    if G.volume(v, f) < 0: f = f[:, ::-1]
    f = f[np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) > 2e-7]; T, N = v[f], G.pseudo_normals(v, f); k = ((T.max(1) > np.array(LO) - 20) & (T.min(1) < np.array(HI) + 20)).all(1); T, N = (T[k], N[k]) if k.any() else (T, N)
    m = np.ceil(np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1) / step).astype(int).clip(1); p, i = [], []
    for n in np.unique(m): b = np.array([(j + 1 / 3, k + 1 / 3, n - j - k - 2 / 3) for j in range(n) for k in range(n - j)]) / n; w = np.nonzero(m == n)[0]; p.append(np.einsum('kj,fjx->fkx', b, T[w]).reshape(-1, 3)); i.append(np.repeat(w, len(b)))
    F = G.Field.__new__(G.Field); F.names = ['']; F.load((np.vstack(p), np.concatenate(i), T, N, np.zeros(len(T), np.int32))); F.box = F.p.min(0), F.p.max(0); return F


def as_shown(sid, v, back=1):
    """the page moves the lower end of the left external iliac vein up to 5 mm back (models/body/prepare.py); back=-1 undoes it"""
    if sid != 'FJ3484': return v
    t = np.clip((832 - v[:, 2]) / 25, 0, 1); return v + np.outer(back * 5 * t * t * (3 - 2 * t), (0, 1, 0))


def shapes(replaced=False, source=False, late=False):
    """{key: Shape} for everything near the pelvis that the page draws, as it draws it: with what mends.py has reshaped, or (source) without; the source's stretches that this piece replaces only if asked for;
    late: with all that the pieces in LATE bring, reshape and take out as well (for check.py; the vessels are laid without them)"""
    gone = {i for k in REPLACED.values() for i in k}; out = {}; path = HERE + '/reshaped.npz'; mended = {} if source or not os.path.exists(path) else dict(np.load(path)); taken = set()
    for n in LATE if late else ():
        taken |= {i for p in json.load(open(f'{ROOT}/models/body/{n}/parts.json')) for i in p.get('in_place_of') or []}; path = f'{ROOT}/models/body/{n}/reshaped.npz'; mended.update(np.load(path) if os.path.exists(path) else {})
    have = {k.split('|')[0] for k in mended}
    for e in G.bp3d.CATALOG:
        b = e['bounds']
        if not e['name'] or e['name'] in OUT or e['id'] in PARTS.DOUBLE or (e['id'] in gone and not replaced) or e['id'] in taken or not all(b[1][k] > LO[k] and b[0][k] < HI[k] for k in range(3)): continue
        a = PARTS.assign(e)
        if a: v, f = weld(mended[e['id'] + '|v'] * 1000, mended[e['id'] + '|f'], .002) if e['id'] in have else G.mesh(e); out[e['id']] = Shape(e['id'], as_shown(e['id'], v), f, a[3] if a[0] else 'none', e['name'], a[0] or 'left out')
    for folder in ('nerves', 'nerve-net', 'organs', 'muscles', 'joints-lower') + (LATE[1:] if late else ()):
        for n, (v, f, x) in read_glb(f'{ROOT}/models/body/{folder}/{folder}.glb').items():
            if f'{folder}:{n}' in have: v, f = mended[f'{folder}:{n}|v'] * 1000, mended[f'{folder}:{n}|f']
            if (v.max(0) > LO).all() and (v.min(0) < HI).all(): v, f = weld(v, f); out[f'{folder}:{n}'] = Shape(f'{folder}:{n}', v, f, x.get('kind'), n, x.get('part', n))
    return out


def loops(v, f, p, t):
    """closed cuts of a mesh by the plane through p square to t: list of (area, middle, points), largest first"""
    s = (v - p) @ t; s = np.where(np.abs(s) < 1e-9, 1e-9, s); F = f[(s[f].min(1) < 0) & (s[f].max(1) > 0)]; near, at = {}, {}
    for a in F:
        q = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            x, y = sorted((int(a[i]), int(a[j])))
            if s[x] * s[y] < 0: q.append((x, y)); at[x, y] = v[x] + (v[y] - v[x]) * s[x] / (s[x] - s[y])
        near.setdefault(q[0], []).append(q[1]); near.setdefault(q[1], []).append(q[0])
    seen, out = set(), []
    for k in near:
        if k in seen: continue
        L = [k]; seen.add(k)
        while True:
            m = [x for x in near[L[-1]] if x not in seen]
            if not m: break
            L.append(m[0]); seen.add(m[0])
        P = np.array([at[x] for x in L]); Q = np.roll(P, -1, 0); c = P.mean(0); a = (np.cross(P - c, Q - c) @ t) / 2; out.append((abs(a.sum()), ((P + Q + c) / 3 * a[:, None]).sum(0) / a.sum() if abs(a.sum()) > 1e-9 else c, P))
    return sorted(out, key=lambda o: -o[0])


def follow(v, f, p, t, step=1., most=400):
    """walks along a tubular shape from p towards t: middles of its true cross-sections and the half-width of the circle with the same area"""
    P, R = [], []; p, t = np.array(p, float), np.array(t, float) / np.linalg.norm(t)
    for _ in range(most):
        for turn in range(4):
            L = loops(v, f, p, t)
            if not L: return np.array(P), np.array(R)
            L = min(L, key=lambda o: np.linalg.norm(o[1] - p)); p = L[1]
            if turn == 2 and P and np.linalg.norm(p - P[-1]) > 1e-6: d = (p - P[-1]) / np.linalg.norm(p - P[-1]); t = t + d; t /= np.linalg.norm(t)
        P.append(p); R.append((L[0] / np.pi) ** .5); p = p + t * step
    return np.array(P), np.array(R)
