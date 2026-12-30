"""The body round the vessels that are mended (mm): every shape as the page shows it, snapshot now-2 with the pieces that were made beside this one laid over it, as distance fields;
and the tools to measure a vessel (middle line, true cross-sections) and to bend, lengthen or draw one."""
import json, os, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
os.environ['BODY_NOW'] = 'now-2'; os.environ.setdefault('NUMBA_CACHE_DIR', HERE + '/tmp/numba'); sys.dont_write_bytecode = True
sys.path += [ROOT + '/models/body/nerves', ROOT + '/models/body', ROOT + '/tools']      # last: no build.py or check.py in there may be taken for the one here
import numpy as np
import geom as G
import body_now as NOW
import bp3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
assert 'venous-sinuses' in NOW.PARTS
LATE = ('joints-lower', 'joints-upper', 'muscle-mends')                                 # made at the same time as this piece; the snapshot does not have them
VESSEL = ('artery', 'vein', 'portal')
A = lambda *p: np.array(p, float)
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
flip = lambda v: v * [-1, 1, 1]


def read_glb(path):
    raw = open(path, 'rb').read(); n = struct.unpack('<I', raw[12:16])[0]; j, data = json.loads(raw[20:20 + n]), raw[28 + n:]
    def array(i):
        a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; kind = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a['componentType']]; k = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[a['type']]
        return np.frombuffer(data, kind, a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    up = lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1).astype(float)
    return {q['name']: (up(array(m['attributes']['POSITION'])) * 1000, array(m['indices']).reshape(-1, 3).astype(int), q.get('extras', {})) for q in j['nodes'] if 'mesh' in q for m in [j['meshes'][q['mesh']]['primitives'][0]]}


def weld(v, f, e=.002):
    _, a, b = np.unique(np.round(v / e).astype(np.int64), axis=0, return_index=True, return_inverse=True); f = b.ravel()[f]; return v[a], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


def compact(v, f):
    u, f = np.unique(f, return_inverse=True); return v[u], f.reshape(-1, 3)


def source(key):
    """a shape as this piece finds it, in mm: as another piece has reshaped it, or as the source has it; the page's own small shift of the vein in the left groin is not in it"""
    if ':' in key:
        k = next(k for k in NOW.SHAPES if k.startswith(key + ':')); v, f = NOW.shape(k); return weld(v * 1000, f)
    held = held_by(key)
    if held: d = np.load(f'{ROOT}/models/body/{held}/reshaped.npz'); return weld(d[key + '|v'].astype(float) * 1000, d[key + '|f'].astype(int))
    v, f = bp3d.arrays(key); return weld(v * 1000, f)


_HELD = None
def held_by(key):
    global _HELD
    if _HELD is None:
        _HELD = {}
        for p in ('belly', 'head-vessels', 'pelvis-vessels', 'joints-lower', 'joints-upper', 'muscle-mends'):
            q = f'{ROOT}/models/body/{p}/reshaped.npz'
            if os.path.exists(q): _HELD.update({k.split('|')[0]: p for k in np.load(q).files})
    return _HELD.get(key)


class Shape:
    def __init__(s, key, part, kind, load, lo, hi): s.key, s.part, s.kind, s._load, s.lo, s.hi, s._vf = key, part, kind, load, lo, hi, None
    @property
    def vf(s):
        if s._vf is None: s._vf = weld(*s._load())
        return s._vf


def world(mine=True):
    """{key: Shape} of the whole body as shown; mine: with what this piece has made so far (tmp/reshaped/*.npz, tmp/new/*.npz) in place of the old"""
    out = {}
    for k, s in NOW.SHAPES.items():
        a, n = s['v']; v = np.asarray(NOW._V[a:a + n]); out[k] = Shape(k, s['part'], s['material'], lambda k=k: (lambda v, f: (v * 1000, f))(*NOW.shape(k)), v.min(0) * 1000., v.max(0) * 1000.)
    def put(key, part, kind, v, f): out[key] = Shape(key, part, kind, lambda: (v, f), v.min(0), v.max(0))
    for p in LATE:
        base = f'{ROOT}/models/body/{p}'; own = {x['id']: x for x in json.load(open(base + '/parts.json'))}; d = np.load(base + '/reshaped.npz')
        for q in own.values():
            for i in q.get('in_place_of') or []: out.pop(i, None)
        for key in sorted({k.split('|')[0] for k in d.files}):
            k = key if key in out else next((k for k in out if k.startswith(key + ':')), None)
            if k: put(k, out[k].part, out[k].kind, d[key + '|v'].astype(float) * 1000, d[key + '|f'].astype(int))
        for i, (n, (v, f, x)) in enumerate(read_glb(f'{base}/{p}.glb').items()): put(f'{p}:{n}', x.get('part', n), x.get('kind', ''), v, f)
    for k in [k for k in out if k in ('skin',) or out[k].part == 'skin']: SKIN.append(out.pop(k))
    return out
SKIN = []


_COVER = None
def cover():
    """the outer face of the skin: the shape is a shell 2 mm thick, whose two walls meet in sharp folds; cut there, the larger of its sheets is the outer one (as in head-vessels/body.py)"""
    global _COVER
    if _COVER is None:
        v, f = SKIN[0].vf; n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); ar = np.linalg.norm(n, axis=1) / 2; n /= 2 * ar[:, None] + 1e-12; e = np.sort(np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]), 1); t = np.tile(np.arange(len(f)), 3); o = np.lexsort((e[:, 1], e[:, 0])); e, t = e[o], t[o]
        same = (e[1:] == e[:-1]).all(1); a, b = t[:-1][same], t[1:][same]; k = (n[a] * n[b]).sum(1) > .8; l = connected_components(coo_matrix((np.ones(k.sum()), (a[k], b[k])), (len(f),) * 2), directed=False)[1]; _COVER = v, f[l == np.bincount(l, ar).argmax()]
    return _COVER


def field(v, f, lo, hi, step=1.5):
    """signed distance to a closed shape near a box (as in pelvis-vessels/body.py: the faces to look at are found by points spread evenly over all of them)"""
    if G.volume(v, f) < 0: f = f[:, ::-1]
    f = f[np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) > 2e-7]; T, N = v[f], G.pseudo_normals(v, f); k = ((T.max(1) > lo - 15) & (T.min(1) < hi + 15)).all(1)
    if not k.any(): return None
    T, N = T[k], N[k]; m = np.ceil(np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1) / step).astype(int).clip(1, 40); p, i = [], []
    for n in np.unique(m): b = np.array([(j + 1 / 3, k + 1 / 3, n - j - k - 2 / 3) for j in range(n) for k in range(n - j)]) / n; w = np.nonzero(m == n)[0]; p.append(np.einsum('kj,fjx->fkx', b, T[w]).reshape(-1, 3)); i.append(np.repeat(w, len(b)))
    F = G.Field.__new__(G.Field); F.names = ['']; F.load((np.vstack(p), np.concatenate(i), T, N, np.zeros(len(T), np.int32))); F.box = F.p.min(0), F.p.max(0); return F


class Room:
    """all shapes near a box, as fields. HARD: (room to keep in mm, how hard it is)"""
    HARD = {'bone': (.3, 18.), 'cartilage': (.3, 14.), 'tooth': (.3, 14.), 'artery': (.3, 9.), 'vein': (.3, 8.), 'portal': (.3, 8.), 'nerve': (.25, 7.), 'duct': (.2, 2.), 'muscle': (0., .6), 'tendon': (.1, 2.5), 'heart': (.1, 6.), 'lung': (.1, 5.), 'airway': (.3, 8.)}
    def __init__(s, W, lo, hi, skip=(), both=False):
        s.lo, s.hi = A(*lo), A(*hi); s.S = [k for k in W.values() if (k.lo < s.hi + 12).all() and (k.hi > s.lo - 12).all() and k.key not in skip and k.part not in skip]; s.F = {}
        s.skin = field(*cover(), s.lo, s.hi); M = A(-1, 1, 1); s.other = field(*cover(), np.minimum(s.lo * M, s.hi * M), np.maximum(s.lo * M, s.hi * M)) if both else None      # both: what is laid on the left is also used mirrored, so it must lie under the skin of both sides
        for k in s.S:
            f = field(*k.vf, s.lo, s.hi)
            if f is not None: s.F[k.key] = f
        s.S = [k for k in s.S if k.key in s.F]
    def dist(s, k, P, reach=14.):
        d, g = s.F[k.key](P, reach); w = np.nonzero(d < -.3)[0]
        if len(w):                                                                      # beside cracks and thin edges the nearest face can give the wrong side: rays decide
            v, f = k.vf; q = w[~G.inside(v, f, np.atleast_2d(P)[w])]; d[q], g[q] = -d[q], -g[q]
        return d, g
    def under(s, P):
        """how deep under the skin (outside: negative) and the way in"""
        if s.skin is None: return np.full(len(np.atleast_2d(P)), 60.), np.zeros((len(np.atleast_2d(P)), 3))      # no skin near this box
        d, g = s.skin(P, 60.)
        if s.other is not None: e, h = s.other(np.atleast_2d(P) * (-1, 1, 1), 60.); w = e > d; w &= np.abs(e) < 59.9; d = np.where(w, e, d); g = np.where(w[:, None], h * (-1, 1, 1), g)
        far = d > 59.9; return np.where(far, 60., -d), np.where(far[:, None], 0., -g)
    def touching(s, P, r, rules={}, extra=0.):
        out = []; P = np.atleast_2d(P); r = np.broadcast_to(r, (len(P),))
        for k in s.S:
            room, hard = s.HARD.get(k.kind, (0., 1.))
            for n, val in rules.items():
                if n in (k.key, k.part, k.kind): room, hard = val or (0, 0)
            if hard <= 0: continue
            i = np.nonzero(((P > s.F[k.key].box[0] - r[:, None] - 1) & (P < s.F[k.key].box[1] + r[:, None] + 1)).all(1))[0]
            if not len(i): continue
            d, g = s.dist(k, P[i]); x = r[i] + room - d; m = x > extra
            if m.any(): out.append((i[m], x[m], g[m], np.full(m.sum(), hard), k))
        return out
    def course(s, T, r, stiff=6., hold=(), rules={}, cover=1.2, turns=16):
        """lays a springy line along the route T (a dense row of points), half-width r, clear of what lies round it. rules: {key, part or kind: None (ignore) or (room, hardness)}; cover: least skin over it"""
        r = np.broadcast_to(r, (len(T),)).astype(float)
        def near(P):
            C = [c[:4] for c in s.touching(P, r, rules)]
            d, g = s.under(P); x = r + cover - d; m = x > 0
            if m.any(): C.append((np.nonzero(m)[0], x[m], g[m], np.full(m.sum(), 14.)))
            return tuple(np.concatenate([c[j] for c in C]) for j in range(4)) if C else (np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0))
        return G.settle(T, stiff, near, hold, turns)
    def report(s, name, P, r, least=.5, rules={}, n=9):
        rows = {}
        for i, x, g, h, k in s.touching(P, r, {**{q: (0, 1) for q in s.HARD}, **rules}): rows[k.key + ' ' + k.part] = (round(float(x.max()), 1), P[i[x.argmax()]].round(0).astype(int).tolist(), len(i))
        d = s.under(P)[0] - r; z = [(k, w) for k, w in sorted(rows.items(), key=lambda q: -q[1][0]) if w[0] >= least]
        print(f'{name}: {G.arc(P)[-1]:.0f} mm, r {np.max(r):.2f}..{np.min(r):.2f}, skin over it {d.min():.1f} |', '; '.join(f'{k} {w[0]} @{w[1]} x{w[2]}' for k, w in z[:n]))


# ---------------------------------------------------------------- measuring a vessel
def cuts(v, f, o, t):
    """closed loops in which the plane through o square to t cuts a mesh: list of (area, middle, ordered points)"""
    s = (v - o) @ t; s = np.where(np.abs(s) < 1e-9, 1e-9, s); F = f[(s[f].min(1) < 0) & (s[f].max(1) > 0)]; near, at = {}, {}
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


def follow(v, f, p, t, step=1., most=900, stop=None):
    """walks along a tube from p towards t: middles of its true cross-sections and the half-width of the circle with the same area"""
    P, R = [], []; p, t = np.array(p, float), unit(np.array(t, float))
    for _ in range(most):
        for turn in range(4):
            L = cuts(v, f, p, t)
            if not L: return np.array(P), np.array(R)
            L = min(L, key=lambda o: np.linalg.norm(o[1] - p)); p = L[1]
            if turn == 1 and len(P) > 1 and np.linalg.norm(p - P[-1]) > 1e-6: t = unit(t + unit(p - P[-1]))
        if P and np.linalg.norm(p - P[-1]) < .2 * step: break
        P.append(p); R.append((L[0] / np.pi) ** .5); p = p + t * step
        if stop is not None and np.linalg.norm(P[-1] - stop) < step: break
    return np.array(P), np.array(R)


def middle(v, f, a, b, step=1.):
    """centre line of a tube between the places nearest to a and b, set on its true cross-sections, and its half-widths"""
    P = G.centre_line((v, f), A(*a), A(*b), step=step); P = G.resample(P, step)
    for it in range(2):
        t = G.tangent(G.soften(P, 4)); Q, R = P.copy(), np.zeros(len(P))
        for i in range(len(P)):
            L = cuts(v, f, P[i], t[i])
            if L:
                c = min(L, key=lambda c: np.linalg.norm(c[1] - P[i]))
                if np.linalg.norm(c[1] - P[i]) < 5: Q[i], R[i] = c[1], (c[0] / np.pi) ** .5
        P = G.soften(Q, 1)
    ok = R > 0; return P, np.interp(np.arange(len(P)), np.nonzero(ok)[0], R[ok])


def bodies(v, f):
    """number of the separate body of each point"""
    return connected_components(coo_matrix((np.ones(len(f) * 2), (f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())), (len(v),) * 2), directed=False)[1]


# ---------------------------------------------------------------- bending, lengthening and drawing
def frames(P, first=None):
    """square to the line, carried along without twist"""
    t = G.tangent(P); N = np.zeros_like(P); x = np.eye(3)[np.abs(t[0]).argmin()] if first is None else first; N[0] = unit(x - (x @ t[0]) * t[0])
    for i in range(1, len(P)): x = N[i - 1] - (N[i - 1] @ t[i]) * t[i]; N[i] = unit(x)
    return t, N, np.cross(t, N)


def carried(x, P, Q, scale=None):
    """points x that belong to the line P (each to its nearest place on it) taken along when P is bent into Q (same number of places): shifted and turned with the line. scale: widening square to the line at each place"""
    d = np.diff(P, axis=0); L2 = np.maximum((d ** 2).sum(1), 1e-12); tr = cKDTree(P); _, k = tr.query(x, k=min(4, len(P))); best = np.full(len(x), 1e9); seg, u = np.zeros(len(x), int), np.zeros(len(x))
    for c in k.T:
        for o in (-1, 0):
            j = np.clip(c + o, 0, len(P) - 2); w = np.clip(((x - P[j]) * d[j]).sum(1) / L2[j], 0, 1); e = np.linalg.norm(x - P[j] - d[j] * w[:, None], axis=1); m = e < best - 1e-9; best[m], seg[m], u[m] = e[m], j[m], w[m]
    a, b = G.tangent(P), G.tangent(Q); I = lambda y: y[seg] * (1 - u[:, None]) + y[seg + 1] * u[:, None]; o = x - I(P); a, b = unit(I(a)), unit(I(b)); q = I(Q)
    ax = np.cross(a, b); c = (a * b).sum(1, keepdims=True); o2 = o + np.cross(ax, o) + np.cross(ax, np.cross(ax, o)) / (1 + c)
    if scale is not None: z = (o2 * b).sum(1, keepdims=True) * b; o2 = z + (o2 - z) * I(np.asarray(scale, float)[:, None])
    return q + o2, seg + u


def tube(P, r, n=8, at=None, start='round', end='round', first=None):
    """closed tube round a line; its many-sided sections have the area of the round ones. at: places of the sections (indices into P); start, end: 'round' (a rounded end) or 'flat' (a lid)"""
    P = np.asarray(P, float); r = np.broadcast_to(r, (len(P),)).astype(float); t, N, B = frames(P, first); at = np.arange(len(P)) if at is None else np.asarray(at, float); I = lambda y: np.stack([np.interp(at, np.arange(len(P)), y[:, k]) for k in range(3)], 1)
    C, N, t, R = I(P), I(N), unit(I(t)), np.interp(at, np.arange(len(P)), r); N = unit(N - (N * t).sum(1, keepdims=True) * t); B = np.cross(t, N); k = (2 * np.pi / n / np.sin(2 * np.pi / n)) ** .5; ph = np.arange(n) * 2 * np.pi / n
    rings = [(C[i], N[i], B[i], R[i]) for i in range(len(C))]
    if start == 'round': rings = [(C[0] - t[0] * R[0] * .85, N[0], B[0], R[0] * .5)] + rings
    if end == 'round': rings = rings + [(C[-1] + t[-1] * R[-1] * .85, N[-1], B[-1], R[-1] * .5)]
    V = np.vstack([c + k * w * (np.cos(ph)[:, None] * a + np.sin(ph)[:, None] * b) for c, a, b, w in rings]); m = len(rings); j = np.arange(n); j1 = (j + 1) % n
    F = np.vstack([np.vstack([np.stack([q + j, q + j1, q + n + j1], 1), np.stack([q + j, q + n + j1, q + n + j], 1)]) for q in np.arange(m - 1) * n]); e = [C[0] - t[0] * R[0] * (1. if start == 'round' else 0), C[-1] + t[-1] * R[-1] * (1. if end == 'round' else 0)]
    V = np.vstack([V, e]); F = np.vstack([F, np.stack([np.full(n, m * n), j1, j], 1), np.stack([np.full(n, m * n + 1), (m - 1) * n + j, (m - 1) * n + j1], 1)]); return V, F


def lengthened(v, f, o, t, way, r, n_blend=4, end='round', sides=12, ref=None):
    """cuts the tube v, f with the plane through o square to t, throws away the piece of that end beyond it and runs on from the cut edge along `way` (points from o on) with the half-widths r, in one skin with the old.
    The cut edge's own shape passes into a round one over the first n_blend sections. ref: a direction in space from which the corners of every section are counted, so that two tubes on one line have the same corners"""
    t = unit(np.asarray(t, float)); s = (v - o) @ t; s = np.where(np.abs(s) < 1e-4, 1e-4, s); lab = None; F = f; cross = (s[F].min(1) < 0) & (s[F].max(1) > 0)
    # the loop nearest to o; what hangs beyond it goes
    L = min(cuts(v, f, o, t), key=lambda c: np.linalg.norm(c[1] - o)); R0 = np.linalg.norm(L[2] - L[1], axis=1).max() * 1.6; hot = cross & (np.linalg.norm(v[F].mean(1) - L[1], axis=1) < R0 + 2)
    keepv = s < 0; g = F[(s[F].min(1) > 0)]; comp = connected_components(coo_matrix((np.ones(len(g) * 2), (g[:, [0, 1]].ravel(), g[:, [1, 2]].ravel())), (len(v),) * 2), directed=False)[1]; touched = np.unique(F[hot]); beyond = np.isin(comp, np.unique(comp[touched[s[touched] > 0]])) & (s > 0)
    new, V, out = {}, list(v), []; tris = []
    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in new: new[k] = len(V); V.append(v[a] + (v[b] - v[a]) * (s[a] / (s[a] - s[b])))
        return new[k]
    follow_ = {}
    for a in F:
        far = beyond[a]
        if not far.any(): tris.append(tuple(a)); continue
        if far.all(): continue
        k = int(np.nonzero(far)[0][0]) if far.sum() == 1 else int(np.nonzero(~far)[0][0]); x, y, z = a[k], a[(k + 1) % 3], a[(k + 2) % 3]; p, q = cut(x, y), cut(x, z)
        if far.sum() == 1: tris += [(p, y, z), (p, z, q)]; follow_[q] = p                 # border runs q -> p in the face, so p -> q in the next piece
        else: tris.append((x, p, q)); follow_[p] = q
    ring = [next(iter(follow_))]
    while True:
        x = follow_[ring[-1]]
        if x == ring[0]: break
        ring.append(x)
    assert len(ring) == len(follow_), (len(ring), len(follow_)); ring = ring[::-1]; V = np.array(V); E = V[ring]; n = len(ring)      # ring now runs the way in which the new piece's faces use it
    P = np.asarray(way, float); r = np.broadcast_to(r, (len(P),)).astype(float); T, N, B = frames(P); c = L[1]; e = E - c; ang = np.unwrap(np.arctan2(e @ B[0], e @ N[0])); sgn = np.sign(ang[-1] - ang[0]); rad = np.hypot(e @ B[0], e @ N[0]); 
    # from the cut edge with its many points to rings of m points: the new ring's corners follow the edge's own outline, which passes into a circle
    m = min(sides, n); eve = np.sort(ang) if sgn > 0 else np.sort(ang)[::-1]; kk = (2 * np.pi / m / np.sin(2 * np.pi / m)) ** .5; step = 2 * np.pi / m; phase = np.zeros(len(P)) if ref is None else np.unwrap(np.arctan2(B @ ref, N @ ref)); first = 0. if ref is None else (phase[1] - ang[0] + step / 2) % step - step / 2; even = ang[0] + first + sgn * np.arange(m) * step; o = np.argsort(np.mod(ang, 2 * np.pi)); outline = np.interp(np.mod(even, 2 * np.pi), np.r_[np.mod(ang, 2 * np.pi)[o] - 2 * np.pi, np.mod(ang, 2 * np.pi)[o], np.mod(ang, 2 * np.pi)[o] + 2 * np.pi], np.tile(rad[o], 3))
    count = len(V); more, rows = [], []
    for i in range(1, len(P)):
        w = ease(i, 0, n_blend); q = outline * (r[i] / max(r[0], 1e-6)) * (1 - w) * (1 + (kk - 1) * min(1, i)) + r[i] * kk * w; turn = even + phase[i] - phase[1]; more.append(P[i] + q[:, None] * (np.cos(turn)[:, None] * N[i] + np.sin(turn)[:, None] * B[i])); rows.append(np.arange(count, count + m)); count += m
    if end == 'round': more.append(P[-1] + T[-1] * r[-1] * .85 + .5 * r[-1] * kk * (np.cos(turn)[:, None] * N[-1] + np.sin(turn)[:, None] * B[-1])); rows.append(np.arange(count, count + m)); count += m
    more.append((P[-1] + T[-1] * r[-1] * (1 if end == 'round' else 0))[None]); j = np.arange(m); j1 = (j + 1) % m; new_f = []
    # zip between the edge (n) and the first ring (m): both run the same way round from the same angle
    i, k = 0, 0; ua, ub = np.r_[ang - ang[0], sgn * 2 * np.pi] * sgn, (np.r_[even, even[0] + sgn * 2 * np.pi] - ang[0]) * sgn; zipped = []
    while i < n or k < m:
        if k >= m or (i < n and (ua[i + 1] + ua[i]) <= (ub[min(k + 1, m)] + ub[k])): zipped.append((ring[i], ring[(i + 1) % n], rows[0][k % m])); i += 1
        else: zipped.append((ring[i % n], rows[0][(k + 1) % m], rows[0][k])); k += 1
    new_f.append(np.array(zipped))
    for a, b in zip(rows[:-1], rows[1:]): new_f += [np.stack([a[j], a[j1], b[j1]], 1), np.stack([a[j], b[j1], b[j]], 1)]
    new_f.append(np.stack([rows[-1][j], rows[-1][j1], np.full(m, count)], 1)); V = np.vstack([V] + more); return compact(V, np.vstack([np.array(tris)] + new_f))


def sound(v, f):
    """what is wrong with a mesh: open edges, faces without area, volume"""
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); c = np.unique(e, axis=0, return_counts=True)[1]; h = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); twice = len(h) - len(np.unique(h, axis=0)); a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    return dict(open=int((c != 2).sum()), turned=int(twice), flat=int((a < 1e-6).sum()), volume=round(G.volume(v, f), 1), bodies=len(np.unique(bodies(v, f)[f])))


def keep(kind, name, **arrays): os.makedirs(f'{HERE}/tmp/{kind}', exist_ok=True); np.savez_compressed(f'{HERE}/tmp/{kind}/{name}.npz', **arrays)
