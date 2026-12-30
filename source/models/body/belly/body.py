"""The body round this piece, in millimetres: parts as the map shows them today, exact distances to them, clean copies of their meshes."""
import json, os, struct, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
os.makedirs(HERE + '/tmp', exist_ok=True); os.environ.setdefault('NUMBA_CACHE_DIR', HERE + '/tmp/numba'); sys.dont_write_bytecode = True
sys.path += [ROOT + '/models/body/nerves', ROOT + '/tools']      # last, so that no build.py or check.py in there is ever taken for the one here
import numba as nb
import numpy as np
import body_now as now
import bp3d
import geom as G


def weld(v, f, e=.005):
    _, a, b = np.unique(np.round(v / e).astype(np.int64), axis=0, return_index=True, return_inverse=True); f = b.ravel()[f]; return v[a], f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]


def part(k): v, f = now.part(k); return weld(np.asarray(v, float) * 1000, np.asarray(f, np.int64))
def shape(k): v, f = now.shape(k); return weld(np.asarray(v, float) * 1000, np.asarray(f, np.int64))
def source(k): v, f = bp3d.arrays(k); return weld(np.asarray(v, float) * 1000, np.asarray(f, np.int64))


def field(v, f, step=1.5, box=None):
    """signed distance to a closed mesh, positive outside: F(points) gives (distance, direction away from it). box: (low, high) corners, for a large mesh of which only the part near them matters.
    The faces to look at are found by points spread evenly over all of them, as in models/body/pelvis-vessels/body.py (the scatter of geom.py gives a sliver one point only and errs beside it)"""
    if G.volume(v, f) < 0: f = f[:, ::-1]
    f = f[np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) > 2e-7]; T, N = v[f], G.pseudo_normals(v, f)
    if box is not None: k = ((T.max(1) > np.array(box[0]) - 20) & (T.min(1) < np.array(box[1]) + 20)).all(1); T, N = T[k], N[k]
    m = np.ceil(np.linalg.norm(T - np.roll(T, 1, 1), axis=2).max(1) / step).astype(int).clip(1); p, i = [], []
    for n in np.unique(m): b = np.array([(j + 1 / 3, k + 1 / 3, n - j - k - 2 / 3) for j in range(n) for k in range(n - j)]) / n; w = np.nonzero(m == n)[0]; p.append(np.einsum('kj,fjx->fkx', b, T[w]).reshape(-1, 3)); i.append(np.repeat(w, len(b)))
    F = G.Field.__new__(G.Field); F.names = ['']; F.load((np.vstack(p), np.concatenate(i), T, N, np.zeros(len(T), np.int32))); F.box = F.p.min(0), F.p.max(0); return F


class Several:
    """signed distance to the nearest of several shapes that may lie in one another"""
    def __init__(s, fields): s.fields = fields
    def __call__(s, p, reach=np.inf):
        p = np.atleast_2d(np.asarray(p, float)); best, dirs, who = np.full(len(p), 1e3), np.zeros((len(p), 3)), np.full(len(p), -1)
        for k, F in enumerate(s.fields): d, g = F(p, reach=reach); m = d < best; best[m], dirs[m], who[m] = d[m], g[m], k
        s.who = who; return best, dirs


def bowel(): return Several([field(*part('jejunum')), field(*part('ileum'))])


def read_glb(path):
    """{object: (points in mm, triangles)} of another piece"""
    raw = open(path, 'rb').read(); n = struct.unpack('<I', raw[12:16])[0]; j, data = json.loads(raw[20:20 + n]), raw[28 + n:]
    def array(i): a = j['accessors'][i]; w = j['bufferViews'][a['bufferView']]; t = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a['componentType']]; k = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[a['type']]; return np.frombuffer(data, t, a['count'] * k, w.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, k)
    up = lambda x: np.stack([x[:, 0], -x[:, 2], x[:, 1]], 1).astype(float) * 1000; return {q['name']: (up(array(m['attributes']['POSITION'])), array(m['indices']).reshape(-1, 3).astype(int)) for q in j['nodes'] if 'mesh' in q for m in [j['meshes'][q['mesh']]['primitives'][0]]}


@nb.njit(cache=True, parallel=True)
def _crossings(p, q, ep, a, b, c, tri, lo, hi, first, last):
    """edges that pass through a triangle of the same mesh with which they share no corner (as in models/body/joints-upper/check.py); only the triangles first to last are looked at, and of these only those whose box the edge's box meets"""
    out = np.zeros(len(p), np.int64)
    for i in nb.prange(len(p)):
        d = q[i] - p[i]; x0, x1, y0, y1, z0, z1 = min(p[i, 0], q[i, 0]), max(p[i, 0], q[i, 0]), min(p[i, 1], q[i, 1]), max(p[i, 1], q[i, 1]), min(p[i, 2], q[i, 2]), max(p[i, 2], q[i, 2])
        for t in range(first[i], last[i]):
            if lo[t, 0] > x1 or hi[t, 0] < x0 or lo[t, 1] > y1 or hi[t, 1] < y0 or lo[t, 2] > z1 or hi[t, 2] < z0: continue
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
    """the middles of all edges with which a mesh runs through itself"""
    e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); f = f[np.argsort(v[f][:, :, 0].min(1))]; t = v[f]; lo, hi = t.min(1), t.max(1); x = v[e][:, :, 0]
    n = _crossings(v[e[:, 0]], v[e[:, 1]], e, t[:, 0].copy(), t[:, 1].copy(), t[:, 2].copy(), f, lo, hi, np.searchsorted(lo[:, 0], x.min(1) - (hi - lo)[:, 0].max()), np.searchsorted(lo[:, 0], x.max(1), 'right')); return v[e[n > 0]].mean(1)
