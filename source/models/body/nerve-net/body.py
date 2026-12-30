"""This body as the net needs it: the outer face of the skin as a dense cloud of points with normals, the nerves (read fresh from
models/body/nerves at every build), distances to bone and skin on a grid, and the shapes of muscles, arteries and organs.
Everything in millimetres, body axes: +X the body's left, -Y front, +Z up. What is slow to measure is kept in cache/ and made again if it is missing."""
import glob, json, os, pickle, re, sys, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE))); CACHE = HERE + '/cache'
os.makedirs(CACHE, exist_ok=True); os.environ.setdefault('NUMBA_CACHE_DIR', CACHE + '/numba'); sys.dont_write_bytecode = True
sys.path[:] = [HERE] + [p for p in sys.path if p != HERE] + [ROOT + '/tools', ROOT + '/models/body', ROOT + '/models/body/nerves']
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402
from scipy.sparse import coo_matrix  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
import bp3d, geom, parts as body_parts  # noqa: E402

geom.HERE = CACHE                     # what geom.py keeps between runs goes there too, not into the nerves' own folder
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def kept(name, make):
    """the result of make(), a dict of arrays, from cache/ if it is there"""
    p = f'{CACHE}/{name}.npz'
    if not os.path.exists(p): np.savez_compressed(p + '.new.npz', **make()); os.replace(p + '.new.npz', p)
    with np.load(p) as z: return {k: z[k] for k in z.files}


def stamp(key, v, folder=''):
    """a name for the cache that changes with the shape v; what was kept for an older shape of the same name goes"""
    os.makedirs(f'{CACHE}/{folder}', exist_ok=True); new = f'{key}.{zlib.crc32(np.round(v, 1).astype(np.float32).tobytes()):08x}'
    for old in glob.glob(f'{CACHE}/{folder}{key}.????????.npz'):
        if os.path.basename(old) != new + '.npz': os.remove(old)
    return new


def verts(name):
    s = bp3d.find(name)
    if not s: raise KeyError(name)
    return bp3d.arrays(s)[0] * 1000


def shapes_of(pid, known={}):
    """the shapes that make up a part of the map"""
    if not known:                                                                                 # the list is slow to make: kept until parts.py changes
        f, age = CACHE + '/shapes.json', os.path.getmtime(ROOT + '/models/body/parts.py'); d = json.load(open(f)) if os.path.exists(f) else {}
        if d.get('age') != age: d = dict(age=age, shapes={k: [i for i, _ in p['shapes']] for k, p in body_parts.parts()[0].items()}); json.dump(d, open(f, 'w'))
        known.update(d['shapes'])
    return known[pid]


# ---------------------------------------------------------------- nerves
def tubes():
    """the 60 nerves as they are now: a list of dicts with id (part on the map), name, side, p (centre line) and r (half its width)"""
    out = []
    for t in pickle.load(open(ROOT + '/models/body/nerves/tmp/routes.pkl', 'rb'))['tubes']:
        side = t['side']; pid = t['part'] if t['part'] in ('spinal-cord', 'cauda-equina') else f"{side}-{t['part']}"
        name = re.sub(r' (left|right)\b', '', t['name'])
        out.append(dict(id=pid, part=t['part'], side=side, name=name, p=np.asarray(t['p'], float), r=np.sqrt(np.asarray(t['a'], float) * np.asarray(t['b'], float))))
    return out


# ---------------------------------------------------------------- distances on a grid
class Grid:
    """signed distance (mm, positive outside) to some closed shapes, on a grid of `step` mm, true within `band` mm of them; `shapes` may also be a
    function that makes the grid. each: every shape is measured by itself, for shapes that touch one another"""
    def __init__(s, name, shapes, step=2.0, band=14.0, each=False):
        def make():
            F = geom.Field(shapes, 1.5 if step > 1.5 else 1.0); one = [F.single(k) for k in range(len(F.names))]; far_from = lambda q, reach: geom.union(one, q, reach)[0] if each else F(q, reach=reach)[0]; lo = F.p.min(0) - band - 2 * step; n = np.ceil((F.p.max(0) + band + 2 * step - lo) / step).astype(int) + 1
            near = np.zeros(n, bool); i = np.unique(np.round((F.p - lo) / step).astype(int), axis=0); near[tuple(i.T)] = True
            from scipy.ndimage import distance_transform_edt
            d = distance_transform_edt(~near) * step; k = np.argwhere(d < band); val = np.full(n, 30000, np.int16)
            for a in range(0, len(k), 400000):
                q = k[a:a + 400000]; sd = far_from(q * step + lo, band + 6); val[tuple(q.T)] = np.round(np.clip(sd, -band, band) * 100)
            far = val == 30000                                                                        # beyond the band: inside or outside, by spreading from the band
            from scipy.ndimage import label
            lab, m = label(far); inner = np.zeros(m + 1, bool)
            for j in range(1, m + 1):
                w = np.argwhere(lab == j)[0] if (lab == j).sum() < 1e9 else None; q = w * step + lo; inner[j] = far_from(q[None], 99.)[0] < 0
            val[far & inner[lab]] = -int(band * 100); val[far & ~inner[lab]] = int(band * 100); return dict(val=val, lo=lo, step=np.array(step), band=np.array(band))
        z = kept(name, shapes if callable(shapes) else make); s.val, s.lo, s.step, s.band = z['val'], z['lo'], float(z['step']), float(z['band'])

    def __call__(s, p):
        """distance and the direction that leads away"""
        d, g = _sample(s.val, s.lo, s.step, np.atleast_2d(np.asarray(p, float)), int(s.band * 100)); return d / 100, unit(g)


@nb.njit(cache=True, parallel=True)
def _sample(val, lo, step, p, out):
    n = len(p); d = np.empty(n); g = np.zeros((n, 3)); a, b, c = val.shape
    for i in nb.prange(n):
        x, y, z = (p[i, 0] - lo[0]) / step, (p[i, 1] - lo[1]) / step, (p[i, 2] - lo[2]) / step
        if x < 0 or y < 0 or z < 0 or x >= a - 1 or y >= b - 1 or z >= c - 1: d[i] = out; continue
        u, v, w = int(x), int(y), int(z); x -= u; y -= v; z -= w
        q = np.empty((2, 2, 2))
        for l in range(2):
            for m in range(2):
                for o in range(2): q[l, m, o] = val[u + l, v + m, w + o]
        c00, c01, c10, c11 = q[0, 0, 0] * (1 - x) + q[1, 0, 0] * x, q[0, 0, 1] * (1 - x) + q[1, 0, 1] * x, q[0, 1, 0] * (1 - x) + q[1, 1, 0] * x, q[0, 1, 1] * (1 - x) + q[1, 1, 1] * x
        c0, c1 = c00 * (1 - y) + c10 * y, c01 * (1 - y) + c11 * y; d[i] = c0 * (1 - z) + c1 * z; g[i, 2] = c1 - c0; g[i, 1] = (c10 - c00) * (1 - z) + (c11 - c01) * z
        g[i, 0] = ((q[1, 0, 0] - q[0, 0, 0]) * (1 - y) + (q[1, 1, 0] - q[0, 1, 0]) * y) * (1 - z) + ((q[1, 0, 1] - q[0, 0, 1]) * (1 - y) + (q[1, 1, 1] - q[0, 1, 1]) * y) * z
    return d, g


def bones():
    """the bones, and the eyeballs with them: no thread runs through either"""
    return Grid('bone', geom.shapes(kinds=['bones'], exclude='artery|vein') + geom.shapes('^(manubrium|body of sternum|xiphoid process)$') + of('left-eye', 'right-eye'))


class Exact:
    """the true distance to the same shapes near them, each measured by itself: the grid is too coarse for thin plates of bone, and one bone may touch the next"""
    def __init__(s, grid): s.grid = grid; F = geom.Field(geom.shapes(kinds=['bones'], exclude='artery|vein') + geom.shapes('^(manubrium|body of sternum|xiphoid process)$') + of('left-eye', 'right-eye'), 1.2, name='bones-exact'); s.F = [F.single(k) for k in range(len(F.names))]
    def __call__(s, q, reach=3.): k = np.flatnonzero(s.grid(q)[0] < reach + 1); d, g = np.full(len(q), reach), np.zeros((len(q), 3)); d[k], g[k] = geom.union(s.F, q[k], reach)[:2]; return d, g


def hollow():
    """the organs with a space inside: threads lie on them, not in them"""
    return Grid('hollow-organs', of('heart', 'esophagus', 'stomach', 'duodenum', 'jejunum', 'ileum', 'appendix', 'ascending-colon', 'transverse-colon', 'descending-colon', 'rectum', 'bladder', 'gallbladder', 'trachea'), each=True)


def wide_vessels():
    """the blood vessels wide enough to hold a thread (half width over 1.8 mm), each by itself"""
    out = []
    for e in geom.shapes(kinds=['arteries', 'veins']):
        v, f = geom.mesh(e); ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2; n = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_counts=True)[1]
        if 2 * abs(geom.volume(v, f)) / ar > 1.8 and (n == 2).all(): out.append(geom.Field([e], 1.5))      # closed shapes only
    return out


def vessels():
    """nerves run beside blood vessels, not in them. Each is measured by itself, since they reach into one another: the kidney arteries begin inside the aorta"""
    def make():
        A, step, room = wide_vessels(), 2., 4.; lo = np.min([F.p.min(0) for F in A], 0) - 2 * room; val = np.full(np.ceil((np.max([F.p.max(0) for F in A], 0) + 2 * room - lo) / step).astype(int) + 1, int(room * 100), np.int16)
        for F in A:
            a, b = np.floor((F.p.min(0) - room - lo) / step).astype(int), np.ceil((F.p.max(0) + room - lo) / step).astype(int) + 1; box = tuple(map(slice, a, b)); q = np.stack(np.meshgrid(*map(np.arange, a, b), indexing='ij'), -1).reshape(-1, 3) * step + lo; d = F.tree.query(q, workers=-1)[0]; k = d < 13; d[k] = F(q[k])[0]
            val[box] = np.minimum(val[box], np.round(np.minimum(d, room) * 100).reshape(b - a))            # no vessel is wider than 24 mm: what lies farther from every wall is outside
        return dict(val=val, lo=lo, step=np.array(step), band=np.array(room))
    return Grid('vessels', make)


def of(*parts): i = {k for p in parts for k in shapes_of(p)}; return [e for e in bp3d.CATALOG if e['id'] in i]


# ---------------------------------------------------------------- skin
def normals(v, f):
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); n = np.stack([np.bincount(f.ravel(), np.repeat(c[:, k], 3), len(v)) for k in range(3)], 1); return unit(n)


def finer(v, n, f, most):
    """cut every edge longer than most(middle) in two; the new points lie on the curve that both normals ask for"""
    while True:
        e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); k, inv = np.unique(e[:, 0] * len(v) + e[:, 1], return_inverse=True); a, b = k // len(v), k % len(v)
        w = v[b] - v[a]; cut = np.linalg.norm(w, axis=1) > most((v[a] + v[b]) / 2)
        if not cut.any(): return v, n, f
        m = (v[a] + v[b]) / 2 - ((n[a] * w).sum(1, keepdims=True) * n[a] - (n[b] * w).sum(1, keepdims=True) * n[b]) / 8; at = np.full(len(k), -1); at[cut] = len(v) + np.arange(cut.sum())
        v, n = np.vstack([v, m[cut]]), np.vstack([n, unit(n[a[cut]] + n[b[cut]])]); x = at[inv.ravel().reshape(3, -1)].T; out = [f[(x < 0).all(1)]]            # new point on each side of each triangle, or -1
        for r in range(3):
            i, j, l = f[:, r], f[:, (r + 1) % 3], f[:, (r + 2) % 3]; p, q, s = x[:, r], x[:, (r + 1) % 3], x[:, (r + 2) % 3]
            o = (p >= 0) & (q < 0) & (s < 0); out += [np.stack([i[o], p[o], l[o]], 1), np.stack([p[o], j[o], l[o]], 1)]
            o = (p >= 0) & (q >= 0) & (s < 0); out += [np.stack([p[o], j[o], q[o]], 1), np.stack([i[o], p[o], q[o]], 1), np.stack([i[o], q[o], l[o]], 1)]
        o = (x >= 0).all(1); i, j, l = f[o].T; p, q, s = x[o].T; f = np.vstack(out + [np.stack([i, p, s], 1), np.stack([p, j, q], 1), np.stack([s, q, l], 1), np.stack([p, q, s], 1)])


def skin():
    """the outer face of the skin (the largest piece of the shape), with points about 3 mm apart, 1.7 mm on hands, feet and face"""
    def make():
        v, f = bp3d.arrays(['FJ2810']); v = v * 1000; e = np.vstack([f[:, :2], f[:, 1:]]); l = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v),) * 2), False)[1]
        f = f[l[f[:, 0]] == np.bincount(l).argmax()]; k = np.round(v / .02).astype(np.int64); _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); f = inv.ravel()[f]; v = v[first]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; use, f = np.unique(f, return_inverse=True); v, f = v[use], f.reshape(-1, 3)
        fine = lambda p: np.where((p[:, 2] < 25) | ((np.abs(p[:, 0]) > 195) & (p[:, 2] < 815)) | ((p[:, 2] > 1415) & (p[:, 1] < -95)), 2.4, 4.4)
        n = normals(v, f); v, n, f = finer(v, n, f, fine); n = normals(v, f)
        e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])                                          # even out the normals over the neighbours
        for _ in range(2): n = unit(n + np.stack([np.bincount(e[:, 0], n[e[:, 1], k], len(v)) for k in range(3)], 1) * .5)
        return dict(v=v.astype(np.float32), n=n.astype(np.float32), f=f.astype(np.int32))
    z = kept('skin', make); return z['v'].astype(float), z['n'].astype(float), z['f']


def areas(v, f):
    """the area (mm2) that belongs to every point"""
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 6; return np.bincount(f.ravel(), np.repeat(a, 3), len(v))


if __name__ == '__main__':
    import time
    t = time.time(); v, n, f = skin(); print('skin', len(v), len(f), 'area cm2', round(areas(v, f).sum() / 100), round(time.time() - t, 1), 's')
    t = time.time(); B = bones(); print('bone grid', B.val.shape, round(time.time() - t, 1), 's'); t = time.time(); d, g = B(v); print('skin to bone', np.percentile(d, [0, 1, 5, 25, 50]).round(2), round(time.time() - t, 2), 's')
