"""What the steps of the muscle share: a store for shapes, smooth functions, noise, small solids. Lengths in mm, body axes (+x inner side, -y front, +z up)."""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
TMP = f'{HERE}/tmp'
sys.path[:0] = [f'{ROOT}/tools', os.path.dirname(HERE)]
from shapes import along, grid, join, normals, smooth_path, solid, tube, unit  # noqa: E402,F401

ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
mix = lambda a, b, t: a + (b - a) * t
run = lambda p: np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def noise(p, over, seed=0):
    """Smooth noise in space (any number of axes up to 3), about -1 to 1, wandering over so many mm."""
    p = np.asarray(p, float)
    if p.shape[-1] < 3:
        p = np.concatenate([p, np.zeros(p.shape[:-1] + (3 - p.shape[-1],))], -1)
    rng = np.random.default_rng(seed)
    table = rng.uniform(-1, 1, 4096)
    q = p @ np.linalg.qr(rng.normal(size=(3, 3)))[0] / over + 100
    i = np.floor(q).astype(np.int64)
    t = q - i
    t = t * t * t * (t * (t * 6 - 15) + 10)
    out = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = np.abs(1 - a - t[..., 0]) * np.abs(1 - b - t[..., 1]) * np.abs(1 - c - t[..., 2])
                out = out + w * table[((i[..., 0] + a) * 73 + (i[..., 1] + b) * 1181 + (i[..., 2] + c) * 2459) & 4095]
    return out * 1.6


def smoothed(a, s, axis=0, wrap=False):
    """A row of numbers or points evened out over s places (Gaussian)."""
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(a, s, axis=axis, mode='wrap' if wrap else 'nearest') if s > 0 else a


class Store:
    """Shapes on their way to parts.py: points in mm, triangles, and what goes with every point. `thin`: how far (mm) thinning may move the surface."""

    def __init__(self):
        self.shapes = []

    def add(self, part, group, tissue, v, f, second=None, fibre=None, uv=None, normal=None, thin=0, bend=.3, tint=.15):
        v, f = np.asarray(v, float), np.asarray(f, np.int64)
        assert len(f) and f.max() < len(v) and np.isfinite(v).all(), part

        def of(a):                                                          # one value for all, or one for every point
            a = None if a is None else np.asarray(a, float)
            return a if a is None or len(np.atleast_1d(a)) == len(v) else np.broadcast_to(a, (len(v),) + a.shape).copy()
        self.shapes.append(dict(part=part, group=group, tissue=tissue, v=v, f=f, second=of(second), fibre=of(fibre), uv=of(uv), normal=of(normal), thin=(thin, bend, tint)))

    def thinned(self):
        """Fewer triangles where the shape allows it (thin.mjs); open edges stay as they are, so that pieces cut from one surface still fit."""
        jobs = [(i, s) for i, s in enumerate(self.shapes) if s['thin'][0]]
        for i, s in jobs:
            n = normals(s['v'], s['f']) if s['normal'] is None else s['normal']
            for end, a, kind in (('v', s['v'], np.float32), ('n', np.c_[n, np.zeros(len(n)) if s['second'] is None else s['second']], np.float32), ('f', s['f'], np.uint32)):
                np.ascontiguousarray(a, kind).tofile(f'{TMP}/{i}.{end}.bin')
        json.dump([[f'{TMP}/{i}', *map(float, s['thin'])] for i, s in jobs], open(f'{TMP}/jobs.json', 'w'))
        subprocess.run(['node', f'{HERE}/thin.mjs', f'{TMP}/jobs.json'], check=True)
        for i, s in jobs:
            f = np.fromfile(f'{TMP}/{i}.out.bin', np.uint32).reshape(-1, 3).astype(np.int64)
            if s['normal'] is None:
                s['normal'] = normals(s['v'], s['f'])                       # the light still falls as on the fine shape
            keep, back = np.unique(f, return_inverse=True)
            s['f'] = back.reshape(-1, 3)
            for k in ('v', 'second', 'fibre', 'uv', 'normal'):
                s[k] = None if s[k] is None else s[k][keep]
            for end in ('v', 'n', 'f', 'out'):
                os.remove(f'{TMP}/{i}.{end}.bin')

    def save(self, name):
        os.makedirs(TMP, exist_ok=True)
        self.thinned()
        arrays, meta = {}, []
        for i, s in enumerate(self.shapes):
            meta.append({k: s[k] for k in ('part', 'group', 'tissue')})
            for k in ('v', 'f', 'second', 'fibre', 'uv', 'normal'):
                if s[k] is not None:
                    arrays[f'{i}|{k}'] = np.asarray(s[k], np.int32 if k == 'f' else np.float32)
        np.savez(f'{TMP}/{name}.npz', **arrays)
        json.dump(meta, open(f'{TMP}/{name}.json', 'w'))
        count = {}
        for s in self.shapes:
            count[s['part']] = count.get(s['part'], 0) + len(s['f'])
        print(f'{name}: {sum(count.values())} triangles;', ', '.join(f'{k} {n}' for k, n in sorted(count.items(), key=lambda x: -x[1])))


def clay(shapes, path, tints=None):
    """The same shapes as tools/desk/solid.py wants them, joined by part, for a quick look without colors."""
    by = {}
    for s in shapes:
        by.setdefault(s['part'], []).append((s['v'] / 1000, s['f']))
    np.savez(path, **{f'{k}|{x}': a for k, l in by.items() for x, a in zip('vf', join(*l))})
    return list(by)


def rings(p, wrap=True, flip=False):
    """Triangles of a grid of rings [row, column], every other square cut the other way, so that the shade does not look combed."""
    rows, cols = p.shape[:2]
    i = np.arange(rows * cols).reshape(rows, cols)
    j = np.roll(i, -1, 1) if wrap else i[:, 1:]
    i = i if wrap else i[:, :-1]
    a, b, c, d = i[:-1], j[:-1], j[1:], i[1:]
    odd = (np.add.outer(np.arange(a.shape[0]), np.arange(a.shape[1])) % 2).astype(bool)
    f = np.concatenate([np.stack([a, b, c], -1)[~odd], np.stack([a, c, d], -1)[~odd], np.stack([a, b, d], -1)[odd], np.stack([b, c, d], -1)[odd]])
    return f[:, ::-1] if flip else f


def turned(v, axis, degrees, hinge):
    """Points swung about a line through `hinge`."""
    a, k = np.radians(degrees), unit(np.asarray(axis, float))
    d = np.asarray(v, float) - hinge
    return hinge + d * np.cos(a) + np.cross(k, d) * np.sin(a) + k * (d @ k)[..., None] * (1 - np.cos(a))


def ear(p):
    """Triangles of a simple polygon (points in a plane, counterclockwise), by cutting off ears."""
    left, out = list(range(len(p))), []
    cross = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    while len(left) > 3:
        best = None
        for k in range(len(left)):
            a, b, c = p[left[k - 1]], p[left[k]], p[left[(k + 1) % len(left)]]
            if cross(a, b, c) <= 1e-12:
                continue
            others = p[[q for q in left if q not in (left[k - 1], left[k], left[(k + 1) % len(left)])]]
            inside = np.ones(len(others), bool)
            for u, w in ((a, b), (b, c), (c, a)):
                inside &= (w[0] - u[0]) * (others[:, 1] - u[1]) - (w[1] - u[1]) * (others[:, 0] - u[0]) >= -1e-12
            if inside.any():
                continue
            round_ = min(np.linalg.norm(a - b), np.linalg.norm(b - c)) / max(np.linalg.norm(a - c), 1e-9)
            if best is None or round_ > best[0]:
                best = (round_, k)
        k = best[1] if best else 0
        out.append((left[k - 1], left[k], left[(k + 1) % len(left)]))
        left.pop(k)
    return np.array(out + [tuple(left)])


def area(p):
    return .5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
