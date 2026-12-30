"""Pictures for surfaces: a surface is cut into charts that face one of six ways, the charts are packed into a square, and every dot of the picture gets its
color from the place in the body that it lies on. So a pattern runs on over every seam."""
import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def neighbors(f):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); t = np.tile(np.arange(len(f)), 3)
    k = np.sort(e, 1); o = np.lexsort((k[:, 1], k[:, 0])); k = k[o]
    p = np.flatnonzero((k[1:] == k[:-1]).all(1))
    return t[o[p]], t[o[p + 1]]


def charts(v, f, way, least=60, tile=0):
    """A chart number for each triangle, and the axis (0 to 5) it is laid flat along. way: which way the surface faces there, evened out."""
    ax = np.argmax(np.concatenate([way * [1, 1.25, 1], -way * [1, 1.25, 1]], 1), 1)
    i, j = neighbors(f)
    n = len(f)
    for _ in range(6):
        votes = np.zeros((n, 6), np.float32); votes[np.arange(n), ax] = 1.2
        np.add.at(votes, (i, ax[j]), 1); np.add.at(votes, (j, ax[i]), 1)
        ax = votes.argmax(1)
    for _ in range(30):
        same = ax[i] == ax[j]
        lab = connected_components(coo_matrix((np.ones(same.sum()), (i[same], j[same])), (n, n)), False)[1]
        size = np.bincount(lab)
        m = ~same & ((size[lab[i]] < least) | (size[lab[j]] < least))
        if not m.any():
            break
        a = np.where(size[lab[i[m]]] <= size[lab[j[m]]], i[m], j[m]); b = np.where(size[lab[i[m]]] <= size[lab[j[m]]], j[m], i[m])
        take = np.full(size.size, -1); take[lab[a]] = ax[b]
        new = np.where((take[lab] >= 0) & (size[lab] < least), take[lab], ax)
        if (new == ax).all():
            break
        ax = new
    if tile:                                                                 # large charts in blocks, which pack better
        c = v[f].mean(1)
        two = np.array([[1, 2], [0, 2], [0, 1]])[ax % 3]
        q = np.floor(np.take_along_axis(c, two, 1) / tile + 100).astype(np.int64)
        lab = np.unique(lab.astype(np.int64) * 1000000 + q[:, 0] * 1000 + q[:, 1], return_inverse=True)[1].ravel()
    return lab, ax


def lay(v, f, lab, ax, size=2048, pad=3):
    """Where each corner of each triangle lies in the picture (dots), and the scale (dots for a mm)."""
    U = np.array([[0, 1, 0], [-1, 0, 0], [1, 0, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]], float)
    W = np.array([[0, 0, 1], [0, 0, 1], [0, 1, 0], [0, 0, 1], [0, 0, 1], [0, 1, 0]], float)
    c = v[f]
    x, y = np.einsum('tck,tk->tc', c, U[ax]), np.einsum('tck,tk->tc', c, W[ax])
    n = lab.max() + 1
    lo = lambda q: np.array([1e9] * n)
    x0, y0, x1, y1 = lo(0), lo(0), -lo(0), -lo(0)
    np.minimum.at(x0, lab, x.min(1)); np.minimum.at(y0, lab, y.min(1)); np.maximum.at(x1, lab, x.max(1)); np.maximum.at(y1, lab, y.max(1))
    w, h = x1 - x0, y1 - y0
    turn = h > w                                                             # lying down
    x, y = np.where(turn[lab][:, None], y - y0[lab][:, None], x - x0[lab][:, None]), np.where(turn[lab][:, None], x - x0[lab][:, None], y - y0[lab][:, None])
    w, h = np.where(turn, h, w), np.where(turn, w, h)

    def pack(s):
        """Lowest place first along a skyline."""
        sky = np.zeros(size, int); at = np.zeros((n, 2), int)
        for k in np.lexsort((-w, -h)):
            a, b = int(np.ceil(w[k] * s)) + 2 * pad, int(np.ceil(h[k] * s)) + 2 * pad
            if a > size:
                return None
            top = nd.maximum_filter1d(sky, a, origin=-(a // 2))[:size - a + 1]
            i = int(np.argmin(top))
            if top[i] + b > size:
                return None
            at[k] = i, top[i]
            sky[i:i + a] = top[i] + b
        return at
    a, b = .5, 60.
    for _ in range(12):
        s = (a + b) / 2
        a, b = (s, b) if pack(s) is not None else (a, s)
    at = pack(a)
    return np.stack([x * a + at[lab, 0][:, None] + pad, y * a + at[lab, 1][:, None] + pad], -1), a


@njit
def _raster(uv, size):
    who, bar = np.full((size, size), -1, np.int32), np.zeros((size, size, 2), np.float32)
    for t in range(len(uv)):
        a, b, c = uv[t, 0], uv[t, 1], uv[t, 2]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(den) < 1e-9:
            continue
        for i in range(max(int(min(a[1], b[1], c[1]) - 1), 0), min(int(max(a[1], b[1], c[1]) + 2), size)):
            for j in range(max(int(min(a[0], b[0], c[0]) - 1), 0), min(int(max(a[0], b[0], c[0]) + 2), size)):
                x, y = j + .5 - a[0], i + .5 - a[1]
                u = (x * (c[1] - a[1]) - y * (c[0] - a[0])) / den
                w = ((b[0] - a[0]) * y - (b[1] - a[1]) * x) / den
                if u > -.02 and w > -.02 and u + w < 1.02:
                    who[i, j] = t; bar[i, j, 0] = u; bar[i, j, 1] = w
    return who, bar


def picture(out, v, f, uv, color, size=2048):
    """Paint: color(places, triangles, shares of their 2nd and 3rd corner) gives sRGB 0 to 1."""
    who, bar = _raster(uv.astype(np.float64), size)
    m = who >= 0
    t, b = who[m], bar[m].astype(float)
    p = v[f[t, 0]] * (1 - b.sum(1))[:, None] + v[f[t, 1]] * b[:, :1] + v[f[t, 2]] * b[:, 1:]
    im = np.zeros((size, size, 3), np.float32)
    im[m] = np.concatenate([color(p[k:k + 400000], t[k:k + 400000], b[k:k + 400000]) for k in range(0, len(p), 400000)])
    i = nd.distance_transform_edt(~m, return_distances=False, return_indices=True)
    im = im[i[0], i[1]]
    Image.fromarray((im[::-1].clip(0, 1) * 255 + .5).astype(np.uint8)).save(out)      # the first row of dots is the top, the first row of places the bottom
    return m.mean()


def split(v, f, uv, *more):
    """Points for each corner that lies at its own place in the picture: v, f, uv (0 to 1), more."""
    key = np.concatenate([f.reshape(-1, 1), np.round(uv.reshape(-1, 2) * 64).astype(np.int64)], 1)
    _, first, at = np.unique(key, axis=0, return_index=True, return_inverse=True)
    i = f.reshape(-1)[first]
    return v[i], at.reshape(-1, 3), uv.reshape(-1, 2)[first], *(m[i] for m in more)
