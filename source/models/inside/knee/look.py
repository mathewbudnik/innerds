"""A quick look at meshes without Blender or the page: smooth shading, a lamp over the left shoulder, a color for every point.
    draw(out, [(v, f, color or colors of the points), ...], az, el, box=(middle, half width in mm), px=700)"""
import numpy as np
from numba import njit
from PIL import Image


def axes(az, el):
    a, e = np.radians(az), np.radians(el)
    eye = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    right = np.array([np.cos(a), np.sin(a), 0])
    return right, np.cross(eye, right), eye


@njit(fastmath=True)
def _faces(p, n, c, f, z, img, lamp):
    h, w = z.shape
    for k in range(len(f)):
        i0, i1, i2 = f[k]
        a, b, d = p[i0], p[i1], p[i2]
        den = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])
        if den == 0:
            continue
        for y in range(max(int(np.ceil(min(a[1], b[1], d[1]))), 0), min(int(max(a[1], b[1], d[1])), h - 1) + 1):
            for x in range(max(int(np.ceil(min(a[0], b[0], d[0]))), 0), min(int(max(a[0], b[0], d[0])), w - 1) + 1):
                u = ((x - a[0]) * (d[1] - a[1]) - (y - a[1]) * (d[0] - a[0])) / den
                v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / den
                if u < 0 or v < 0 or u + v > 1:
                    continue
                t = 1 - u - v
                deep = t * a[2] + u * b[2] + v * d[2]
                if deep > z[y, x]:
                    z[y, x] = deep
                    m0 = t * n[i0, 0] + u * n[i1, 0] + v * n[i2, 0]
                    m1 = t * n[i0, 1] + u * n[i1, 1] + v * n[i2, 1]
                    m2 = t * n[i0, 2] + u * n[i1, 2] + v * n[i2, 2]
                    L = (m0 * m0 + m1 * m1 + m2 * m2) ** .5 + 1e-9
                    m0, m1, m2 = m0 / L, m1 / L, m2 / L
                    s = 1. if m2 >= 0 else -1.
                    g = (m0 * lamp[0] + m1 * lamp[1] + m2 * lamp[2]) * s
                    hx, hy, hz = lamp[0], lamp[1], lamp[2] + 1
                    H = (hx * hx + hy * hy + hz * hz) ** .5
                    q = max((m0 * hx + m1 * hy + m2 * hz) * s / H, 0.) ** 60
                    g = .22 + .1 * m2 * s + .68 * max(g, 0.)
                    for e in range(3):
                        img[y, x, e] = (t * c[i0, e] + u * c[i1, e] + v * c[i2, e]) * g + 70 * q


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(v)) for k in range(3)], 1)


def draw(out, faces, az=0, el=0, box=None, px=700, back=(24, 24, 27), fine=2, view=None):
    right, up, eye = axes(az, el) if view is None else view
    m = np.stack([right, -up, eye], 1)
    if box is None:
        q = np.concatenate([f[0] for f in faces]) @ m
        mid = (q.min(0) + q.max(0)) / 2
        box = m @ mid, abs(q - mid)[:, :2].max() * 1.03
    N = px * fine
    s = N / 2 / box[1]
    z, img = np.full((N, N), -1e9), np.ones((N, N, 3)) * np.array(back, float)
    lamp = np.array([-.45, -.55, .7])
    lamp /= np.linalg.norm(lamp)
    for v, f, c in faces:
        v, f = np.asarray(v, float), np.asarray(f, np.int64)
        c = np.broadcast_to(np.asarray(c, float), (len(v), 3)).copy()
        _faces((v - box[0]) @ m * s + [N / 2, N / 2, 0], normals(v, f) @ m, c, f, z, img, lamp)
    im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    im = im.resize((px, px), Image.LANCZOS) if fine > 1 else im
    im.save(out)
    return im


def sheet(out, ims, cols=3):
    ims = [Image.open(i) if isinstance(i, str) else i for i in ims]
    w, h = ims[0].size
    rows = -(-len(ims) // cols)
    s = Image.new('RGB', (cols * w + (cols - 1) * 6, rows * h + (rows - 1) * 6), (70, 70, 76))
    for i, im in enumerate(ims):
        s.paste(im, (i % cols * (w + 6), i // cols * (h + 6)))
    s.save(out)


def heat(x, lo=None, hi=None):
    """Colors for a number: blue, green, yellow, red."""
    lo, hi = np.nanmin(x) if lo is None else lo, np.nanmax(x) if hi is None else hi
    t = np.clip((x - lo) / (hi - lo + 1e-12), 0, 1)
    return np.stack([np.interp(t, [0, .25, .5, .75, 1], c) for c in ((60, 40, 60, 235, 220), (70, 170, 200, 215, 60), (200, 220, 90, 70, 50))], 1)
