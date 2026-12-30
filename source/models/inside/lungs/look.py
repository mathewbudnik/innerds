"""A quick look at lines and meshes without Blender: tubes and triangles drawn from one side with a simple lamp."""
import sys
import numpy as np
from numba import njit
from PIL import Image


def axes(az, el):
    a, e = np.radians(az), np.radians(el)
    eye = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    right = np.array([np.cos(a), np.sin(a), 0])
    return right, np.cross(eye, right), eye


@njit(fastmath=True)
def _tubes(a, b, ra, rb, col, z, img, lamp):
    h, w = z.shape
    for k in range(len(a)):
        r = max(ra[k], rb[k])
        x0, x1 = int(min(a[k, 0], b[k, 0]) - r), int(max(a[k, 0], b[k, 0]) + r) + 1
        y0, y1 = int(min(a[k, 1], b[k, 1]) - r), int(max(a[k, 1], b[k, 1]) + r) + 1
        d = b[k] - a[k]
        flat = d[0] * d[0] + d[1] * d[1]
        for y in range(max(y0, 0), min(y1, h - 1) + 1):
            for x in range(max(x0, 0), min(x1, w - 1) + 1):
                t = ((x - a[k, 0]) * d[0] + (y - a[k, 1]) * d[1]) / flat if flat > 1e-9 else 0.
                t = min(max(t, 0.), 1.)
                rr = ra[k] + t * (rb[k] - ra[k])
                u, v = (x - a[k, 0] - t * d[0]), (y - a[k, 1] - t * d[1])
                q = rr * rr - u * u - v * v
                if q < 0 and u * u + v * v > .36:
                    continue
                s = max(q, 0.) ** .5
                deep = a[k, 2] + t * d[2] + s
                if deep > z[y, x]:
                    z[y, x] = deep
                    L = max(rr, .6)
                    n = (u * lamp[0] + v * lamp[1] + s * lamp[2]) / L
                    g = .32 + .68 * max(n, 0.)
                    for c in range(3):
                        img[y, x, c] = col[k, c] * g


@njit(fastmath=True)
def _faces(p, f, col, z, img, lamp):
    h, w = z.shape
    for k in range(len(f)):
        a, b, c = p[f[k, 0]], p[f[k, 1]], p[f[k, 2]]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if den == 0:
            continue
        n = np.cross(b - a, c - a)
        n = n / max((n @ n) ** .5, 1e-12)
        g = .25 + .75 * abs(n @ lamp)
        for y in range(max(int(np.ceil(min(a[1], b[1], c[1]))), 0), min(int(max(a[1], b[1], c[1])), h - 1) + 1):
            for x in range(max(int(np.ceil(min(a[0], b[0], c[0]))), 0), min(int(max(a[0], b[0], c[0])), w - 1) + 1):
                u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / den
                v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / den
                if u < 0 or v < 0 or u + v > 1:
                    continue
                deep = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
                if deep > z[y, x]:
                    z[y, x] = deep
                    for m in range(3):
                        img[y, x, m] = col[k, m] * g


def draw(out, az=0, el=0, tubes=(), faces=(), box=None, px=800, back=(18, 18, 20)):
    """tubes: [(a, b, ra, rb, colour)], faces: [(v, f, colour)]; box: (middle, half width) in mm."""
    right, up, eye = axes(az, el)
    m = np.stack([right, -up, eye], 1)
    if box is None:
        q = np.concatenate([np.concatenate([t[0], t[1]]) for t in tubes] + [f[0] for f in faces])
        box = ((q.min(0) + q.max(0)) / 2, np.abs((q - (q.min(0) + q.max(0)) / 2) @ m[:, :2]).max() * 1.04)
    s = px / 2 / box[1]
    place = lambda p: (np.asarray(p, float) - box[0]) @ m * s + [px / 2, px / 2, 0]
    z, img = np.full((px, px), -1e9), np.ones((px, px, 3)) * np.array(back, float)
    lamp = np.array([-.45, -.55, .7])
    lamp /= np.linalg.norm(lamp)
    for v, f, c in faces:
        c = np.asarray(c, float)
        _faces(place(v), np.asarray(f, np.int64), np.broadcast_to(c, (len(f), 3)).copy(), z, img, lamp)
    for a, b, ra, rb, c in tubes:
        c = np.asarray(c, float)
        _tubes(place(a), place(b), np.asarray(ra, float) * s, np.asarray(rb, float) * s, np.broadcast_to(c, (len(a), 3)).copy(), z, img, lamp)
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(out)


def sheet(out, files, cols=3):
    ims = [Image.open(f) for f in files]
    w, h = ims[0].size
    rows = -(-len(ims) // cols)
    s = Image.new('RGB', (cols * w + (cols - 1) * 6, rows * h + (rows - 1) * 6), (70, 70, 76))
    for i, im in enumerate(ims):
        s.paste(im, (i % cols * (w + 6), i // cols * (h + 6)))
    s.save(out)


COLOUR = {'air': (232, 214, 190), 'artery': (70, 120, 200), 'vein': (205, 70, 62)}

if __name__ == '__main__':                                                   # the lines of pieces.npz
    import os
    HERE = os.path.dirname(os.path.abspath(__file__))
    z = np.load(f'{HERE}/tmp/pieces.npz')
    s, p, r = z['start'], z['p'], z['r']
    tubes = []
    for i, t in enumerate(z['tree']):
        q, w = p[s[i]:s[i + 1]], r[s[i]:s[i + 1]]
        tubes.append((q[:-1], q[1:], w[:-1], w[1:], COLOUR[t]))
    names = []
    for az, el in ((0, 0), (90, 0), (-90, 0)):
        names.append(f'{HERE}/tmp/look-{az}.png')
        draw(names[-1], az, el, tubes, px=640)
    sheet(sys.argv[1], names)
