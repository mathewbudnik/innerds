"""A quick look at shapes without Blender or the browser: a small painter with a depth buffer (numba). Millimeters, body axes
(+X the body's left, -Y front, +Z up). picture([(v, f, color), ...], az, el, center, size) gives an image; color is one sRGB
triple 0 to 255 or one for each point. az 0 looks from the front, 90 from the body's left, like the viewer."""
import numpy as np
from numba import njit
from PIL import Image


@njit(cache=True)
def _paint(p, n, c, f, depth, img, px):
    H, W = depth.shape
    for t in range(len(f)):
        a, b, d = f[t]
        x0, y0, x1, y1, x2, y2 = p[a, 0], p[a, 1], p[b, 0], p[b, 1], p[d, 0], p[d, 1]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if area == 0:
            continue
        lo_x, hi_x = max(0, int(np.floor(min(x0, x1, x2)))), min(W - 1, int(np.ceil(max(x0, x1, x2))))
        lo_y, hi_y = max(0, int(np.floor(min(y0, y1, y2)))), min(H - 1, int(np.ceil(max(y0, y1, y2))))
        for y in range(lo_y, hi_y + 1):
            for x in range(lo_x, hi_x + 1):
                w0 = ((x1 - x) * (y2 - y) - (x2 - x) * (y1 - y)) / area
                w1 = ((x2 - x) * (y0 - y) - (x0 - x) * (y2 - y)) / area
                w2 = 1 - w0 - w1
                if w0 < 0 or w1 < 0 or w2 < 0:
                    continue
                z = w0 * p[a, 2] + w1 * p[b, 2] + w2 * p[d, 2]
                if z >= depth[y, x]:
                    continue
                depth[y, x] = z
                nx = w0 * n[a, 0] + w1 * n[b, 0] + w2 * n[d, 0]
                ny = w0 * n[a, 1] + w1 * n[b, 1] + w2 * n[d, 1]
                nz = w0 * n[a, 2] + w1 * n[b, 2] + w2 * n[d, 2]
                k = 1 / max(1e-9, (nx * nx + ny * ny + nz * nz) ** .5)
                nx, ny, nz = nx * k, ny * k, nz * k
                if nz < 0:
                    nx, ny, nz = -nx, -ny, -nz
                key = max(0., nx * -.44 + ny * .62 + nz * .65)
                fill = .5 + .5 * ny
                hx, hy, hz = -.242, .341, .908
                s = max(0., nx * hx + ny * hy + nz * hz) ** 40
                for i in range(3):
                    col = w0 * c[a, i] + w1 * c[b, i] + w2 * c[d, i]
                    img[y, x, i] = col * (.16 + .20 * fill + .72 * key) + .10 * s


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(v)) for k in range(3)], 1)
    return out / np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)


def picture(shapes, az=0, el=0, center=(0, 0, 0), size=40, w=900, h=900, shade=True, back='#121214'):
    a, e = np.radians(az), np.radians(el)
    toward = np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])       # from the middle to the viewer
    right = np.array([np.cos(a), np.sin(a), 0])
    up = np.cross(toward, right)
    up = up if up[2] > 0 or abs(el) > 89 else -up
    R = np.stack([right, up, toward])
    s = 2 * w / size
    H, W = 2 * h, 2 * w
    depth = np.full((H, W), 1e9)
    bg = np.array([int(back[i:i + 2], 16) / 255 for i in (1, 3, 5)]) ** 2.2
    img = np.tile(bg, (H, W, 1))
    for shape in shapes:
        v, f, c = shape[:3]
        v, f = np.asarray(v, float), np.asarray(f, np.int64)
        n = shape[3] if len(shape) > 3 and shape[3] is not None else normals(v, f)
        q = (v - np.asarray(center, float)) @ R.T
        p = np.stack([q[:, 0] * s + W / 2, H / 2 - q[:, 1] * s, -q[:, 2]], 1)
        c = np.asarray(c, float)
        c = np.broadcast_to((c / 255) ** 2.2, (len(v), 3)).copy()
        _paint(p, n @ R.T, c, f, depth, img, s)
    if shade:                                                                # corners darker: how far the neighborhood stands in front of a point
        d = np.where(depth > 1e8, np.nan, depth)
        for r in (6, 16, 40):
            occ, cnt = np.zeros((H, W)), 0
            for t in np.arange(8) / 8 * 2 * np.pi:
                dx, dy = int(round(r * np.cos(t))), int(round(r * np.sin(t)))
                o = np.roll(d, (dy, dx), (0, 1))
                rise = (d - o) * s / r
                occ += np.nan_to_num(np.clip(rise - .15, 0, 1) * (rise < 6), nan=0.)
                cnt += 1
            img *= (1 - .42 * occ / cnt)[..., None]
    out = (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    return Image.fromarray(out).resize((w, h), Image.LANCZOS)


def sheet(pictures, path, across=3, q=88):
    w, h = pictures[0].size
    rows = -(-len(pictures) // across)
    s = Image.new('RGB', (across * w + 8 * (across - 1), rows * h + 8 * (rows - 1)), (60, 60, 66))
    for i, p in enumerate(pictures):
        s.paste(p, ((i % across) * (w + 8), (i // across) * (h + 8)))
    s.save(path, quality=q)
    print(path, s.size)
