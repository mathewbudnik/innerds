"""A quick look at the shapes without Blender or browser: python3 look.py <out.png> <stores, by comma> <azimuth> <elevation> [x,y,z width_mm] [--only part,part] [--not part,part] [--size 800]
Azimuth 0 = from the front, 90 = from the inner side. Plain shading: colors of parts.py, no strands, no shade between parts."""
import json, sys
import numpy as np
from numba import njit
from PIL import Image
from common import TMP, normals


@njit(cache=True)
def draw(p, n, c, f, w, h, depth, out):
    for t in range(len(f)):
        a, b, d = f[t]
        x0, y0, x1, y1, x2, y2 = p[a, 0], p[a, 1], p[b, 0], p[b, 1], p[d, 0], p[d, 1]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-12:
            continue
        for y in range(max(0, int(np.floor(min(y0, y1, y2)))), min(h, int(np.ceil(max(y0, y1, y2))) + 1)):
            for x in range(max(0, int(np.floor(min(x0, x1, x2)))), min(w, int(np.ceil(max(x0, x1, x2))) + 1)):
                u = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / area
                v = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / area
                if u < 0 or v < 0 or u + v > 1:
                    continue
                z = p[a, 2] + u * (p[b, 2] - p[a, 2]) + v * (p[d, 2] - p[a, 2])
                if z > depth[y, x]:
                    depth[y, x] = z
                    side = -1. if area > 0 else 1.
                    for k in range(3):
                        out[y, x, k] = side * (n[a, k] + u * (n[b, k] - n[a, k]) + v * (n[d, k] - n[a, k]))
                        out[y, x, 3 + k] = c[a, k] + u * (c[b, k] - c[a, k]) + v * (c[d, k] - c[a, k])


def picture(shapes, az, el, center, width, size=800, tall=None, over=2):
    """shapes: (v, f, color per point 0..1, normals or None). Gives back an image."""
    a, e = np.radians(az), np.radians(el)
    right, back = np.array([np.cos(a), np.sin(a), 0]), np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    up = np.cross(back, right)
    w, h = size * over, (tall or size) * over
    depth, out = np.full((h, w), -1e9), np.zeros((h, w, 6))
    s = w / width
    for v, f, c, n in shapes:
        d = v - np.asarray(center, float)
        p = np.stack([w / 2 + d @ right * s, h / 2 - d @ up * s, d @ back], 1)
        n = normals(v, f) if n is None else n
        draw(p, np.stack([n @ right, n @ up, n @ back], 1).astype(float), np.broadcast_to(c, (len(v), 3)).astype(float), np.asarray(f, np.int64), w, h, depth, out)
    n, c = out[..., :3], out[..., 3:]
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    light, hit = np.zeros((h, w)), depth > -1e8
    gloss = np.zeros((h, w))
    for way, much in (((-.5, .6, .65), 1.0), ((.8, .1, .5), .35), ((0, -.6, .5), .15)):
        l = np.array(way) / np.linalg.norm(way)
        light += much * np.maximum(n @ l, 0)
        half = l + [0, 0, 1]
        gloss += much * np.maximum(n @ (half / np.linalg.norm(half)), 0) ** 60
    rgb = (c ** 2.2) * (.18 + 1.1 * light)[..., None] + .22 * gloss[..., None]
    rgb = np.where(hit[..., None], np.clip(rgb, 0, 1) ** (1 / 2.2), np.array([18, 18, 20]) / 255)
    im = (rgb.reshape(h // over, over, w // over, over, 3).mean((1, 3)) * 255).astype(np.uint8)
    return Image.fromarray(im)


hexed = lambda s: np.array([int(s[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def stored(names, only=None, leave=()):
    import parts
    out = []
    for name in names:
        z, meta = np.load(f'{TMP}/{name}.npz'), json.load(open(f'{TMP}/{name}.json'))
        for i, m in enumerate(meta):
            if (only and m['part'] not in only) or m['part'] in leave:
                continue
            t = parts.TISSUE.get(m['tissue'], ['#b0b0b0'])
            c = hexed(t[0])
            v, f = z[f'{i}|v'].astype(float), z[f'{i}|f']
            if f'{i}|second' in z:
                b = np.clip((z[f'{i}|second'] - .3) / .4, 0, 1)[:, None]
                c = c * (1 - b) + hexed(parts.PAGE['tissue'].get(m['tissue'], {}).get('second', '#cfb49b')) * b
            out.append((v, f, c, z[f'{i}|normal'].astype(float) if f'{i}|normal' in z else None, m['part']))
    return out


def at_work(shapes, slide=28.27, foot=47.94, share=.4669):
    """The sarcomere pulled together, as its last stop shows it."""
    for s in shapes:
        side = -1 if s[4].endswith('-lower') else 1
        if s[4].startswith(('z-discs', 'thin-filaments')):
            s[0][:, 2] -= side * slide
        if s[4] in ('titin-upper', 'titin-lower'):
            s[0][:, 2] = side * foot + (s[0][:, 2] - side * foot) * share
    return shapes


def opened(shapes, raised):
    """The heads parted, as the first stop shows them; raised: also the upper piece lifted, as at the second."""
    import parts
    from common import turned
    axis, degrees, hinge = parts.SHAPE['swing']
    for s in shapes:
        if s[4] in ('short-head', *parts.UPPER):
            up = np.array(parts.PAGE['explode'].get(s[4], [0, 0, 0])) * raised
            s[0][:] = turned(s[0] + up, axis, degrees, np.array(hinge))
            if s[3] is not None:
                s[3][:] = turned(s[3], axis, degrees, np.zeros(3))
    return shapes


if __name__ == '__main__':
    args = sys.argv[1:]
    work = '--work' in args
    opt = {k: args.pop(args.index(k) + 1) for k in ('--only', '--not', '--size') if k in args}
    args = [a for a in args if not a.startswith('--')]
    s = stored(args[1].split(','), opt.get('--only', '').split(',') if '--only' in opt else None, opt.get('--not', '').split(','))
    s = opened(s, '--raised' in sys.argv) if '--open' in sys.argv or '--raised' in sys.argv else s
    s = [x[:4] for x in (at_work(s) if work else s)]
    if len(args) > 4:
        center, width = [float(x) for x in args[4].split(',')], float(args[5])
    else:
        a = np.concatenate([v for v, *_ in s]); center, width = (a.min(0) + a.max(0)) / 2, np.ptp(a, 0).max() * 1.05
    picture(s, float(args[2]), float(args[3]), center, width, int(opt.get('--size', 800))).save(args[0])
