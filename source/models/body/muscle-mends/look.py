"""Quick pictures without Blender: clay views of any meshes, and cuts through the body with every part outlined.

    import look
    look.clay('out.png', [(v, f, colour), ...], az=180, el=0, at=(0, -35, 1440), wide=80, size=900)     az 0 front, 90 the body's left side, 180 back
    look.cut('out.png', {'left-trapezius': colour, ...}, axis=2, at=1440, box=((-40, -60), (40, 40)), size=1000)
"""
import numpy as np
import numba as nb
from PIL import Image, ImageDraw, ImageFont
import kit as K

HUE = {'bone': (.90, .86, .76), 'cartilage': (.70, .78, .82), 'muscle': (.68, .28, .24), 'tendon': (.86, .81, .70), 'artery': (.80, .2, .18), 'vein': (.25, .4, .72), 'nerve': (.92, .82, .45), 'skin': (.78, .62, .52),
       'red': (.85, .3, .25), 'green': (.35, .72, .4), 'blue': (.3, .5, .9), 'gold': (.95, .75, .25), 'violet': (.65, .45, .85), 'teal': (.25, .7, .7), 'grey': (.55, .55, .55), 'pink': (.95, .6, .7), 'orange': (.95, .55, .2), 'white': (.95, .95, .95)}
hue = lambda c: HUE[c] if isinstance(c, str) else c


@nb.njit(cache=True)
def _fill(px, py, pz, nx, ny, nz, col, f, tri_col, W, H, Z, I, clip, cx):
    for t in range(len(f)):
        a, b, c = f[t]
        x0, x1 = min(px[a], px[b], px[c]), max(px[a], px[b], px[c]); y0, y1 = min(py[a], py[b], py[c]), max(py[a], py[b], py[c])
        if x1 < 0 or y1 < 0 or x0 > W - 1 or y0 > H - 1: continue
        d = (py[b] - py[c]) * (px[a] - px[c]) + (px[c] - px[b]) * (py[a] - py[c])
        if abs(d) < 1e-12: continue
        for y in range(max(0, int(np.ceil(y0))), min(H - 1, int(y1)) + 1):
            for x in range(max(0, int(np.ceil(x0))), min(W - 1, int(x1)) + 1):
                u = ((py[b] - py[c]) * (x - px[c]) + (px[c] - px[b]) * (y - py[c])) / d; v = ((py[c] - py[a]) * (x - px[c]) + (px[a] - px[c]) * (y - py[c])) / d; w = 1 - u - v
                if u < -1e-9 or v < -1e-9 or w < -1e-9: continue
                z = u * pz[a] + v * pz[b] + w * pz[c]
                if z >= Z[y, x]: continue
                if clip and u * cx[a] + v * cx[b] + w * cx[c] < 0: continue
                Z[y, x] = z
                n0, n1, n2 = u * nx[a] + v * nx[b] + w * nx[c], u * ny[a] + v * ny[b] + w * ny[c], u * nz[a] + v * nz[b] + w * nz[c]
                L = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2) + 1e-12; n0 /= L; n1 /= L; n2 /= L
                back = n2 > 0
                if back: n0, n1, n2 = -n0, -n1, -n2
                s = .30 + .55 * max(0., (-.45 * n0 - .55 * n1 - .70 * n2)) + .25 * max(0., -n2) ** 6 + .12 * max(0., .8 * n0 - .6 * n2)
                if back: s *= .55
                for k in range(3): I[y, x, k] = min(1., (u * col[a, k] + v * col[b, k] + w * col[c, k]) * s)


def clay(out, meshes, az=0, el=0, at=None, wide=None, size=900, clip=None, note=None, ss=2):
    """meshes: (v, f, colour) with a name, an rgb or an rgb per point. clip: (point, direction): only what lies on that side is drawn"""
    S = size * ss; a, e = np.radians(az), np.radians(el); d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); right = np.array([np.cos(a), np.sin(a), 0.]); up = np.cross(d, right)
    allp = np.concatenate([m[0] for m in meshes]); at = (allp.min(0) + allp.max(0)) / 2 if at is None else np.asarray(at, float); wide = wide or float(np.linalg.norm(np.ptp(allp, 0))) * .82
    Z, I = np.full((S, S), 1e18), np.zeros((S, S, 3)); I[:] = (.045, .045, .05); k = S / wide
    for v, f, c, *flat in meshes:
        if not len(f): continue
        q = v - at; n = K.normals(v, f)
        if flat: v2 = v[f].reshape(-1, 3); q = v2 - at; n = np.repeat(K.unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])), 3, 0); f = np.arange(len(v2)).reshape(-1, 3)
        c = np.asarray(hue(c), float); c = np.broadcast_to(c, (len(q), 3)).copy() if c.ndim == 1 else c
        cx = (q + at - np.asarray(clip[0])) @ np.asarray(clip[1], float) if clip else np.zeros(len(q))
        _fill(q @ right * k + S / 2, -(q @ up) * k + S / 2, -(q @ d), n @ right, -(n @ up), -(n @ d), c, f.astype(np.int64), 0, S, S, Z, I, clip is not None, cx)
    # dark lines where the depth jumps, as in a drawing
    zz = np.where(Z > 1e17, np.nan, Z); j = np.zeros((S, S))
    for ax in (0, 1):
        g = np.abs(np.diff(np.where(np.isfinite(zz), zz, 1e4), axis=ax)); g = np.pad(g, ((0, 1), (0, 0)) if ax == 0 else ((0, 0), (0, 1))); j = np.maximum(j, g)
    I *= (1 - .45 * np.clip((j - wide * .012) / (wide * .02), 0, 1))[..., None]
    im = Image.fromarray((np.clip(I, 0, 1) ** (1 / 1.25) * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
    if note: ImageDraw.Draw(im).text((8, 6), note, fill=(255, 255, 255), font=_font(16))
    im.save(out); return im


def _font(s):
    try: return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', s)
    except OSError: return ImageFont.load_default()


def outline(v, f, axis, at):
    """the segments in which a plane (a coordinate, or a point with a normal) cuts a mesh"""
    s = v[:, axis] - at if isinstance(axis, int) else (v - at) @ axis
    s = np.where(s == 0, 1e-9, s); t = s[f]; hit = (t.min(1) < 0) & (t.max(1) > 0); f, t = f[hit], t[hit]
    if not len(f): return np.zeros((0, 2, 3))
    p = v[f]; seg = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        z = t[:, i] * t[:, j] < 0; w = np.where(z, t[:, i] / np.where(z, t[:, i] - t[:, j], 1), 0)[:, None]; seg.append((z, p[:, i] + (p[:, j] - p[:, i]) * w))
    Z, X = np.stack([a for a, _ in seg], 1), np.stack([b for _, b in seg], 1); ok = Z.sum(1) == 2
    return X[ok][Z[ok]].reshape(-1, 2, 3)


def cut(out, items, axis=2, at=0., box=None, size=1000, grid=10, legend=True, width=2):
    """items: {name or part id: (colour, v, f) or colour}; draws where the plane axis = at cuts each"""
    u, w = [(1, 2), (0, 2), (0, 1)][axis]; segs = {}
    for k, c in items.items():
        if isinstance(c, tuple) and len(c) == 3 and not np.isscalar(c[1]): c, v, f = c
        else: v, f = K.part(k)
        segs[k] = (hue(c), outline(v, f, axis, at)[:, :, [u, w]])
    if box is None:
        p = np.concatenate([s.reshape(-1, 2) for _, s in segs.values() if len(s)]); box = p.min(0) - 5, p.max(0) + 5
    lo, hi = np.asarray(box[0], float), np.asarray(box[1], float); k = size / (hi - lo).max(); W, H = ((hi - lo) * k).astype(int)
    flip = 1 if axis == 2 else -1                                                    # from above: front of the body at the top; upright cuts: up is up
    q = lambda p: ((p[0] - lo[0]) * k, (p[1] - lo[1]) * k if flip == 1 else H - (p[1] - lo[1]) * k)
    im = Image.new('RGB', (W, H), (14, 14, 16)); d = ImageDraw.Draw(im); fo = _font(13)
    for g in np.arange(np.ceil(lo[0] / grid) * grid, hi[0], grid): d.line([q((g, lo[1])), q((g, hi[1]))], fill=(38, 38, 42)); d.text((q((g, lo[1]))[0] + 2, H - 16), f'{g:.0f}', fill=(120, 120, 120), font=fo)
    for g in np.arange(np.ceil(lo[1] / grid) * grid, hi[1], grid): d.line([q((lo[0], g)), q((hi[0], g))], fill=(38, 38, 42)); d.text((2, q((lo[0], g))[1] + 1), f'{g:.0f}', fill=(120, 120, 120), font=fo)
    y = 6
    for name, (c, s) in segs.items():
        c = tuple(int(255 * x) for x in c)
        for a, b in s: d.line([q(a), q(b)], fill=c, width=width)
        if legend and len(s): d.text((W - 250, y), name, fill=c, font=fo); y += 15
    d.text((8, 6), f'{"xyz"[axis]} = {at:g}', fill=(255, 255, 255), font=_font(16)); im.save(out); return im


def sheet(out, files, cols=2):
    ims = [Image.open(f).convert('RGB') for f in files]; w, h = max(i.width for i in ims), max(i.height for i in ims); rows = -(-len(ims) // cols)
    s = Image.new('RGB', (w * cols, h * rows))
    for k, i in enumerate(ims): s.paste(i, ((k % cols) * w, (k // cols) * h))
    s.save(out); return out


def slice_at(out, items, origin, right, up, half=(40, 40), size=700, grid=10, legend=True, width=2):
    """as cut, in any plane: through `origin`, spanned by the unit vectors right and up"""
    o, r, u = np.asarray(origin, float), np.asarray(right, float), np.asarray(up, float); n = np.cross(r, u); k = size / (2 * max(half)); W, H = int(2 * half[0] * k), int(2 * half[1] * k)
    im = Image.new('RGB', (W, H), (14, 14, 16)); d = ImageDraw.Draw(im); fo = _font(13); q = lambda p: (W / 2 + float((p - o) @ r) * k, H / 2 - float((p - o) @ u) * k)
    for g in np.arange(-half[0] // grid * grid, half[0] + 1, grid): d.line([(W / 2 + g * k, 0), (W / 2 + g * k, H)], fill=(38, 38, 42))
    for g in np.arange(-half[1] // grid * grid, half[1] + 1, grid): d.line([(0, H / 2 - g * k), (W, H / 2 - g * k)], fill=(38, 38, 42))
    y = 6
    for name, (c, v, f) in items.items():
        s = outline(v, f, n, o); c = tuple(int(255 * x) for x in hue(c))
        for a, b in s: d.line([q(a), q(b)], fill=c, width=width)
        if legend and len(s): d.text((W - 210, y), name, fill=c, font=fo); y += 15
    d.text((8, 6), f'{np.round(o).astype(int).tolist()}', fill=(255, 255, 255), font=_font(15)); im.save(out); return im
