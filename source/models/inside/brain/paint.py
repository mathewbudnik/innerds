"""Step 5 of the brain: the pictures that lie on the folds.

    python3 models/inside/brain/paint.py left|right        reads tmp/skin-, folds- and vessels-<side>.npz, writes tmp/cortex-<side>.png
    python3 models/inside/brain/paint.py cerebellum        reads tmp/skin- and folds-cerebellum.npz, writes tmp/cortex-cerebellum.png

Colors are patches from the photographs in research/inside/brain/swatches.json (fresh and living cortex, vessels, membranes over
the grooves). Where each twig runs is drawn by rule, see vessels.py. On the cerebellum the lines between the leaves are drawn
from the field in cerebellum.py, and its vessels go on from where those at the base end (base.py).
"""
import sys, time
import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
import blocks as B
import trees
from blocks import ease

OVER, MILK = '#a68fb6', .32             # the membrane over the middle of a groove; and the share of light it scatters everywhere ('clear' of the membrane in parts.py)
rgb = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
mix = lambda a, b, t: a + (b - a) * t[:, None]


@njit(fastmath=True)
def spread_out(uv, f, a, size):
    """What the corners of the triangles carry (a), at every point of the picture that a triangle covers."""
    out, who = np.zeros((size, size, a.shape[1]), np.float32), np.zeros((size, size), np.uint8)
    for t in range(len(f)):
        i, j, k = f[t]
        x0, y0, x1, y1, x2, y2 = uv[i, 0] * size, uv[i, 1] * size, uv[j, 0] * size, uv[j, 1] * size, uv[k, 0] * size, uv[k, 1] * size
        den = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if den == 0:
            continue
        for y in range(max(int(min(y0, y1, y2)) - 1, 0), min(int(max(y0, y1, y2)) + 2, size)):
            for x in range(max(int(min(x0, x1, x2)) - 1, 0), min(int(max(x0, x1, x2)) + 2, size)):
                px, py = x + .5, y + .5
                v = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / den
                w = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / den
                u = 1 - v - w
                best = min(u, v, w)
                if best >= -1e-4 or (best > -.4 and who[y, x] == 0):
                    who[y, x] = 2 if best >= -1e-4 else 1
                    out[y, x] = u * a[i] + v * a[j] + w * a[k]
    return out, who


def noise(p, over, seed):
    a = nd.gaussian_filter(np.random.default_rng(seed).standard_normal((72, 72, 72)), 1.1, mode='wrap').astype(np.float32)
    return nd.map_coordinates(a / a.std(), (p * 2.6 / over).T, order=1, mode='grid-wrap')


def lines_near(p, a, b, r, scale, k=5):
    """How much of each point of the picture a set of fine lines covers."""
    n = np.ceil(np.linalg.norm(b - a, axis=1) / .16).astype(int).clip(1)
    who = np.repeat(np.arange(len(a)), n)
    t = (np.arange(len(who)) - np.repeat(np.cumsum(n) - n, n)) / n[who]
    q, r = a[who] + (b - a)[who] * t[:, None].astype(np.float32), r[who]
    d, i = cKDTree(q).query(p, k=k, distance_upper_bound=.9, workers=6)
    r = np.append(r, 0)[np.where(np.isfinite(d), i, len(r))]
    half = .5 / scale
    return (((r - d) / (2 * half) + .5).clip(0, 1) * (r / half).clip(0, 1)).max(1).astype(np.float32)


def save(on, c, side):
    """The picture, with the color of the nearest point where no triangle lies."""
    full = np.zeros((*on.shape, 3), np.float32)
    full[on] = c
    full = full[tuple(nd.distance_transform_edt(~on, return_distances=False, return_indices=True))]
    Image.fromarray((full[::-1].clip(0, 1) * 255 + .5).astype(np.uint8)).save(f'{B.HERE}/tmp/cortex-{side}.png')
    say('written')


def cerebellum(p, spot, low, scale, z):
    h, lo = float(z['h']), z['lo']
    big, some, fine = noise(p, 16, 101), noise(p, 4, 102), noise(p, .9, 103)
    leaf = nd.map_coordinates(z['leaf'].astype(np.float32), spot.T, order=3).clip(-1, 1)      # 1 on a leaf, -1 in the line beside it
    c = mix(rgb('#d2a2a9'), rgb('#c8949a'), ease(big + .35 * some, -1.3, 1.6))
    c = mix(c, rgb('#dfb8ba'), .5 * ease(.8 * some + .4 * fine, -.4, 2))
    c = mix(c, rgb('#b48796'), .55 * ease(-leaf, .2, 1))
    c = mix(c, rgb('#78263e'), (.66 + .2 * some).clip(.25, .9) * ((1 - leaf) / 2) ** 18)       # between two leaves, about 2 mm apart
    c = mix(c, rgb('#8f4557'), (.34 + .2 * big).clip(.08, .6) * ((1 + leaf) / 2) ** 26)         # and halfway, a fainter one: that makes it the 0.9 mm which a leaf measures
    c = mix(c, rgb('#7d4658'), .8 * ease(low, .5, 3.2))                                       # down in the furrows between the lobules
    c *= (1 + .02 * some + .025 * fine)[:, None]
    v, f = B.surface(z['pial'].astype(np.float32))
    mm, line, rng = (v + lo) * h, trees.lines(v, f, h), np.random.default_rng(31)
    finder = cKDTree(mm)
    deep = ease(-B.sample(z['cover'].astype(np.float32), v), .4, 2)
    for color, much, slim, every, roots in (('#5a4064', .8, .075, 4.6, [[0, 14, -13], [38, 38, -33], [-40, 36, -34], [27, 48, -58], [-24, 50, -57], [44, 16, -42], [-45, 18, -41]]),
                                            ('#a32a3a', .8, .042, 2.1, [[20, 14, -21], [-20, 14, -21], [30, 2, -46.5], [-30, 2, -46.5], [9, 22, -66], [-9, 22, -66]])):
        ends = trees.scatter(v, np.ones(len(v), bool), every, h, rng)
        back, hang = trees.tree(v, line, np.exp(.7 * noise(mm, 3., int(every * 10)) + .35 * noise(mm, 1.4, int(every * 11))) * (1 - .45 * deep), finder.query(roots)[1], ends, rng)
        who = np.flatnonzero((hang > 0) & (back >= 0))
        c = mix(c, rgb(color), much * lines_near(p, mm[who].astype(np.float32), mm[back[who]].astype(np.float32), (slim * hang[who] ** (1 / 3)).astype(np.float32), scale, 6))
        say(f'{len(ends)} ends, widest {2 * slim * hang.max() ** (1 / 3):.2f} mm across')
    return c


if __name__ == '__main__':
    side = sys.argv[1]
    t0 = time.time()
    say = lambda *a: print(f'PAINT {side} {time.time() - t0:5.1f} s', *a, flush=True)
    k, z, w = np.load(f'{B.HERE}/tmp/skin-{side}.npz'), np.load(f'{B.HERE}/tmp/folds-{side}.npz'), side != 'cerebellum' and np.load(f'{B.HERE}/tmp/vessels-{side}.npz')
    place, who = spread_out(k['uv'].astype(np.float64), k['f'], k['v'], int(k['size']))
    on = who > 0
    p, scale = place[on], float(k['scale'])
    spot = p / z['h'] - z['lo']
    low = -B.sample(z['cover'].astype(np.float32), spot)                                    # mm under the crowns
    say(len(p), 'points')
    if side == 'cerebellum':
        save(on, cerebellum(p, spot, low, scale, z), side)
        sys.exit()
    s = {'left': 0, 'right': 50}[side]
    big, some, fine = noise(p, 14, 1 + s), noise(p, 3.2, 2 + s), noise(p, .8, 3 + s)
    c = mix(rgb('#dda5ac'), rgb('#d59b97'), ease(big + .35 * some, -1.3, 1.6))
    c = mix(c, rgb('#e6bcb9'), .5 * ease(.9 * some + .5 * fine - .5 * low, -.6, 2.2))        # paler islands on the crowns
    red = lines_near(p, w['artery.fine.p'], w['artery.fine.q'], w['artery.fine.r'], scale, 6)
    blue = lines_near(p, w['vein.fine.p'], w['vein.fine.q'], w['vein.fine.r'], scale, 4)
    say('twigs')
    c = mix(c, rgb('#a4708a'), .7 * ease(low + .5 * some, .7, 3.6) * (1 - .85 * ease(low, 5, 10)))   # bluer and darker down in the grooves, as far as one looks into them; what lies deeper is cortex like any other
    c *= (1 + .028 * some + .03 * fine)[:, None]
    c = mix(c, rgb('#6b3f66'), .75 * blue)
    c = mix(c, rgb('#b3202f'), .9 * red)
    for what in ('vein', 'artery'):                                                          # a soft shade beside the large ones
        d, _ = cKDTree(w[f'{what}.v']).query(p, distance_upper_bound=2., workers=6)
        c = mix(c, rgb('#8c5064'), .28 * (1 - ease(np.minimum(d, 2), .2, 1.6)))
    save(on, c, side)
    if side == 'left':
        crown = (c[low < .05].clip(0, 1) ** 2.2).mean(0)                                       # at its rim the membrane has the color of the crowns, so that no edge shows
        c = crown + (rgb(OVER) ** 2.2 - crown) * ease(np.linspace(0, 1, 128, dtype=np.float32), .02, .95)[:, None]
        much = 1 / (1 + c.min(1, keepdims=True) * (1 - MILK) / MILK)                           # how much of it one sees: what the viewer makes of a picture on clear stuff, solved for this color
        c = (1 - much * (1 - c)) ** (1 / 2.2)
        say('membrane: seen', much[[0, -1], 0].round(2), 'crown', (crown ** (1 / 2.2) * 255).round())
        Image.fromarray(np.repeat((c * 255 + .5).astype(np.uint8)[None], 8, 0)).save(f'{B.HERE}/tmp/membrane.png')
