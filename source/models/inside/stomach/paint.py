"""Step 8: the pictures: outer coat with its vessel trees, submucosa with its net, lining. Every dot is painted from the spot of the body it lies on,
so the two sheets of a picture meet without a seam. Colors: research/inside/stomach/swatches.json."""
import os, sys
import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from charts import SIZE
from mesh import TMP, ease, mix, noise
from vessels import Wall, curves, dense

SIDE = int(os.environ.get('SIDE', SIZE))
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
srgb = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - .055)


@njit
def raster(uv, f, w, h):
    who, bary = np.full((h, w), -1, np.int64), np.zeros((h, w, 2), np.float32)
    for t in range(len(f)):
        a, b, c = uv[f[t, 0]], uv[f[t, 1]], uv[f[t, 2]]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if den == 0:
            continue
        for y in range(max(int(np.floor(min(a[1], b[1], c[1]))), 0), min(int(np.ceil(max(a[1], b[1], c[1]))), h - 1) + 1):
            for x in range(max(int(np.floor(min(a[0], b[0], c[0]))), 0), min(int(np.ceil(max(a[0], b[0], c[0]))), w - 1) + 1):
                u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / den
                v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / den
                if u >= -.02 and v >= -.02 and u + v <= 1.02:
                    who[y, x] = t; bary[y, x, 0] = u; bary[y, x, 1] = v
    return who, bary


class Sheet:
    """The dots of a picture and where on the body each lies."""

    def __init__(self, uvs, tris, high):
        self.w, self.h = SIDE, int(np.ceil(SIDE * high / 4) * 4)
        self.who, self.bary, self.of = np.full((self.h, self.w), -1), np.zeros((self.h, self.w, 2)), []
        for uv, f in zip(uvs, tris):
            q = np.stack([uv[:, 0] * SIDE - .5, uv[:, 1] * SIDE - .5], 1)
            who, b = raster(q, f, self.w, self.h)
            new = (who >= 0) & (self.who < 0)
            self.who[new] = who[new] + sum(len(x) for x in self.of)
            self.bary[new] = b[new]
            self.of.append(f)
        self.of = np.concatenate(self.of)
        self.on = self.who >= 0

    def at(self, x):
        t, b = self.of[self.who[self.on]], self.bary[self.on]
        b = np.stack([1 - b.sum(1), b[:, 0], b[:, 1]], 1)
        return np.einsum('ij,ij...->i...', b, x[t])

    def slope(self, x):
        """How steeply a number changes over the sheet, for each mm."""
        im = np.full((self.h, self.w), np.nan)
        im[self.on] = x
        return np.hypot(*np.gradient(im))[self.on] * SIDE / 404

    def save(self, name, color, swatch):
        im = np.zeros((self.h, self.w, 3), np.float32)
        im[self.on] = srgb(color).clip(0, 1)
        near = nd.distance_transform_edt(~self.on, return_distances=False, return_indices=True)
        im = im[tuple(near)]
        im[:int(SIDE * FOOT)] = swatch                                 # the first rows of dots are the lower edge: the cut faces' own color
        Image.fromarray((im[::-1] * 255 + .5).astype(np.uint8)).save(f'{TMP}/{name}.png')
        print(name, self.w, 'x', self.h)


def trees(p, lines, reach):
    """How much of a drop of blood each dot shows: 1 on a vessel, fading at its rim. lines: points (mm) with half widths."""
    d, i = cKDTree(lines[:, :3]).query(p, distance_upper_bound=reach)
    r = np.append(lines[:, 3], 1)[np.minimum(i, len(lines))]
    return np.where(np.isfinite(d), 1 - ease(d, r * .75, r * 1.25 + .07), 0) * np.minimum(1, .55 + r * 2.2)


def cells(p, over, seed, warp=0., sheet=None):
    """How far each dot is from the walls between many cells: 0 along a net. sheet: then it is measured along the sheet, and below 0 on one side of each wall."""
    rng = np.random.default_rng(seed)
    lo, hi = p.min(0) - over * 2, p.max(0) + over * 2
    n = np.ceil((hi - lo) / over).astype(int)
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3)
    s = lo + (g + rng.uniform(.08, .92, g.shape)) * over
    q = p if not warp else p + warp * np.stack([noise(p, over * .9, seed + k) for k in (1, 2, 3)], -1)
    d, i = cKDTree(s).query(q, k=2, workers=3)
    far = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * np.linalg.norm(s[i[:, 0]] - s[i[:, 1]], axis=1))
    if sheet is None:
        return far
    far = far * np.where(i[:, 0] < i[:, 1], -1, 1)
    steep = np.nan_to_num(sheet.slope(far), nan=1.)                           # a wall that lies nearly flat on the surface would spread into a patch
    return far / np.clip(steep, .02, 1.6)


def main():
    only = sys.argv[1:] or ['coat', 'submucosa', 'lining', 'fat']
    z, F, W, D, C = (np.load(f'{TMP}/{k}.npz') for k in ('skin', 'fields', 'wall', 'folds', 'charts'))
    p, f, zone = z['p'], z['f'], z['zone']
    global FOOT
    high, FOOT = float(C['high']), float(C['foot'])
    names = ('front', 'back', 'dfront', 'dback')
    way = np.where(np.isnan(W['way']), 0, W['way'])
    if 'coat' in only or 'submucosa' in only:
        s = Sheet([C[k] for k in names], [f[C[k + '-on'][f].all(1)] for k in names], high)
        q = s.at(p)
        print('dots', len(q))
    if 'coat' in only:
        sl, sr, sl2 = s.at(W['sl']), s.at(W['sr']), s.at(W['sl2'])
        base = lin(rgb('#c07d7e'))[None] * (1 + .10 * noise(q, 26, 81) + .06 * noise(q, 7, 82))[:, None]
        pale = ease(sl * .7 + sl2 * .3, -.6, 1.9)                            # the bundles of muscle shine through
        base = mix(base, lin(rgb('#d9a09a')), (.20 * pale)[:, None])
        base = mix(base, lin(rgb('#a56a70')), (.14 * ease(sr, .2, 2.4))[:, None])
        blush = ease(noise(q, 15, 83) + .4 * noise(q, 5, 84), .1, 1.1)
        base = mix(base, lin(rgb('#bb605f')), .32 * blush[:, None])
        near = np.minimum(s.at(F['lesser']), s.at(F['greater']))
        fat = ease(-near + 2.4 * noise(q, 8, 85) + 1.4 * noise(q, 3, 86), -5.5, -.5) * s.at((zone == 0).astype(float))      # a breath of fat creeps from both curves onto the wall
        base = mix(base, lin(rgb('#d9a07c')) * (1 + .12 * noise(q, 2.2, 87))[:, None], .42 * fat[:, None])
        if os.path.exists(f'{TMP}/vessels.npz'):
            V = np.load(f'{TMP}/vessels.npz')
            big = np.concatenate([dense(V[f'path{i}']) for i in V['ids']])
            big = big[big[:, 3] > .33]
            d, i = cKDTree(big[:, :3]).query(q, k=6, distance_upper_bound=6)
            gap = (d - np.append(big[:, 3], 0)[np.minimum(i, len(big))]).min(1)
            base = base * (1 - .26 * np.exp(-(np.clip(gap, 0, 9) / .75) ** 1.5))[:, None] ** np.array([.8, 1.1, 1.1])     # the shade beside each vessel that lies on the wall
            red, blue = trees(q, V['fine-artery'], 1.2), trees(q, V['fine-vein'], 1.2)
            base = mix(base, lin(rgb('#6d2a3a')), .60 * blue[:, None])
            base = mix(base, lin(rgb('#8a2028')), .82 * red[:, None])
        web = cells(q, 5.5, 88, 2.4)
        base = mix(base, lin(rgb('#96303a')), (.20 * (1 - ease(web, .03, .20)) * ease(noise(q, 11, 89), -.2, .8))[:, None])       # the finest, a red web here and there
        rim = 1 - ease(s.at(np.where(zone == 2, 99, np.where(zone == 1, 0, F['from_cardia']))) + 2 * noise(q, 5, 90), 1.5, 11)      # toward the inlet the coat thins out into the muscle of the esophagus
        base = mix(base, lin(rgb('#d6827d')) * (1 + .10 * sl)[:, None], .9 * rim[:, None])
        s.save('coat', base, rgb('#d9a3a0'))
    if 'submucosa' in only:
        base = lin(rgb('#d3b0b2'))[None] * (1 + .10 * noise(q, 14, 91) + .05 * noise(q, 3, 92))[:, None]
        base = mix(base, lin(rgb('#e6cdc9')), .5 * ease(noise(q, 6, 93), -.2, 1)[:, None])
        for over, seed, wide, shift, ink in ((21., 94, .30, .85, .85), (11., 95, .17, .52, .75), (5.6, 96, .10, .0, .55), (2.9, 97, .06, .0, .30)):
            d = cells(q, over, seed, over * .42, s)
            wide = wide * (1 + .45 * noise(q, over * .8, seed + 20)).clip(.35, 2)
            some = ink * ease(noise(q, over * .9, seed + 40), -1.2, .1)                # it thins out here and there
            if shift:                                                        # a vein beside each artery, wider
                base = mix(base, lin(rgb('#8a5a74')), (some * .75 * (1 - ease(abs(d - shift), wide * 1.0, wide * 1.45 + .08)))[:, None])
            base = mix(base, lin(rgb('#b03e44')), (some * (1 - ease(abs(d), wide * .7, wide * 1.05 + .08)))[:, None])
        s.save('submucosa', base, rgb('#e3c8c6'))
    if 'fat' in only:
        from fat import PAPER, STRIP, lobes
        both, V = curves(Wall()), np.load(f'{TMP}/vessels.npz')
        big = np.concatenate([dense(V[f'path{i}']) for i, k in zip(V['ids'], V['kinds']) if k != 'nerve'])
        w = SIDE
        h = int(np.ceil(w * PAPER[1] / PAPER[0] / 4) * 4)
        im, film = np.tile(lin(rgb('#dc9f62')), (h, w, 1)), np.tile(lin(rgb('#fff6f1')), (h, w, 1))
        for name, (c, reach, belt, _, ends, low) in STRIP.items():
            x, y = np.arange(w), np.arange(int((low - 2.8) / PAPER[1] * h), min(int((low + reach + 1) / PAPER[1] * h), h))
            X, Y = np.meshgrid((x + .5) / w * PAPER[0] + ends[0] - .5, (y + .5) / h * PAPER[1] - low)
            q = both[c].at(X.ravel(), Y.ravel())
            h1, h2, h3 = lobes(q)
            tone = .45 * h1 + .33 * h2 + .22 * h3
            base = mix(lin(rgb('#b0602f')), lin(rgb('#eaa75f')), ease(tone, .12, .80)[:, None]) * (1 + .10 * noise(q, 9, 111) + .06 * noise(q, 2.6, 112))[:, None]
            base = mix(base, lin(rgb('#f3c883')), .45 * ease(noise(q, 6, 113) + .8 * (tone - .7), .1, 1.2)[:, None])
            base = mix(base, lin(rgb('#cf7a4c')), .30 * ease(noise(q, 11, 114), .2, 1.2)[:, None])
            for over, seed, wide, ink in ((12., 115, .17, .80), (6.5, 116, .10, .62), (3.4, 117, .06, .35)):      # its own small vessels, winding
                d = cells(q, over, seed, over * .55)
                some = ink * ease(noise(q, over * .8, seed + 9), -.5, .5)
                base = mix(base, lin(rgb('#a4262c')), (some * (1 - ease(d, wide * .55, wide + .09)))[:, None])
            d, i = cKDTree(big[:, :3]).query(q, k=6, distance_upper_bound=7)
            gap = (d - np.append(big[:, 3], 0)[np.minimum(i, len(big))]).min(1)
            base = base * (1 - .50 * np.exp(-(np.clip(gap, 0, 9) / 1.0) ** 1.4))[:, None] ** np.array([.7, 1.1, 1.2])
            im[y[0]:y[-1] + 1] = base.reshape(len(y), w, 3)
            # the clear membrane: on white, only what is drawn shows: small vessels, and grains of fat along the large ones
            veil = np.tile(lin(rgb('#fff6f1')), (len(q), 1))
            grains = ease(tone + .5 * noise(q, 5, 121) + 1.1 * np.exp(-(np.clip(gap, 0, 9) / 2.4) ** 2), .85, 1.5) * ease(noise(q, 3, 122), -.9, .4)
            veil = mix(veil, base, (.85 * grains)[:, None])
            for over, seed, wide, ink in ((9., 118, .13, .75), (4.5, 119, .08, .5)):
                d = cells(q, over, seed, over * .5)
                veil = mix(veil, lin(rgb('#a8343c')), (ink * ease(noise(q, over * .8, seed + 9), -.8, .3) * (1 - ease(d, wide * .55, wide + .09)))[:, None])
            film[y[0]:y[-1] + 1] = veil.reshape(len(y), w, 3)
        im[:3] = lin(rgb('#dc9f62'))
        Image.fromarray((srgb(im[::-1]).clip(0, 1) * 255 + .5).astype(np.uint8)).save(f'{TMP}/fat.png')
        film = Image.fromarray((srgb(film[::-1]).clip(0, 1) * 255 + .5).astype(np.uint8))
        film.resize((w // 2, h // 2), Image.LANCZOS).save(f'{TMP}/film.png')
        print('fat', w, 'x', h)
    if 'lining' in only:
        keep, e, ff = D['keep'], D['e'], D['f']
        up = lambda x: np.concatenate([x[keep], (x[keep][e[:, 0]] + x[keep][e[:, 1]]) / 2])
        s = Sheet([up(C[k]) for k in names[:2]], [ff[(up(C[k + '-on'].astype(float)) > .99)[ff].all(1)] for k in names[:2]], high)
        q, h, w = s.at(D['p']), s.at(D['h']), s.at(up(np.where(way > 0, way, 210)))
        cardia = s.at(up(np.where(zone == 2, 99, F['from_cardia'])))
        at = [30, 75, 125, 158, 205]
        top = np.stack([np.interp(w, at, [lin(rgb(c))[k] for c in ('#d89b91', '#d5948b', '#d28e85', '#cb857b', '#c67d7a')]) for k in range(3)], 1)
        low = np.stack([np.interp(w, at, [lin(rgb(c))[k] for c in ('#b97770', '#b8746c', '#b56e67', '#bd7a70', '#b8706a')]) for k in range(3)], 1)
        up_there = ease(h + .35 * noise(q, 4, 101), .1, 2.3) * (1 - ease(w, 150, 170)) + (.55 + .35 * noise(q, 9, 102)) * ease(w, 150, 170)
        base = mix(low, top, np.clip(up_there, 0, 1)[:, None])
        base = base * (1 + .10 * noise(q, 12, 103) + .07 * noise(q, 3.2, 104) + .05 * noise(q, 1.2, 105))[:, None]
        base = mix(base, lin(rgb('#b0594e')), .97 * (1 - ease(cardia, 1, 16))[:, None])
        flush = ease(noise(q, 6.5, 106) + .5 * noise(q, 2.2, 107), .35, 1.3)
        base = mix(base, lin(rgb('#a8433f')), .30 * flush[:, None])
        base = mix(base, lin(rgb('#9c3d3c')), (.22 * (1 - ease(cells(q, 2.6, 108, .8), .03, .22)))[:, None])                             # the fields of the lining, 1 to 6 mm wide, faintly
        s.save('lining', base, rgb('#cf9088'))


if __name__ == '__main__':
    main()
