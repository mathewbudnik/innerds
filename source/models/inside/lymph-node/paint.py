"""The two pictures of the node:  python3 models/inside/lymph-node/paint.py [cut] [skin] [--half]     writes tmp/cut.png and tmp/skin.png

cut.png   the face of the cut, both halves alike. The borders come from the blocks of numbers (fields.py); the grain, the cells and the finest channels are drawn by rule.
skin.png  the outside, seen square on from the front (left) and from the back (right), each unrolled round the y axis."""
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from fields import H, LO, N, P
from mesh import TMP, ease, noise, smooth_line, unit
from plan import body, far, off_hilum, onto

HALF = '--half' in sys.argv
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
CODE = {                                                                     # a code in one family of tans and roses; gentle: in life the eye cannot tell these zones
    'capsule': '#efd8b8', 'trabeculae': '#f1dfc4', 'sinus': '#572d27', 'follicles': '#bb7a6c', 'mantle': '#a4605a', 'center': '#f3d9bd', 'cortex': '#dcb399', 'paracortex': '#cf957a', 'medullary-cords': '#a5665a'}


def grain(shape, wide, seed):
    g = nd.gaussian_filter(np.random.default_rng(seed).normal(size=shape).astype(np.float32), wide, mode='wrap')
    return g / g.std()


def cut():
    w, h = (1024, 725) if HALF else (2048, 1449)
    px = 13 / w                                                              # mm in one dot
    x = (np.arange(w) + .5) * px - 6.5
    z = 9.2 - (np.arange(h) + .5) * 9.2 / h - 4.6
    X, Z = np.meshgrid(x, z)
    f = np.load(f'{TMP}/face-back.npz')
    soft = lambda a, o=1: nd.map_coordinates(nd.gaussian_filter(a, .55) if o == 1 else a, [(X - LO[0]) / H, (Z - LO[2]) / H], order=o, mode='nearest')
    t = {k: soft(f[k]) for k in f.files}
    k = px / .0127                                                           # how large a dot is against the half size picture
    fine, small, mid, broad = (grain(X.shape, s / k / 2, i) for i, s in enumerate((.9, 1.6, 5, 22)))
    picture = np.empty(X.shape + (3,))
    picture[:] = rgb(CODE['medullary-cords'])
    over = lambda a, edge=.004: np.clip(.5 - a / edge / 2, 0, 1)[..., None]
    lay = lambda col, a: picture.__setitem__(slice(None), picture * (1 - a) + col * a)
    shade = lambda col, v: np.clip(rgb(CODE[col]) * (1 + np.asarray(v)[..., None] * [.9, 1, 1.05]), 0, 1)
    # ---- cords: dark and crowded, with finer channels than the model can carry
    lanes = nd.gaussian_filter(np.random.default_rng(31).normal(size=X.shape), 2.6 / k)
    lanes /= lanes.std()
    vein = np.exp(-(lanes / .16) ** 2) * (grain(X.shape, 6 / k, 32) > .1)
    picture = shade('medullary-cords', .10 * fine + .06 * small + .07 * mid - .32 * nd.gaussian_filter(vein.astype(float), .6))
    # ---- cortex
    lay(shade('cortex', .065 * fine + .045 * small + .035 * mid + .03 * broad), over(t['cortex']))
    # ---- paracortex: a little looser, paler in the middle of each lump, dotted with the cut ends of small venules
    lump = t['lump']
    lay(shade('paracortex', .075 * fine + .06 * small + .03 * mid + .10 * ease(-lump, .04, .27) - .09 * np.exp(-((lump + .02) / .05) ** 2)), over(t['paracortex']))
    r = np.random.default_rng(9)
    inside = np.argwhere((t['paracortex'] < -.05) & (lump > -.22))
    dots = []
    for i, j in inside[r.permutation(len(inside))[:6000]]:
        if all((i - a) ** 2 + (j - b) ** 2 > (.13 / px) ** 2 for a, b in dots):
            dots.append((i, j))
    for i, j in dots[:170]:
        n = int(.05 / px) + 2
        s = np.s_[max(i - n, 0):i + n + 1, max(j - n, 0):j + n + 1]
        a, st = r.uniform(0, np.pi), r.uniform(1, 2.1)
        dy, dx = (np.mgrid[s] - np.array([i, j])[:, None, None]) * px
        u, q = (dx * np.cos(a) + dy * np.sin(a)) / st, -dx * np.sin(a) + dy * np.cos(a)
        d = np.hypot(u, q)
        ring, bore = np.clip((.017 - d) / px + .5, 0, 1)[..., None], np.clip((.006 - d) / px + .5, 0, 1)[..., None]
        picture[s] = picture[s] * (1 - ring) + rgb('#eec9a0') * ring
        picture[s] = picture[s] * (1 - bore) + rgb('#7a3a30') * bore
    # ---- follicles
    fol = t['follicles']
    base = shade('follicles', .10 * fine + .05 * small + .03 * mid - .10 * np.exp(-((fol + .015) / .03) ** 2))
    lay(base, over(fol))
    lit = []
    for m in range(int(P['row'])):
        c = P['at'][m] + P['inward'][m] * (.12 + P['long'][m] / 2)
        u = unit(P['inward'][m][[0, 2]])
        dx, dz = X - c[0], Z - c[2]
        s, q = dx * u[0] + dz * u[1], dx * u[1] - dz * u[0]                  # s: how far toward the middle of the node
        a, b = P['wide'][m] / 2, P['long'][m] / 2
        rho = np.hypot(q / a, s / b)
        if not P['center'][m]:
            near = (ease(-rho, -.75, -.1) * .12)[..., None] * over(fol)
            lay(rgb('#cf9583'), near * 1.6)
            continue
        q1, s1 = q / (a * .62), (s - .10 * b) / (b * .60)                    # the center, nearer to the deep end: the mantle is thicker toward the capsule
        rc = np.hypot(q1, s1) + .05 * mid * .5
        mantle = over(fol) * (rho < 1.3)[..., None] * (ease(rc, .80, 1.12) * (1 - .55 * ease(rho, .82, 1.0)))[..., None]
        lay(shade('mantle', .13 * fine + .08 * small), mantle)
        core = over(fol) * (1 - ease(rc, .84, 1.08))[..., None]
        two = ease(s1, -.35, .45)                                            # deeper toward the middle of the node: the dark zone
        col = shade('center', .06 * fine + .06 * small)
        lay(col * (1 - .20 * two[..., None] * [.7, 1, 1.1]), core)
    # ---- capsule and trabeculae: fibers along them
    d = t['d']
    ang = np.arctan2(Z / 4, X / 6)
    streak = noise(np.stack([d * 60, ang * 9, 0 * d], -1), 1.6, 3) + .6 * noise(np.stack([d * 130, ang * 22, 0 * d], -1), 1.5, 5)
    lay(shade('capsule', .10 * streak + .02 * fine - .10 * ease(-d, -.02, .0)), over(t['capsule']))
    lay(shade('trabeculae', .05 * small + .03 * fine), over(t['trabeculae'] + .002))
    # ---- soft shade where tissue borders on a channel
    s = t['sinus']
    picture *= (1 - .26 * np.exp(-(s.clip(0) / .016) ** 2) * (s > 0))[..., None]
    # ---- sinuses: dark and wet, crossed by fine threads
    dark = shade('sinus', .20 * mid + .10 * small)
    web = np.abs(grain(X.shape, 1.7 / k, 51))
    thread = np.exp(-(web / .13) ** 2) * (grain(X.shape, 4 / k, 52) > -.2)
    dark = dark * (1 - .30 * thread[..., None]) + rgb('#c99a82') * .30 * thread[..., None]
    lay(dark, over(s))
    Image.fromarray((picture.clip(0, 1) * 255).round().astype(np.uint8)).save(f'{TMP}/cut.png')
    print('cut.png', picture.shape)


def spots(w):
    """The place on the outside for every dot of the picture of the skin: two round maps side by side."""
    g = (np.arange(w) + .5) / w * 2 - 1
    U, V = np.meshgrid(g / .94, -g / .94)
    rho = np.hypot(U, V)
    a = np.minimum(rho, 1.06) * np.pi / 2
    k = np.sin(a) / rho.clip(1e-6)
    d = np.stack([U * k, -np.cos(a), V * k], -1)                             # the direction, as on a ball; the front half
    return d, rho


def skin():
    w = 512 if HALF else 1024
    d, rho = spots(w // 2)
    maps = []
    for side in (-1, 1):
        q = d * [1, -side, 1] * [6, 3, 4]
        lo, hi = np.full(rho.shape, .3), np.full(rho.shape, 1.4)
        for _ in range(16):
            m = (lo + hi) / 2
            inside = body(q * m[..., None]) < 0
            lo, hi = np.where(inside, m, lo), np.where(inside, hi, m)
        p = np.stack([nd.zoom(q[..., k] * lo, 2, order=1, mode='nearest', grid_mode=True) for k in range(3)], -1)
        maps.append(p)
    p = np.concatenate(maps, 1)
    # ---- a tree of fine vessels, grown over the surface from the hilum
    r = np.random.default_rng(17)
    c = p[np.tile(rho.repeat(2, 0).repeat(2, 1), 2) < 1]
    c = c[r.permutation(len(c))]
    pick = []
    for q in c[:60000]:
        if not pick or np.min(((np.array(pick) - q) ** 2).sum(1)) > .21 ** 2:
            pick.append(q)
        if len(pick) >= 1500:
            break
    pts = np.array(pick)
    order = np.argsort(off_hilum(pts))
    pts = pts[order]
    keep = r.random(len(pts)) < .55 + .3 * noise(pts, 2.2, 9)
    pts = pts[keep]
    parent, way = np.full(len(pts), -1), np.zeros(len(pts))
    done = [0]
    left = list(range(1, len(pts)))
    while left:                                                              # each new spot joins where the way back to the hilum stays short
        D = np.linalg.norm(pts[left][:, None] - pts[done][None], axis=2) ** 1.5 + .06 * way[done][None]
        i, j = np.unravel_index(D.argmin(), D.shape)
        a, b = left[i], done[j]
        parent[a], way[a] = b, way[b] + np.linalg.norm(pts[a] - pts[b])
        done.append(a); left.pop(i)
    load = np.ones(len(pts))
    for a in done[::-1]:
        if parent[a] >= 0:
            load[parent[a]] += load[a]
    kids = [[] for _ in pts]
    for a in done[1:]:
        kids[parent[a]].append(a)
    main = [max(k, key=lambda a: load[a]) if k else -1 for k in kids]        # the way straight on
    for _ in range(3):                                                       # no sharp corners where a vessel goes on
        q = pts.copy()
        for a in done[1:]:
            if main[a] >= 0:
                q[a] = .5 * pts[a] + .25 * (pts[parent[a]] + pts[main[a]])
        pts = q
    line, rad = [], []
    size = lambda a: .0055 + .0042 * load[a] ** .42
    for a in done:                                                           # each vessel in one smooth line, from its fork to its tip, where it tapers off
        if a and main[parent[a]] == a:
            continue
        way = ([parent[a]] if a else []) + [a]
        while main[way[-1]] >= 0:
            way.append(main[way[-1]])
        if len(way) < 3:                                                     # a mere stub
            continue
        s = smooth_line(pts[way], .008)
        k = np.linspace(0, 1, len(s))
        s = s + .035 * np.stack([noise(s, .45, q) for q in (5, 6, 7)], 1) * np.sin(np.pi * k)[:, None]
        w = np.interp(k, np.linspace(0, 1, len(way)), [size(x) for x in way])
        line.append(onto(s)); rad.append(w * (1 - .8 * ease(k, .5, 1)))
    z = np.load(f'{TMP}/vessels.npz')
    for k in (x for x in z.files if x.startswith('skin')):                   # the two fine arteries that enter through the capsule, up to where they dive in
        s = smooth_line(z[k][::6], .008)
        line.append(onto(s)); rad.append(.026 * (1 - .8 * np.linspace(1, 0, len(s)) ** 2))
    line, rad = np.concatenate(line), np.concatenate(rad)
    near, i = cKDTree(line).query(p.reshape(-1, 3), distance_upper_bound=.2)
    near, i = near.reshape(p.shape[:2]), i.reshape(p.shape[:2]).clip(0, len(line) - 1)
    px = .012 if not HALF else .024
    red = np.clip((rad[i] - near) / px + .5, 0, 1)
    halo = np.exp(-(near / .05).clip(0, 9) ** 2) * np.clip(rad[i] / .03, 0, 1)
    # ---- the color: rosy where it is thick and full of blood, paler over the follicles that push up
    swell = np.zeros(p.shape[:2])
    for a, wide, on in zip(P['at'], P['wide'], P['center']):
        e = ((p - a) ** 2).sum(-1) / (wide * .62) ** 2
        swell = np.maximum(swell, np.exp(-e * 1.1) * (1 if on else .75))
    n1, n2, n3 = noise(p, 2.4, 1), noise(p, .8, 2), noise(p, .22, 3)
    rose = np.clip(.40 + .55 * n1 + .22 * n2 + .10 * n3 - .34 * swell, 0, 1)[..., None]
    col = rgb('#e9bba9') * (1 - rose) + rgb('#dc8a7f') * rose
    col = col * (1 - .30 * swell[..., None]) + rgb('#efc6ae') * .30 * swell[..., None]
    col *= 1 + .035 * noise(p, .09, 4)[..., None]
    col = col * (1 - .22 * halo[..., None]) + rgb('#d5615d') * .22 * halo[..., None]
    red = (red * (.30 + .34 * np.clip(rad[i] / .028, 0, 1)) * (.85 + .3 * noise(p, 1.4, 8)).clip(.5, 1))[..., None]
    col = col * (1 - red) + rgb('#b4322f') * red
    Image.fromarray((col.clip(0, 1) * 255).round().astype(np.uint8)).save(f'{TMP}/skin.png')
    print('skin.png', col.shape)


def fat():
    """The colors of living fat, from yellow to orange (three swatches of one photograph); shape.py gives every spot its place in it."""
    keys = np.stack([rgb(c) for c in ('#deae7e', '#e9b282', '#edaa80')])
    u, w = np.meshgrid(np.linspace(0, 1, 128), np.linspace(0, 1, 32))
    col = np.stack([np.interp(u, [0, .5, 1], keys[:, k]) for k in range(3)], -1)
    col = col + np.array([.05, -.055, -.05]) * (u - .5)[..., None] * .8                                 # farther apart than on that one spot, by eye
    low = ease(.55 - w, 0, .5)[..., None]                                                               # redder in the creases, where the fine vessels run; paler on the backs
    col = col * (1 - low) + col * np.array([.96, .84, .75]) * low + .05 * ease(w, .55, 1)[..., None]
    Image.fromarray((col.clip(0, 1) * 255).round().astype(np.uint8)).save(f'{TMP}/fat.png')


if __name__ == '__main__':
    todo = [a for a in sys.argv[1:] if not a.startswith('--')] or ['cut', 'skin', 'fat']
    for name in todo:
        {'cut': cut, 'skin': skin, 'fat': fat}[name]()
