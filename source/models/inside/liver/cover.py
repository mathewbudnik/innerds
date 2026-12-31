"""Step 6 of the liver: ligaments, capsule, the sheath at the gate and the shreds on the bare area.

    python3 models/inside/liver/cover.py        writes tmp/cover.npz

The lines on the skin come from look.md (section 4) and are approximate; heights after measured ligaments (section 2). Thin sheets are single skins, with a bead
along each cut edge. Lengths in mm.
"""
import sys, time
import numpy as np
import scipy.ndimage as nd
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from blocks import Box, TMP, blur, capsules, ease, mix, surface, thin, unit, used
from plan import FALCIFORM, LEFT_TIP, LOWER_LEAF, RIGHT_TIP, UPPER_LEAF, VENOSUM, curve, noise
from room import load, slope, snapped
from tubes import Trees

LEFT = np.array([1., 0, 0])
FILM = .5                                                                    # how far the film lies above the skin; in life it is .07 mm thick
CORD = unit(np.array([.42, -.66, -.62]))                                     # the way the free edge with its cord leaves the liver
rng = np.random.default_rng(21)
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)


# ------------------------------------------------------------------ ropes and sheets
def rope(p, r, n=8, caps=True):
    """The skin of a cord through points p, half as wide as r: points, normals, triangles, and which triangles close its two ends."""
    p, r = np.asarray(p, float), np.broadcast_to(np.asarray(r, float), len(p))
    t = unit(np.gradient(p, axis=0))
    u, frames = np.cross(t[0], [.31, .52, .79]), []
    for k in range(len(p)):
        u = unit(u - (u @ t[k]) * t[k])
        frames.append(u)
    u = np.array(frames)
    w = np.cross(t, u)
    a = np.arange(n) / n * 2 * np.pi
    ring = u[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None]
    v, m = (p[:, None] + ring * r[:, None, None]).reshape(-1, 3), ring.reshape(-1, 3)
    i, j = (x.ravel() for x in np.meshgrid(np.arange(len(p) - 1), np.arange(n), indexing='ij'))
    a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n
    f, cap = [np.stack([a, b, d], 1), np.stack([a, d, c], 1)], np.zeros(2 * len(a), bool)
    if caps:
        k, at = np.arange(n), len(v)
        for end, way in ((0, -1), (len(p) - 1, 1)):
            v = np.concatenate([v, p[end] + ring[end] * r[end], p[[end]]])
            m = np.concatenate([m, np.repeat(way * t[[end]], n + 1, 0)])
            q = np.stack([at + k, at + (k + 1) % n, np.full(n, at + n)], 1)
            f.append(q if way > 0 else q[:, ::-1])
            at += n + 1
        cap = np.r_[cap, np.ones(2 * n, bool)]
    return v, m, np.concatenate(f), cap


def frayed(p, t, u, r, n):
    """The torn end of a cord at p, looking along t: a low, uneven dome of cut fibers with a soft edge. Points, normals, triangles."""
    w = np.cross(t, u)
    a = np.arange(n) / n * 2 * np.pi
    ring = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w
    V, N = [p + ring * r], [unit(ring + .35 * t)]
    for far, up in ((.93, .28), (.72, .45), (.45, .55), (.2, .5)):
        q = p + ring * (r * far * (1 + .05 * np.sin(5 * a + 9 * far)))[:, None]
        V.append(q + t * (r * up * .5 + .22 * r * noise(q, .9, 3))[:, None])
        N.append(unit(t + ring * .5 * far + .5 * np.stack([noise(q, .8, k) for k in (11, 12, 13)], 1)))
    V, N = np.concatenate([*V, [p + t * r * .24]]), np.concatenate([*N, [t]])
    i, j = (x.ravel() for x in np.meshgrid(np.arange(4), np.arange(n), indexing='ij'))
    a, b = i * n + j, i * n + (j + 1) % n
    f = np.concatenate([np.stack([a, b, b + n], 1), np.stack([a, b + n, a + n], 1), np.stack([4 * n + np.arange(n), 4 * n + (np.arange(n) + 1) % n, np.full(n, 5 * n)], 1)])
    return V, N, f


def fold(base, way, high, wave, rows):
    """A sheet that stands on the line `base` and reaches `high` along `way`, with rows of points at these shares of its height: points, normals, triangles, and
    its free edge."""
    t = unit(np.gradient(base, axis=0))
    across = unit(np.cross(t, way))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base, axis=0), axis=1))]
    k = np.asarray(rows)
    rows = len(k)
    p = base[:, None] + way[:, None] * (high[:, None] * k[None])[..., None] + across[:, None] * (wave(s) [:, None] * k[None] ** 1.6)[..., None]
    n = unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))
    i, j = (x.ravel() for x in np.meshgrid(np.arange(len(base) - 1), np.arange(rows - 1), indexing='ij'))
    a = i * rows + j
    f = np.concatenate([np.stack([a, a + rows, a + rows + 1], 1), np.stack([a, a + rows + 1, a + 1], 1)])
    return p.reshape(-1, 3), n.reshape(-1, 3), f, p[:, -1]


def bead(keep, name, line, r):
    """The cut edge of a sheet: a soft, thin bead along it."""
    q = nd.gaussian_filter1d(line, 1.2, axis=0, mode='nearest')
    q[0], q[-1] = line[0], line[-1]                                          # where two sheets meet, their edges meet too
    p = curve(q, 1.1)
    v, n, f, _ = rope(p, r * (1 + .2 * noise(p, 5, 8)), 5)
    keep(name, v, n, thin(v, n, f, .05, .3))


def edges(v, f):
    """The free edge of an open sheet as closed lines, longest first."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    rim, cnt = np.unique(e, axis=0, return_counts=True)
    follow = {}
    for a, b in rim[cnt == 1]:
        follow.setdefault(a, []).append(b); follow.setdefault(b, []).append(a)
    left, out = set(follow), []
    while left:
        way = [left.pop()]
        while q := [x for x in follow[way[-1]] if x in left]:
            way.append(q[0]); left.discard(q[0])
        out.append(v[way + way[:1]])
    return sorted(out, key=len, reverse=True)


# ------------------------------------------------------------------ the bare area
class Bare:
    """Its outline: between the two leaves of the coronary ligament and the cava, seen from behind."""

    def __init__(self, box, W):
        upper, lower = snapped(box, W, curve(UPPER_LEAF, 2.)), snapped(box, W, curve(LOWER_LEAF, 2.))
        self.upper, self.lower = upper, lower
        up = np.cross(unit(slope(box, W, lower, 2.)), unit(np.gradient(lower, axis=0)))
        self.up = up * np.sign(np.einsum('ij,ij->i', up, upper.mean(0) - lower))[:, None]      # from the lower leaf up along the skin
        w = unit(np.array([-.28, .84, .46]))                                 # the way most of it looks
        self.w, self.u = w, unit(np.cross([0, 0, 1.], w))
        self.v = np.cross(w, self.u)
        ring = np.concatenate([upper, lower[::-1], [[-16, -104, 1113]]])       # on the third side the cava
        beside = np.array([(46., 1032), (46, 1001), (61, 1001), (67, 1013), (61, 1037), (51, 1067)])      # beside the cava, where the two leaves cross in this view
        q = np.stack([ring @ self.u, ring @ self.v], 1)
        self.lo, self.step = q.min(0) - 12, .5
        n = ((q.max(0) + 12 - self.lo) / self.step).astype(int) + 1
        im = Image.new('L', (int(n[0]), int(n[1])))
        for x in (q, beside):
            ImageDraw.Draw(im).polygon([tuple(p) for p in (x - self.lo) / self.step], fill=1)
        inside = np.asarray(im).T.astype(bool)
        self.d = nd.gaussian_filter((nd.distance_transform_edt(~inside) - nd.distance_transform_edt(inside)) * self.step, 2)

    def at(self, p, n):
        """How far points on the skin lie outside its edge (below 0: in it); n are their normals."""
        q = (np.stack([p @ self.u, p @ self.v], 1) - self.lo) / self.step
        d = nd.map_coordinates(self.d, q.T, order=1, mode='constant', cval=20.)
        j = cKDTree(self.lower).query(p)[1]
        below = -np.einsum('ij,ij->i', p - self.lower[j], self.up[j])
        return np.max([d - 1.5, below - 1.5, (-.3 - .3 * ease(p[:, 0], -50, -42) - n @ self.w) * 14, -132 - p[:, 1], p[:, 0] + 14], 0)      # not round to the front, nor beyond the cava


def main():
    box, W, C, z = load()
    out = {}

    def keep(name, v, n, f, **more):
        f, v, n = used(f, v, n)
        for q, x in dict(v=v, n=n, f=f, **more).items():
            out[f'{name}|{q}'] = x
        say(name, len(f))

    # the falciform ligament: a sail in front, a low fold over the top; its lower, free edge holds the round ligament
    base = snapped(box, W, curve(FALCIFORM, 1.5), -.4)
    base = nd.gaussian_filter1d(base, 2.2, axis=0, mode='nearest')
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base, axis=0), axis=1))]
    L = s[-1]
    t = unit(np.gradient(base, axis=0))
    m = nd.gaussian_filter1d(unit(slope(box, W, snapped(box, W, base, 3.), 2.)), 7, axis=0, mode='nearest')
    m = unit(m - np.einsum('ij,ij->i', m, t)[:, None] * t)
    side = unit(np.cross(t, m))
    side *= np.sign(side @ LEFT)[:, None]
    lean = np.radians(np.interp(s, [0, 30, 80, L], [38, 40, 34, 20]))[:, None]
    way = unit(mix(np.repeat(CORD[None], len(s), 0), np.cos(lean) * m + np.sin(lean) * side, ease(s, 0, 70)[:, None]))
    high = np.interp(s, [0, 12, 28, 48, 66, 84, 104, L - 8, L], [44, 47.5, 50, 45, 33, 19, 11.5, 9.5, 9])
    high = nd.gaussian_filter1d(high, 5, mode='nearest') * (1 + .03 * noise(np.stack([s, 0 * s, 0 * s], 1), 14, 3))
    wave = lambda s: 1.8 * np.sin(s / 17 + .8) * ease(s, 4, 40) * ease(L - s, 0, 25)
    at = np.r_[0:6, 6:len(s) - 2:2, len(s) - 1]                               # close rows at its foot and beside the cord, where the shade of the neighbors lies: it should not reach far into the sheet
    v, n, f, edge = fold(base, way, high, wave, [0, .03, .07, .13, .22, .34, .48, .64, .8, .92, .97, 1])
    v, n = (x.reshape(len(s), 12, 3)[at] for x in (v, n))
    i, j = (x.ravel() for x in np.meshgrid(np.arange(len(at) - 1), np.arange(11), indexing='ij'))
    i = i * 12 + j
    keep('falciform', v.reshape(-1, 3), n.reshape(-1, 3), np.concatenate([np.stack([i, i + 12, i + 13], 1), np.stack([i, i + 13, i + 1], 1)]))
    bead(keep, 'falciform-edge', edge[np.linalg.norm(edge - edge[0], axis=1) > 3.6], .36)
    say('falciform: base', round(L), 'mm; free edge', round(high[0]), 'mm; widest', round(high.max()), 'narrowest', round(high[s < L - 10].min()))

    back = base[-1], way[-1], high[-1]                                       # here its two layers part: the right one goes on as the coronary ligament, the left one as the left triangular ligament

    # the round ligament in that edge, on into its cleft and up to the end of the left portal vein; from there the cord behind it
    cord = z['cord']
    tip = base[0] + CORD * (high[0] + 1.6)                                   # a little beyond the sheet, or that would cut through its end
    meet = np.array([5.2, -155.4, 1131.2])                                   # on the under side of the vein's end
    p = curve(np.concatenate([[tip, tip * .6 + base[0] * .4, base[0] + CORD * 7], cord[(cord[:, 1] > base[0, 1] + 4) & (cord[:, 1] < -153)][::7], [[5, -152.4, 1121.5]], [meet]]), 1.8)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    r = np.interp(s, [0, high[0] - 6, high[0] + 8, s[-1] - 8, s[-1]], [3.3, 3.0, 2.15, 2.1, 1.6]) * (1 + .09 * noise(p, 5, 2))
    p = p + .5 * np.stack([noise(p, 8, k) for k in (4, 5, 6)], 1) * ease(high[0] - s, 0, 12)[:, None]
    v, n, f, cap = rope(p, r, 18)
    t = unit(p[0] - p[1])
    u = unit(v[0] - p[0])
    f, cap = f[~cap], cap[~cap]
    v1, n1, f1 = frayed(p[0], t, unit(u - (u @ t) * t), r[0], 18)
    v, n, f, cap = np.concatenate([v, v1]), np.concatenate([n, n1]), np.concatenate([f, f1 + len(v)]), np.r_[cap, np.ones(len(f1), bool)]
    for q, x in dict(v=v, n=n, f=f, c=cap).items():
        out[f'round|{q}'] = x
    say('round ligament', len(f), 'length', round(s[-1]), 'mm')
    p2 = snapped(box, W, curve(VENOSUM, 1.8), 1.25)
    p2 = mix(snapped(box, W, p2, -1.8), p2, ease(np.arange(len(p2)), 1, 8)[:, None])      # it comes to the surface little by little
    p2 = nd.gaussian_filter1d(np.concatenate([curve(np.array([meet, (6.4, -146.5, 1129.5), (7.7, -136, 1124.5), p2[2]]), 1.8), p2[3:]]), 1.2, axis=0, mode='nearest')      # out of the liver and into its groove
    p2[0] = meet
    v, n, f, cap = rope(p2, np.interp(np.arange(len(p2)), [0, 4, len(p2) - 1], [1.6, 1.4, 1.15]) * (1 + .1 * noise(p2, 4, 9)), 9)
    for q, x in dict(v=v, n=n, f=f, c=cap).items():
        out[f'venosum|{q}'] = x

    # the coronary ligament's two leaves, and the triangular ligament at each end
    bare = Bare(box, W)
    middle = (bare.upper.mean(0) + bare.lower.mean(0)) / 2
    # one sheet: the upper leaf and the left triangular ligament start where the falciform ligament ends, and the right one grows out of the point where the leaves meet
    corner = snapped(box, W, np.array([RIGHT_TIP[0]], float), -.4)[0]
    parts = {'right': (RIGHT_TIP, 9.9, [1, 1, 1, 1]), 'upper': (UPPER_LEAF, 9.5, [.95, 1, 1, 1.04]), 'lower': (LOWER_LEAF, 9., [.35, 1, 1, 1.1]), 'left': (LEFT_TIP, 13., [.69, 1, .8, .08])}
    tip = None
    for k, (name, (line, tall, ends)) in enumerate(parts.items()):
        base = nd.gaussian_filter1d(snapped(box, W, curve(line, 2.2), -.4), 1.2, axis=0, mode='nearest')
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base, axis=0), axis=1))]
        first = {'upper': back, 'left': back, 'right': (corner, None, None)}.get(name)
        last = tip if name in ('upper', 'lower') else None
        at0, at1 = 1 - ease(s, 0, 14), 1 - ease(s[-1] - s, 0, 14)            # near its ends it goes over into its neighbor
        for joint, near, end in ((first, at0, 0), (last, at1, -1)):
            if joint:
                base = base + (joint[0] - base[end]) * near[:, None]
        t = unit(np.gradient(base, axis=0))
        m = nd.gaussian_filter1d(unit(slope(box, W, snapped(box, W, base, 2.), 2.)), 3, axis=0, mode='nearest')
        m = unit(m - np.einsum('ij,ij->i', m, t)[:, None] * t)
        off = np.cross(t, m)
        if name in ('upper', 'lower'):                                       # they lean away from the bare area
            off *= np.sign(np.einsum('ij,ij->i', off, base - middle))[:, None]
            way = unit(m + .55 * off)
        else:
            way = unit(m + .3 * off * np.sign((off @ np.array([0, 1., 0])).mean()))
        way = unit(nd.gaussian_filter1d(way, 3.5, axis=0, mode='nearest'))
        high = tall * np.interp(s / s[-1], [0, .2, .7, 1], ends)
        high = nd.gaussian_filter1d(high, 2, mode='nearest') * (1 + .06 * noise(base, 13, 4))
        if name == 'right':                                                  # its free edge comes down to the liver in a round bow, not in a needle
            high = tall * np.sqrt(1 - (.999 * s / s[-1]) ** 2)
        for joint, near in ((first, at0), (last, at1)):
            if joint and joint[1] is not None:
                way, high = unit(mix(way, joint[1], near[:, None])), mix(high, joint[2], near)
        if name == 'right':
            tip = corner, way[0], high[0]
        v, n, f, edge = fold(base, way, high, lambda s: 1.3 * np.sin(s / 7.5 + k) * (1 - at0) * (1 - at1), [0, .12, .3, .6, .9, 1])
        keep(f'coronary-{name}', v, n, f)
        bead(keep, f'coronary-{name}-edge', edge, .3)
        say(name, round(s[-1]), 'mm long', round(high.max(), 1), 'high')

    # the capsule: a film over the front and the top, down to the front edge and back to the ligament
    g = 1.6
    coarse = Box(box.lo, box.lo + (np.array(box.n) - 1) * box.h, g)
    F = coarse.like(blur(W, 1.6, box.h), box)
    v, n, f, _ = surface(coarse, [F - FILM - .15])
    n1 = unit(slope(box, blur(W, 5., box.h), v, 3.))
    d = n1 @ unit(np.array([-.3, -.42, .86])) + .3                           # round the front edge to just behind it, so that no end shows in front
    b = bare.at(v, n1)
    d = np.min([d * 14, np.minimum(b, 12.) - .6, box.at(z['G'].astype(np.float32), v) - 1.6, cKDTree(p).query(v)[0] - 3.4], 0)
    from skins import split
    v, f, low = split(v, f, -d)
    f = f[low]
    # the largest sheet alone
    lab = connected_components(coo_matrix((np.ones(3 * len(f)), (f.ravel(), np.roll(f, 1, 1).ravel())), shape=(len(v),) * 2), directed=False)[1]
    f = f[lab[f[:, 0]] == np.bincount(lab[f[:, 0]]).argmax()]
    n = unit(slope(box, W, v, 1.))
    f = thin(v, n, f, .10, .14)
    keep('capsule', v, n, f)

    # the sheath at the gate: the film runs inward round vein, artery and duct
    T = Trees()
    i = np.flatnonzero((T.up >= 0) & np.isin(T.kind, [0, 1, 2]) & (T.r > 1.5) & (T.p[:, 2] > 1080) & (T.p[:, 2] < 1118) & (T.p[:, 0] < -5))
    a, b_ = T.p[T.up[i]], T.p[i]
    spot = Box(np.minimum(a, b_).min(0) - 9, np.maximum(a, b_).max(0) + 9, .8)
    X = np.stack(np.broadcast_arrays(*(spot.axis(k) for k in range(3))), -1)
    up = ease(X[..., 2], 1088, 1100).astype(np.float32)                      # one sleeve above; below it parts and lies close to each vessel
    S = [capsules(spot, a, b_, T.r[T.up[i]], T.r[i], k)[0] for k in (6., 2.5)]
    S = mix(blur(S[1], 1.2, .8) - .5, blur(S[0], 1.6, .8) - 1.4, up)
    low = 1088.5 + 1.2 * np.sin(X[..., 0] / 3.6) + .9 * np.sin(X[..., 1] / 4.1 + 1) - X[..., 2]
    w = box.at(W, X.reshape(-1, 3)).reshape(S.shape)
    v, n, f, code = surface(spot, [S, low.astype(np.float32), (-.4 - w).astype(np.float32)])
    f = f[code[f[:, 0]] == 0]
    f, v, n = used(f, v, n)
    lab = connected_components(coo_matrix((np.ones(3 * len(f)), (f.ravel(), np.roll(f, 1, 1).ravel())), shape=(len(v),) * 2), directed=False)[1]
    f = f[lab[f[:, 0]] == np.bincount(lab[f[:, 0]]).argmax()]
    rims = [x for x in edges(v, f) if len(x) > 12 and np.ptp(x[:, 2]) < 6 and x[:, 2].mean() < 1092]
    f = thin(v, n, f, .08, .12)
    keep('sheath', v, n, f)
    for k, line in enumerate(rims):
        line = nd.gaussian_filter1d(line[:-1], 1.5, axis=0, mode='wrap')[::2]
        keep(f'sheath-edge-{k}', *rope(np.concatenate([line, line[:1]]), .2, 5, False)[:3])

    # shreds of loose tissue on the bare area
    V, N, Fs, at = [], [], [], 0
    lo, hi = bare.upper.min(0), bare.lower.max(0)
    spots = []
    while len(spots) < 74:                                                    # most of them where the folds leave the liver and beside the cava
        q = rng.uniform([-104, -100, 1098], [-22, -40, 1172])
        q = snapped(box, W, q[None])
        if z['lab'][tuple(np.round(box.spot(q[0])).astype(int))] in (0, 8) and (deep := -bare.at(q, unit(slope(box, W, q)))[0]) > 1.2 and all(((q[0] - x) ** 2).sum() > 9 for x in spots):
            if rng.random() < .04 + np.exp(-(deep - 1.2) / 3) + np.exp(-(-24 - q[0, 0]) / 7):
                spots.append(q[0])
    for q in spots:
        m = unit(slope(box, W, q[None]))[0]
        a = unit(np.cross(m, rng.normal(size=3)))
        long, k = rng.uniform(3, 10), 7
        x = np.linspace(-.5, .5, k)
        bow = rng.uniform(-.25, .25)
        line = q + a * (x * long)[:, None] + np.cross(m, a) * (bow * long * (x ** 2 - .1) + rng.normal(0, .3, k))[:, None]
        if (box.at((z['lab'] == 8).astype(np.float32), snapped(box, W, line, -1.6)) < .5).any():      # they ride with segment 7: none may hang over its edge
            continue
        line = snapped(box, W, line, .12) + m * (np.abs(rng.normal(0, .22, k)) * (np.abs(x) < .4))[:, None]
        v, n, f, _ = rope(line, rng.uniform(.07, .19) * np.sqrt((1.05 - (2 * x) ** 2).clip(.03)), 3, False)
        V.append(v); N.append(n); Fs.append(f + at); at += len(v)
    keep('shreds', np.concatenate(V), np.concatenate(N), np.concatenate(Fs))
    np.savez_compressed(f'{TMP}/cover.npz', **out)


if __name__ == '__main__':
    main()
