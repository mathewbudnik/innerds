"""Step 7 of the liver: one lobule, about 80 times enlarged, its front third taken out as far as the vein in the middle.

    python3 models/inside/liver/lobule.py        writes tmp/lobule.npz

Drawn by rule after Piersol 1907, fig. 1444, with the sizes of look.md (section 2) times 80: 96 mm from corner to corner, 112 tall. Cells, plates and channels
are twice as large as that again, so that there are far fewer of them. Its own axes, mm: x to the right, y to the back, z up, the foot of the middle at 0.
"""
import time
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from blocks import TMP, ease, mix, unit, used
from cover import rope
from plan import curve, noise

TALL, STEP, START = 112., 27., 68.                                           # its height; the front stands up to here; the central vein begins here
CORNERS = [(0, 46.5), (58, 48.2), (122, 46), (183, 48), (239, 47.5), (301, 47.5)]      # degrees round from the front toward the right, distance from the middle
FULL, NO_VEIN = 2, 4                                                         # the corner with two arteries and two ducts, the one without a vein: in people corners are uneven (GD26)
ROW, BLOOD = 4.9, .66                                                        # from one channel to the next; half the width of a channel
CELL = 3.55
SEAL = .95                                                                   # so far from the blood a bile canaliculus ends
rng = np.random.default_rng(5)
t0 = time.time()
say = lambda *a: print(f'{time.time() - t0:5.0f} s ', *a, flush=True)
way = lambda deg: np.array([np.sin(np.radians(deg)), -np.cos(np.radians(deg)), 0.])
RIGHT, LEFT = CORNERS[1][0], CORNERS[-1][0] - 360
UP = np.array([0, 0, 1.])


def outline():
    """The sides, a little bowed, with soft corners: points round the block (x, y)."""
    c = np.array([r * way(a)[:2] for a, r in CORNERS])
    p = np.concatenate([[c[i], mix(c[i], c[(i + 1) % 6], .5) * 1.022] for i in range(6)])
    for _ in range(4):
        q = np.roll(p, -1, 0)
        p = np.stack([.75 * p + .25 * q, .25 * p + .75 * q], 1).reshape(-1, 2)
    return p


EDGE = outline()
ANGLE = np.degrees(np.arctan2(EDGE[:, 0], -EDGE[:, 1])) % 360
ORDER = np.argsort(ANGLE)
rim = lambda deg: np.interp(np.asarray(deg) % 360, ANGLE[ORDER], np.linalg.norm(EDGE[ORDER], axis=1), period=360)
vein_half = lambda z: np.interp(z, [-8, 0, STEP, START - 4, START], [4.2, 3.7, 3.0, 1.7, 1.0])


# ------------------------------------------------------------------ channels
def streams(at, place, gap, begin, last, step=.8):
    """Lines that run inward side by side and flow together where they come too close. at: start of each across the flow; place(targets, k): where lines are
    drawn to at step k; gap(k): mm for one unit across; begin: the step at which each starts. Gives lines as lists of (step, across)."""
    groups = [dict(m=[a], y=a, line=[], from_=b) for a, b in zip(at, begin)]
    out = []
    for k in range(last):
        live = [g for g in groups if g['from_'] <= k]
        for g in live:
            t = place(np.mean(g['m']), k)
            g['y'] += (t - g['y']) * (.4 if g['line'] else 1)
            g['line'].append((k, g['y'] + .35 / gap(k) * np.sin(k * step / 2.9 + 7 * g['m'][0])))
            g['steep'] = abs(g['line'][-1][1] - g['line'][-2][1]) * gap(k) / step if len(g['line']) > 1 else 0.
        i = 0
        while i + 1 < len(groups):
            a, b = groups[i], groups[i + 1]
            if a['from_'] <= k and b['from_'] <= k and (b['y'] - a['y']) * gap(k) / np.hypot(1, max(a['steep'], b['steep'])) < .74 * ROW * (1 if len(a['m']) + len(b['m']) < 9 else .8):
                big, small = (a, b) if len(a['m']) >= len(b['m']) else (b, a)
                end = [(k + 1 + j, mix(small['line'][-1][1], big['line'][-1][1], ease(j, -1, 4))) for j in range(4)]
                out.append(small['line'] + end + [(k + 5, None, big)])
                big['m'] = a['m'] + b['m']
                groups.pop(i + 1 if big is a else i)
            i += 1
    out += [g['line'] for g in groups]
    lines = []
    for l in out:                                                            # a side line ends in the one it joins
        if len(l[-1]) == 3:
            k, _, big = l.pop()
            y = dict(big['line']).get(k)
            if y is not None:
                l.append((k, y))
        lines.append(np.array(l, float))
    return lines


def links(lines, gap, every):
    """Short slanting channels from one line to the next."""
    out = []
    last = int(max(l[-1, 0] for l in lines))
    tab = np.full((len(lines), last + 1), np.nan)
    for i, l in enumerate(lines):
        tab[i, l[:, 0].astype(int)] = l[:, 1]
    for k in range(4, last - 7):
        here = np.flatnonzero(~np.isnan(tab[:, k]))
        here = here[np.argsort(tab[here, k])]
        for a, b in zip(here[:-1], here[1:]):
            d = (tab[b, k] - tab[a, k]) * gap(k)
            if rng.random() < .8 / every and 3.4 < d < 8:
                a, b = (a, b) if rng.random() < .5 else (b, a)
                if not np.isnan(tab[b, k + 5]):
                    out.append(np.array([(k, tab[a, k]), (k + 2.2, mix(tab[a, k], tab[b, k + 5], .42)), (k + 5, tab[b, k + 5])]))
    return out


def upright(U, seeds):
    """The channels on an upright cut face: from the rim (u = U) to the vein; as polylines of (u, v)."""
    last = int((U - 1.2) / .8)                                               # level at first; those above the vein turn down to it near the middle
    u = lambda k: U - .8 * k
    end = lambda v: v if v < START - 6 else START - 5 + (v - START + 6) * .06
    wander = [rng.uniform(0, 50) for _ in range(3)]
    place = lambda v, k: mix(end(v), v, ease(u(k), 1.5, 17 + .12 * (v - START))) + 1.5 * np.sin(u(k) / 6.3 + v / 9 + wander[0]) * ease(u(k), 2, 12)
    lines = streams(seeds, place, lambda k: 1., np.zeros(len(seeds), int), last)
    lines += links(lines, lambda k: 1., 12)
    out = []
    for l in lines:
        p = np.stack([U - .8 * l[:, 0], l[:, 1]], 1)
        out.append(p[p[:, 0] > np.maximum(vein_half(p[:, 1]) * (p[:, 1] < START) - .2, .6)])
    return [p for p in out if len(p) > 1]


def level():
    """The channels on a level cut: from the outline to the middle; polylines of (x, y)."""
    far = 48.
    n = int(round(np.linalg.norm(np.diff(EDGE, axis=0, append=EDGE[:1]), axis=1).sum() / ROW))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(EDGE[ORDER], axis=0, append=EDGE[ORDER][:1]), axis=1))]
    turn = np.r_[ANGLE[ORDER], ANGLE[ORDER][0] + 360]
    seeds = np.sort(np.interp((np.arange(n) + rng.uniform(-.16, .16, n)) * s[-1] / n % s[-1], s, turn))
    begin = np.ceil((far - rim(seeds) + .6) / .8).astype(int).clip(0)
    gap = lambda k: np.radians(1) * (far - .8 * k)
    place = lambda a, k: a + np.degrees(1.5 * np.sin((far - .8 * k) / 6.1 + a / 23) / max(far - .8 * k, 6)) * ease(far - .8 * k, 4, 14)
    lines = streams(seeds, place, gap, begin, int((far - 2.4) / .8))
    lines += links(lines, gap, 12)
    out = []
    for l in lines:
        r, a = far - .8 * l[:, 0], np.radians(l[:, 1])
        out.append(np.stack([r * np.sin(a), -r * np.cos(a)], 1))
    return out


# ------------------------------------------------------------------ cells
def cells(lines, keep, lo, hi, broad=None):
    """Cells between the channels. keep(q) tells which spots belong to the face. Gives middles, outlines (12 points each), the borders where two cells touch."""
    h = .2
    pts = np.concatenate([curve(l, .3) for l in lines if len(l) > 1])
    n = ((np.array(hi) - lo) / h).astype(int) + 1
    q = np.stack(np.meshgrid(*(np.arange(k) for k in n), indexing='ij'), -1).reshape(-1, 2) * h + lo
    D = cKDTree(pts).query(q, workers=3)[0]
    ok = (D > BLOOD) & keep(q)
    m = q[ok]
    seeds = m[rng.permutation(len(m))[:int(len(m) * h * h / (CELL * (ROW - 2 * BLOOD)))]]
    for _ in range(45):
        who = cKDTree(seeds).query(m, workers=3)[1]
        c = np.bincount(who, minlength=len(seeds)).clip(1)
        seeds = np.stack([np.bincount(who, m[:, k], len(seeds)) / c for k in (0, 1)], 1)
    who = cKDTree(seeds).query(m, workers=3)[1]
    size = np.bincount(who, minlength=len(seeds)) * h * h
    L = np.full(len(q), -1)
    L[ok] = who
    L = L.reshape(n)
    look = lambda p: L[tuple(np.round((p - lo) / h).astype(int).clip(0, n - 1).reshape(-1, 2).T)].reshape(p.shape[:-1])
    good = (size > 2.6) & (look(seeds) == np.arange(len(seeds)))
    a = (np.arange(12) / 12 + rng.random((len(seeds), 1)) / 12) * 2 * np.pi
    d = np.stack([np.cos(a), np.sin(a)], -1)
    r = np.arange(.3, 5.2, .1)
    hit = look(seeds[:, None, None] + d[:, :, None] * r[None, None, :, None]) != np.arange(len(seeds))[:, None, None]
    R = np.where(hit.any(2), r[hit.argmax(2)], 5.2) - .12
    R = np.minimum(R, 1.45 * np.median(R, 1)[:, None]).clip(.35)
    ring = seeds[:, None] + d * R[..., None]
    # where two of them touch
    pairs = {}
    for ax in (0, 1):
        A, B = (L[:-1], L[1:]) if ax == 0 else (L[:, :-1], L[:, 1:])
        i, j = np.nonzero((A != B) & (A >= 0) & (B >= 0))
        p = np.stack([i, j], 1) * h + lo + (np.array([.5, 0]) if ax == 0 else np.array([0, .5])) * h
        for x, y, z in zip(A[i, j], B[i, j], p):
            pairs.setdefault((min(x, y), max(x, y)), []).append(z)
    touch = []
    deep = nd.distance_transform_edt(np.pad(L >= 0, 1))[1:-1, 1:-1] * h      # how far it is to the blood, or to where the cells end
    for (x, y), p in pairs.items():
        p = np.array(p)
        if len(p) < 6 or not (good[x] and good[y]):
            continue
        c = p.mean(0)
        e = np.linalg.svd(p - c, full_matrices=False)[2][0]
        s = (p - c) @ e
        s = s[deep[tuple(np.round((p - lo) / h).astype(int).clip(0, n - 1).T)] > SEAL]      # toward the blood the gap between two cells is sealed: it stops before
        if len(s) > 2 and np.ptp(s) > .5:
            touch.append((c + e * s.min(), c + e * s.max()))
    # where three cells meet, the gaps between them join; one that joins no other is left out
    touch = np.array(touch).reshape(-1, 2, 2)
    ends = touch.reshape(-1, 2)
    i, j = cKDTree(ends).query_pairs(1.15, output_type='ndarray').T
    ok = i // 2 != j // 2
    m = len(ends)
    spot = connected_components(coo_matrix((np.ones(ok.sum()), (i[ok], j[ok])), shape=(m, m)), directed=False)[1]
    count = np.bincount(spot)
    ends = np.stack([np.bincount(spot, ends[:, k]) / count for k in (0, 1)], 1)[spot]
    net = connected_components(coo_matrix((np.ones(len(touch)), (spot[::2], spot[1::2])), shape=(m, m)), directed=False)[1][spot[::2]]
    touch = ends.reshape(-1, 2, 2)[(np.bincount(net)[net] > 2) & (spot[::2] != spot[1::2])]
    return seeds[good], ring[good], touch


class Face:
    """A cut face: where a spot (a, b) of it lies, c above it."""

    def __init__(self, o, a, b, c):
        self.o, self.a, self.b, self.c = (np.asarray(x, float) for x in (o, a, b, c))

    def at(self, q, c=0.):
        q = np.asarray(q, float)
        return self.o + q[..., :1] * self.a + q[..., 1:2] * self.b + (np.zeros(q.shape[:-1]) + c)[..., None] * self.c


class Heap:
    """Pieces of net that make up one shape."""

    def __init__(self):
        self.V, self.N, self.F, self.at = [], [], [], 0

    def add(self, v, n, f):
        self.V.append(v.reshape(-1, 3)); self.N.append(np.broadcast_to(n, v.shape).reshape(-1, 3)); self.F.append(np.asarray(f).reshape(-1, 3) + self.at)
        self.at += len(self.V[-1])

    def get(self):
        return np.concatenate(self.V), unit(np.concatenate(self.N)), np.concatenate(self.F)


def lay(face, lines, mid, ring, touch, out):
    """Cells with their nuclei, blood and bile on one face."""
    k = ring.shape[1]
    d = unit(ring - mid[:, None])
    bulge = rng.uniform(.06, .34, len(mid))
    v = np.concatenate([face.at(ring, -1.), face.at(mix(mid[:, None], ring, .84), -.10 + .3 * bulge[:, None]), face.at(mid, .02 + bulge)[:, None]], 1)
    side = d[..., :1] * face.a + d[..., 1:2] * face.b
    n = np.concatenate([.9 * side + .42 * face.c, .42 * side + .9 * face.c, np.repeat(face.c[None, None], len(mid), 0)], 1)
    j = np.arange(k)
    one = np.concatenate([np.stack([j, (j + 1) % k, k + (j + 1) % k], 1), np.stack([j, k + (j + 1) % k, k + j], 1), np.stack([k + j, k + (j + 1) % k, np.full(k, 2 * k)], 1)])
    f = one[None] + (np.arange(len(mid)) * (2 * k + 1))[:, None, None]
    if np.dot(np.cross(face.a, face.b), face.c) < 0:
        f = f[..., ::-1]
    out['cells'].add(v, n, f)
    # one round nucleus, in some cells two
    two = rng.random(len(mid)) < .2
    e = unit(rng.normal(size=(len(mid), 2)))
    q = np.concatenate([mid + .28 * e * ~two[:, None] + .78 * e * two[:, None], (mid - .78 * e)[two]])
    up = np.concatenate([bulge, bulge[two]]) * .8
    r = np.r_[np.where(two, .52, .62), np.full(two.sum(), .52)]
    a = np.arange(7) / 7 * 2 * np.pi
    o = np.stack([np.cos(a), np.sin(a)], -1)
    v = np.concatenate([face.at(q[:, None] + o[None] * r[:, None, None], up[:, None] - .12), face.at(q, up + .2)[:, None]], 1)
    side = o[:, :1] * face.a + o[:, 1:] * face.b
    n = np.repeat(np.concatenate([.8 * side + .6 * face.c, face.c[None]])[None], len(q), 0)
    j = np.arange(7)
    f = np.stack([j, (j + 1) % 7, np.full(7, 7)], 1)[None] + (np.arange(len(q)) * 8)[:, None, None]
    out['nuclei'].add(v, n, f if np.dot(np.cross(face.a, face.b), face.c) > 0 else f[..., ::-1])
    # blood: half round, on the floor of the channel
    for l in lines:
        if len(l) < 2:
            continue
        p = l[np.unique(np.round(np.linspace(0, len(l) - 1, max(int(np.linalg.norm(np.diff(l, axis=0), axis=1).sum() / 2.3), 1) + 1)).astype(int))]
        t = unit(np.gradient(p, axis=0))
        w = np.stack([-t[:, 1], t[:, 0]], 1)
        x, y = np.array([-1.25, -.55, .55, 1.25]) * BLOOD, np.array([-1.12, -.5, -.5, -1.12])
        v = face.at(p[:, None] + w[:, None] * x[None, :, None], y[None])
        n = (w[:, None] * np.array([-.9, -.35, .35, .9])[None, :, None])
        n = n[..., :1] * face.a + n[..., 1:] * face.b + face.c * np.array([.4, .94, .94, .4])[None, :, None]
        i, j = (z.ravel() for z in np.meshgrid(np.arange(len(p) - 1), np.arange(3), indexing='ij'))
        a = i * 4 + j
        out['blood'].add(v, n, np.concatenate([np.stack([a, a + 1, a + 5], 1), np.stack([a, a + 5, a + 4], 1)]))
    # bile: a fine line where two cells touch
    if len(touch):
        a, b = touch[:, 0], touch[:, 1]
        t = unit(b - a)
        w = np.stack([-t[:, 1], t[:, 0]], 1) * .27
        rows = np.stack([a - w, a, a + w, b - w, b, b + w], 1)
        v = face.at(rows, np.array([-.25, .3, -.25] * 2)[None])
        w3 = unit(w)[:, None] * np.array([-.7, 0, .7] * 2)[None, :, None]
        n = w3[..., :1] * face.a + w3[..., 1:] * face.b + face.c * .7
        f = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])[None] + (np.arange(len(a)) * 6)[:, None, None]
        out['bile'].add(v, n, f)


def pipe(heap, cut, hollow, p, r, wall, n=12, open_=(True, True), most=99.):
    """A tube with a pale cut end and a hollow at each open end, at most so deep."""
    v, m, f, cap = rope(p, r, n)
    r = np.broadcast_to(np.asarray(r, float), len(p))
    side, i = f[~cap], 0
    heap.add(v, m, side)
    p = np.asarray(p, float)
    t = unit(np.gradient(p, axis=0))
    for end, sign in ((0, -1), (len(p) - 1, 1)):
        if not open_[0 if sign < 0 else 1]:
            continue
        o = v[end * n:end * n + n]
        c = p[end]
        x = c + (o - c) * (1 - wall / r[end])
        k = np.arange(n)
        q = np.concatenate([np.stack([k, (k + 1) % n, n + (k + 1) % n], 1), np.stack([k, n + (k + 1) % n, n + k], 1)])
        cut.add(np.concatenate([o, x]), np.repeat(sign * t[[end]], 2 * n, 0), q)
        deep = c - sign * t[end] * min(3.2 * r[end], most)
        y = deep + (x - c) * .7
        hollow.add(np.concatenate([x, y, deep[None]]), np.concatenate([-(o - c), -(o - c), sign * t[[end]]]), np.concatenate([q, np.stack([n + k, n + (k + 1) % n, np.full(n, 2 * n)], 1)]))


def main():
    out = {k: Heap() for k in ('cells', 'nuclei', 'blood', 'floor', 'bile', 'vein', 'vein-cut', 'vein-hollow', 'bed', 'portal', 'portal-cut', 'portal-hollow', 'artery', 'artery-cut', 'artery-hollow', 'duct', 'duct-cut', 'duct-hollow', 'block')}
    z_ = np.zeros(3)
    # the two upright faces
    for deg, name in ((LEFT, 'left'), (RIGHT, 'right')):
        U = CORNERS[1 if name == 'right' else 5][1] - 6.2
        c = way(deg - 90 if name == 'right' else deg + 90)                   # it looks into the gap
        face = Face(z_, way(deg), UP, c)
        seeds = np.arange(STEP + 2.6, TALL - 1.5, ROW)
        lines = upright(U, seeds + rng.uniform(-.5, .5, len(seeds)))
        if name == 'right':                                                  # low on the right the cut runs along a plate: its broad side hides the channels
            blob = lambda q: ((q[:, 0] - 23) / 12.5) ** 2 + ((q[:, 1] - 48 - .25 * (q[:, 0] - 23)) / 13.5) ** 2 + .25 * np.sin(q[:, 0] / 2.7) * np.sin(q[:, 1] / 3.3) < 1
            cut = []
            for l in lines:
                p = curve(l, .8)
                hide = blob(p)
                for run in np.split(np.arange(len(p)), np.flatnonzero(np.diff(hide.astype(int))) + 1):
                    if len(run) > 1 and not hide[run[0]]:
                        cut.append(p[run])
            lines = cut
        keep = lambda q: (q[:, 0] < U - .1) & (q[:, 0] > np.where(q[:, 1] < START, vein_half(q[:, 1]) + .3, .5)) & (q[:, 1] > STEP + .35) & (q[:, 1] < TALL - .35)
        mid, ring, touch = cells(lines, keep, np.array([0, STEP]), np.array([U, TALL]))
        lay(face, lines, mid, ring, touch, out)
        q = np.array([[-4, STEP - 3], [U + 3, STEP - 3], [U + 3, TALL - 1.12], [-4, TALL - 1.12]])
        out['floor'].add(face.at(q, -1.12), face.c, [[0, 1, 2], [0, 2, 3]])
        say(name, len(mid), 'cells', len(touch), 'borders')
    # the level ones: on top, and on the part left standing in front
    lines = level()
    turn = lambda q: (np.degrees(np.arctan2(q[:, 0], -q[:, 1])) + 180) % 360 - 180
    front = lambda q: (turn(q) > LEFT) & (turn(q) < RIGHT)
    off = lambda q: np.minimum(np.abs(q @ way(LEFT + 90)[:2]), np.abs(q @ way(RIGHT - 90)[:2]))      # from the two upright faces
    beds = np.array([(r - 5.) * way(a)[:2] for a, r in CORNERS])
    for z, side in ((TALL, False), (STEP, True)):
        face = Face([0, 0, z], [1, 0, 0], [0, 1, 0], UP)

        def keep(q):
            r = np.linalg.norm(q, axis=1)
            return (front(q) == side) & (off(q) > .3) & (r < rim(np.degrees(np.arctan2(q[:, 0], -q[:, 1]))) - .3) & (r > (vein_half(STEP) + .4 if side else 1.4)) & (cKDTree(beds).query(q)[0] > 4.4)
        mid, ring, touch = cells(lines, keep, np.array([-49., -49]), np.array([49., 49]))
        here = []
        for l in lines:
            p = curve(l, .6)
            ok = (front(p) == side) & (cKDTree(beds).query(p)[0] > 3.6) & (np.linalg.norm(p, axis=1) > (vein_half(STEP) if side else .5))
            here += [p[run] for run in np.split(np.arange(len(p)), np.flatnonzero(np.diff(ok.astype(int))) + 1) if ok[run[0]] and len(run) > 2]
        lay(face, here, mid, ring, touch, out)
        e = np.concatenate([EDGE[ORDER], EDGE[ORDER][:1]]) * .995             # the lower floor goes on under the back
        if not side:
            e = EDGE[~front(EDGE)]
            e = np.concatenate([[rim(RIGHT) * way(RIGHT)[:2]], e[np.argsort(turn(e) % 360)], [rim(LEFT) * way(LEFT)[:2]]]) * .995
        fan = np.concatenate([[[0, 0]], e])
        k = np.arange(1, len(fan) - 1)
        out['floor'].add(np.c_[fan, np.full(len(fan), z - 1.12)], UP, np.stack([np.zeros(len(k), int), k, k + 1], 1))
        say('level', z, len(mid), 'cells', len(touch), 'borders')
    # the block: its sides and its foot
    k = len(EDGE)
    E = EDGE[ORDER]
    a = turn(E)
    for i in range(k):
        j = (i + 1) % k
        top = [TALL - .9 if not (LEFT < x < RIGHT) else STEP - .9 for x in (a[i], a[j])]
        top = [min(top)] * 2 if top[0] != top[1] else top
        n, rows = unit(np.array([[*E[i], 0], [*E[j], 0]])), 9 if max(top) < TALL / 2 else 2      # many points low in front: there the page finds a spot for its name
        up = np.linspace(0, 1, rows)[:, None, None] * (np.array(top)[:, None] * UP)
        v = (np.array([[*E[i], 0], [*E[j], 0]]) + up).reshape(-1, 3)
        q = 2 * np.arange(rows - 1)[:, None]
        out['block'].add(v, np.tile(n, (rows, 1)), np.concatenate([q + [0, 1, 3], q + [0, 3, 2]]))
    fan = np.concatenate([[[0, 0]], E, E[:1]])
    i = np.arange(1, len(fan) - 1)
    out['block'].add(np.c_[fan, np.zeros(len(fan))], -UP, np.stack([np.zeros(len(i), int), i + 1, i], 1))
    # the central vein, and the one across the foot that it opens into
    z = np.arange(START + .4, -9.5, -1.6)
    p = np.stack([.35 * np.sin(z / 7), .3 * np.sin(z / 9 + 1), z], 1)
    r = vein_half(z) * np.where(z > START - .5, .3, np.where(z > START - 1.4, .7, 1))
    v, n, f, cap = rope(p, r, 14)
    out['vein'].add(v, n, f[~cap])
    x = np.linspace(-33, 34, 18)
    p = np.stack([x, 1.5 * np.sin(x / 14), -14 + .05 * x + 1.2 * np.sin(x / 11 + 1)], 1)
    pipe(out['vein'], out['vein-cut'], out['vein-hollow'], p, 6.2 + .3 * np.sin(x / 6), .8, 20)
    # what stands at the corners: portal vein, artery, duct in a bed of fibers
    for i, (deg, far) in enumerate(CORNERS):
        e, t = way(deg), way(deg + 90)
        top = STEP if i == 0 else TALL
        s = {1: -1, 5: 1}.get(i, 1)                                          # toward the gap
        where = {'portal': (-4.6, 1.5 * s), 'artery': (-9.2, 1.7 * s), 'duct': (.4, 2. * s)} if i in (1, 5) else {'portal': (-3, 0), 'artery': (-3.2, -4.3), 'duct': (-3.2, 4.3)}
        if i == NO_VEIN:
            where = {'artery': (-5, -1.9), 'duct': (-5, 1.9)}
        z = np.linspace(-7, top + 7, 24)
        pipes = [(name, half, wall, *where[name]) for name, half, wall in (('portal', 2.8, .45), ('artery', 1.2, .42), ('duct', 1.2, .42)) if name in where]
        if i == FULL:
            pipes += [('artery', .95, .38, -7.1, -2.6), ('duct', .95, .38, -7.1, 2.6)]
        for name, half, wall, a, b in pipes:
            top_ = {'portal': 6.4, 'artery': 7.5, 'duct': 6.5}[name]
            z = np.linspace(-6 - .42 * top_, top + top_, 22 if i else 8)
            p = (far + a) * e + b * t + z[:, None] * UP + .35 * (np.sin(z / 9 + i)[:, None] * t + np.cos(z / 11 + 2 * i)[:, None] * e) * (.5 if name == 'portal' else 1)
            pipe(out[name], out[name + '-cut'], out[name + '-hollow'], p, half * (1 + .05 * np.sin(z / 5 + i)), wall, 14 if name == 'portal' else 9, most=5.4)      # the hollow ends above the bed of fibers
            if name == 'portal':
                stem = p
        z = np.linspace(-3, top + .8, 14 if i else 5)
        p = (far - (5 if i in (1, 5) else 7)) * e + z[:, None] * UP - (2.6 * s * t if i in (1, 5) else 0)
        v, n, f, cap = rope(p, 4.6 + .35 * np.sin(z / 3.1 + i), 12)
        out['bed'].add(v, n, f)
        # branches of the portal vein along the sides, with twigs that enter the lobule
        for toward in (-1, 1) if i != NO_VEIN else ():
            j = (i + toward) % 6
            reach = .93 if j == NO_VEIN else .53                             # to the middle of the side, or all along it
            gap_side = (i, j) in ((1, 0), (5, 0))
            goal = CORNERS[j][0] + (360 if toward > 0 and j == 0 else -360 if toward < 0 and i == 0 else 0)
            heights = np.arange(12, top - 6, 19. if i in (0, 1, 5) else 34.)
            heights = heights + rng.uniform(-3, 3, len(heights))
            heights = heights[heights < STEP - 4] if gap_side else heights
            for h_, half in [(top - .6, 1.0)] * (not gap_side) + [(STEP - .6, 1.0)] * gap_side + [(q, .85) for q in heights]:
                a = np.linspace(deg + toward * 4, mix(deg, goal, reach), round(24.5 * reach))
                sway = 0 if h_ in (top - .6, STEP - .6) else 1.6 * np.sin(np.linspace(0, 3, len(a)) + h_)
                q = np.stack([(rim(x) + .15) * way(x) for x in a]) + UP * (h_ + sway * np.ones(len(a)))[:, None]
                q[0] = stem[np.abs(stem[:, 2] - h_).argmin()] * [1, 1, 0] + UP * h_
                q = curve(q, 3.4)
                v, n, f, cap = rope(q, np.linspace(half, .4, len(q)), 5, False)
                out['portal'].add(v, n, f)
                for x in np.arange(1.5, len(q) - 1, 2.2) + rng.uniform(-.7, .7, len(np.arange(1.5, len(q) - 1, 2.2))):      # twigs that run on along the side and dive in
                    y = q[int(x)]
                    on, inward = unit(q[min(int(x) + 1, len(q) - 1)] - q[int(x) - 1]), -unit(y * [1, 1, 0])
                    down = rng.choice([-1, 1]) if h_ not in (top - .6, STEP - .6) else -1
                    long = rng.uniform(3.5, 8)
                    if not 2 < y[2] + down * long < top - 1:
                        continue
                    line = np.stack([y, y + (.35 * down * UP + .3 * on) * long, y + (.75 * down * UP + .45 * on) * long, y + (down * UP + .8 * on) * long + 1.2 * inward])
                    line[:, :2] *= np.minimum(1, (rim(np.degrees(np.arctan2(line[:, 0], -line[:, 1]))) + np.array([.3, .2, .1, -.6])) / np.linalg.norm(line[:, :2], axis=1))[:, None]
                    v, n, f, cap = rope(line, [.5, .42, .34, .24], 4, False)
                    out['portal'].add(v, n, f)
    # bile leaves toward the corners; the artery's twigs enter the outer ends of some channels
    for i in (1, 5):
        deg, far = CORNERS[i]
        s = -1 if i == 1 else 1
        e, t = way(deg), way(deg + 90) * s
        for q in STEP + 4 + np.cumsum(rng.uniform(9, 24, 5)):
            if q > TALL - 6:
                break
            a = (far + .4) * e + 2.4 * t + q * UP
            for low, half in ((rng.uniform(-9, -3), .36), (rng.uniform(1, 7), .28)):      # two roots join on the way: over the vein, from the cells
                b = (far - 11.8) * e + .15 * t + (q + low) * UP
                line = curve(np.stack([a, mix(a, b, .3) * [1, 1, 0] + 2.7 * t + (q - 1) * UP, mix(a, b, .72) + 3.1 * t, b]), 1.8)
                v, n, f, cap = rope(line, np.linspace(half, .7 * half, len(line)), 5)
                out['duct'].add(v, n, f)
            q += rng.uniform(3, 6)
            a = (far - 9.2) * e + 1.7 * t + q * UP
            b = (far - 13.5) * e + .1 * t + (q + rng.uniform(-3, 3)) * UP
            line = curve(np.stack([a, mix(a, b, .5) + .9 * t, b]), 1.4)
            v, n, f, cap = rope(line, np.linspace(.55, .32, len(line)), 5)
            out['artery'].add(v, n, f)
    res = {}
    total = 0
    for name, heap in out.items():
        v, n, f = heap.get()
        flip = np.einsum('ij,ij->i', np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), n[f].sum(1)) < 0
        f[flip] = f[flip][:, ::-1]
        f, v, n = used(f, v, n)
        for q, x in zip('vnf', (v, n, f)):
            res[f'{name}|{q}'] = x
        total += len(f)
        print(f'   {name:14s}', len(f))
    say('in all', total)
    np.savez_compressed(f'{TMP}/lobule.npz', **res)


if __name__ == '__main__':
    main()
