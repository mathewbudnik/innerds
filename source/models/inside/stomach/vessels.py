"""Step 7: arteries, veins and vagus nerve, drawn by rule along the two curves (which vessel comes from where: research/inside/stomach/look.md, section 4).

A curve is a line on the outline of the stomach, seen square on; s runs along it, t outward from the wall, a toward the viewer. The main vessels run in
the fat beside the curve; from them stems cross to the front and the back wall, slip under the outer coat, fork and taper. The finest go into the
picture of the coat as color. Nothing may touch a neighbor: every step looks at what is already there. Writes tmp/vessels.npz."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from fields import crossing
from mesh import TMP, ease, mix, noise, normals, run, thin, unit, used
from skin import AHEAD, FRAME, MIDDLE

STEP = .8
WIDE = {  # mm across: (value, source in look.md section 2, or by eye)
    'left gastric artery': (2.7, 'TU'), 'right gastric artery': (1.6, 'TU'), 'right gastroepiploic artery': (2.8, 'TR'), 'left gastroepiploic artery': (1.9, 'smaller than the right one, TR'),
    'short gastric artery': (1.2, 'by eye'), 'left gastric vein': (4.7, 'LV'), 'right gastric vein': (2.4, 'by eye'), 'right gastroepiploic vein': (3.8, 'by eye'), 'left gastroepiploic vein': (2.7, 'by eye'), 'short gastric vein': (1.7, 'by eye'),
    'vagus trunk': (2.0, 'by eye')}
half = lambda k: WIDE[k][0] / 2


class Wall:
    """The skin, for walking on it."""

    def __init__(self):
        z, F, W = (np.load(f'{TMP}/{k}.npz') for k in ('skin', 'fields', 'wall'))
        self.p, self.f, self.zone, self.row = z['p'], z['f'], z['zone'], F['row']
        self.n = z['n']
        self.top = W['P'][0]                                                  # the coat's outer face
        self.part, self.lesser, self.greater, self.way = F['part'], F['lesser'], F['greater'], W['way']
        self.tree = cKDTree(self.p)
        flat = lambda x: self.smooth(self.f, x)
        self.from_lesser, self.from_greater, self.down = flat(self.lesser), flat(self.greater), F['down']
        self.F = F

    def smooth(self, f, x):
        from mesh import slope_at_points, even_out
        x = np.where(x > 98.5, np.nan, x)
        keep = ~np.isnan(x)
        g = f[keep[f].all(1)]
        s = slope_at_points(self.p, g, np.nan_to_num(x))
        return unit(even_out(g, s, 8) + 1e-9)

    def near(self, x):
        d, i = self.tree.query(x, k=4)
        w = 1 / (d + .05)
        w /= w.sum(-1, keepdims=True)
        return i, w

    def get(self, a, x):
        i, w = self.near(x)
        return np.einsum('...i,...i->...', w, a[i]) if a.ndim == 1 else np.einsum('...i,...ij->...j', w, a[i])

    def onto(self, x):
        i, w = self.near(x)
        q, n = (w[..., None] * self.p[i]).sum(-2), unit((w[..., None] * self.n[i]).sum(-2))
        return x - n * ((x - q) * n).sum(-1, keepdims=True), n


class Curve:
    """A curve of the stomach: places beside it by s (mm along), t (mm out from the wall) and a (mm toward the viewer)."""

    def __init__(self, line, wall):
        from scipy.ndimage import gaussian_filter1d
        # seen square on it is the outline; in depth, where the outline jumps from one bulge of the wall to the next, it takes the mean way
        q = (line - MIDDLE) @ FRAME.T
        q[:, :2] = gaussian_filter1d(q[:, :2], 4, axis=0, mode='nearest')
        u = np.append(0, np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T) + 1e-6))
        q = np.stack([np.interp(np.arange(0, u[-1], .5), u, q[:, k]) for k in range(3)], 1)
        ends = ease(np.arange(len(q)), 0, 24) * ease(len(q) - 1 - np.arange(len(q)), 0, 24)
        q[:, 2] = mix(q[:, 2], gaussian_filter1d(q[:, 2], 22, mode='nearest'), ends)
        q = q @ FRAME + MIDDLE
        q = gaussian_filter1d(wall.onto(q)[0], 8, axis=0, mode='nearest')
        s = run(q)
        self.c = np.stack([np.interp(np.arange(0, s[-1], .5), s, q[:, k]) for k in range(3)], 1)
        self.s = run(self.c)
        self.length = self.s[-1]
        n = wall.onto(self.c)[1]
        tan = unit(np.gradient(self.c, axis=0))
        o = unit(n - tan * (n * tan).sum(1, keepdims=True))
        self.o = unit(gaussian_filter1d(o, 22, axis=0, mode='nearest'))
        self.a = unit(AHEAD - tan * (tan @ AHEAD)[:, None] - self.o * (self.o @ AHEAD)[:, None])
        self.t = tan
        self.hang = .32 * gaussian_filter1d(np.maximum(-self.o[:, 2], 0), 20, mode='nearest')      # what hangs down swings back a little

    def wave(self, s, t):
        """The strips of fat are not flat: how far the sheet leaves its plane there."""
        line = np.stack([np.asarray(s, float), 0 * np.asarray(s, float), 0 * np.asarray(s, float) + self.length], -1)
        return ease(t, 2.5, 20) * (2.4 * noise(line, 33, 51) + 1.3 * noise(line, 13, 52)) - np.interp(s, self.s, self.hang) * np.maximum(t, 0)

    def at(self, s, t=0., a=0.):
        g = lambda x: np.stack([np.interp(s, self.s, x[:, k]) for k in range(3)], -1)
        a = np.asarray(a) + self.wave(s, np.asarray(t, float) + 0 * np.asarray(s, float))
        over = np.maximum(np.asarray(s) - self.length, 0) + np.minimum(s, 0)      # beyond its ends it runs straight on
        return g(self.c) + g(self.t) * np.expand_dims(over, -1) + g(self.o) * np.expand_dims(t, -1) + g(self.a) * np.expand_dims(a, -1)

    def way(self, name, s):
        return np.stack([np.interp(s, self.s, getattr(self, name)[:, k]) for k in range(3)], -1)


def curves(wall):
    """The two lines where front and back wall meet: from the esophagus to the end of the ring, along the lesser and along the greater curve."""
    seg = crossing(wall.p, wall.f, wall.part)
    q = np.round(seg.reshape(-1, 3), 3)
    pts, at = np.unique(q, axis=0, return_inverse=True)
    e = at.reshape(-1, 2)
    e = e[e[:, 0] != e[:, 1]]
    g = coo_matrix((np.linalg.norm(pts[e[:, 0]] - pts[e[:, 1]], axis=1) + 1e-6, e.T), (len(pts),) * 2).tocsr()
    lab = connected_components(g, False)[1]
    out = {}
    for k in np.argsort(-np.bincount(lab))[:2]:
        m = np.flatnonzero(lab == k)
        a = m[np.argmax(dijkstra(g, False, m[0])[m])]
        d, before = dijkstra(g, False, a, return_predecessors=True)
        path = [m[np.argmax(np.where(np.isfinite(d[m]), d[m], -1))]]
        while path[-1] != a:
            path.append(before[path[-1]])
        line = pts[path]
        line = line if line[0, 2] > line[-1, 2] else line[::-1]              # from the esophagus down
        z = wall.zone[wall.tree.query(line)[1]]
        r = np.where(z == 2, wall.row[wall.tree.query(line)[1]], -1)
        i0, i1 = np.flatnonzero(z == 1).max(), np.flatnonzero(r >= 40).min()
        line = line[i0:i1]
        mean = np.mean(wall.lesser[wall.tree.query(line)[1]])
        out['lesser' if mean < 5 else 'greater'] = line
    return Curve(out['lesser'], wall), Curve(out['greater'], wall)


class Tree:
    """All vessels so far, and a way to ask what is near."""

    def __init__(self, wall):
        self.wall, self.items, self.fine = wall, [], {'artery': [], 'vein': []}
        self.pts, self.rad, self.who = np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)

    def add(self, p, r, kind, where, joins=(), show=True, cut=0):
        i = len(self.items)
        self.items.append(dict(p=p, r=r, kind=kind, where=where, joins=set(joins), show=show, cut=cut))
        self.pts, self.rad, self.who = np.concatenate([self.pts, p]), np.concatenate([self.rad, r]), np.concatenate([self.who, np.full(len(p), i)])
        return i

    def close(self, x, r, skip, gap):
        """How deep a spot lies inside the room others need, and the way out."""
        if not len(self.pts):
            return 0, np.zeros(3)
        d = np.linalg.norm(self.pts - x, axis=1) - self.rad - r - gap
        d[np.isin(self.who, list(skip))] = 9
        i = np.argmin(d)
        return -d[i], unit(x - self.pts[i])

    def walk(self, x, d, r0, length, skip, rng, lead, end=.16, gap=.3, curl=.42, wave=10., power=.75, pull=.10, sink=True):
        """Grow over the wall from a spot, tapering to nothing. lead(x): the way it would like to go."""
        X, R, phase = [x], [r0], rng.uniform(0, 6.28)
        n = max(int(length / STEP), 3)
        turn, own = 0, skip
        for i in range(1, n + 1):
            skip = own if i < 6 else set()
            r = end + (r0 - end) * (1 - i / n) ** power
            g = lead(x)
            _, nn = self.wall.onto(x)
            b = np.cross(nn, d)
            turn = turn * .85 + rng.normal() * .10
            d = d + pull * g + b * (curl * np.cos(2 * np.pi * i * STEP / wave + phase) * STEP / wave * 4.2 + turn * .25)
            d = unit(d - nn * (d @ nn))
            y, _ = self.wall.onto(x + d * STEP)
            deep, away = self.close(y, r, skip, gap)
            if deep > (-.5 if i > 6 else 0):
                d = unit(d + away * min(.5 + deep, 1.2) * .6)
                d = unit(d - nn * (d @ nn))
                y, _ = self.wall.onto(x + d * STEP)
                if self.close(y, r, skip, gap * .6)[0] > 0:
                    break
            x = y
            X.append(x); R.append(r)
        X, R = np.array(X), np.array(R)
        if len(X) < 4:
            return None
        from scipy.ndimage import gaussian_filter1d
        X[1:-1] = gaussian_filter1d(X, 1.3, axis=0, mode='nearest')[1:-1]
        m = len(X)                                                           # a walk that was stopped tapers all the same
        R = np.minimum(R, end + (r0 - end) * (1 - np.arange(m) / (m - 1)) ** power)
        return X, R


def dense(q, step=.15):
    """The same line with points close together."""
    s = run(q[:, :3])
    u = np.linspace(0, s[-1], max(int(s[-1] / step), 2))
    return np.stack([np.interp(u, s, q[:, k]) for k in range(q.shape[1])], 1)


def soft_line(p, step=STEP):
    s = run(np.asarray(p, float))
    q = CubicSpline(s, p)(np.linspace(0, s[-1], 200))
    s = run(q)
    n = max(int(s[-1] / step), 2)
    return np.stack([np.interp(np.linspace(0, s[-1], n), s, q[:, k]) for k in range(3)], 1)


def round_off(p, r, least=3.2):
    """Takes the kinks out of a line: where it turns within less than a few times its half width, its points move toward their neighbors."""
    from scipy.ndimage import gaussian_filter1d
    p = p.copy()
    for _ in range(600):
        d = np.gradient(p, axis=0)
        turn = np.linalg.norm(np.gradient(unit(d), axis=0), axis=1) / np.linalg.norm(d, axis=1)
        w = gaussian_filter1d(np.clip(turn * r * least - 1, 0, 1), 4, mode='nearest')
        if w.max() < .02:
            break
        p[1:-1] += .45 * w[1:-1, None] * (p[:-2] + p[2:] - 2 * p[1:-1])
    return p


def on_coat(wall, x, r, share=-.12):
    """From the walk on the skin to the middle of the tube: more than half sunk, so that only a low ridge shows, wholly where it ends."""
    n = wall.onto(x)[1]
    top = wall.get(wall.top, x)
    top = x + n * ((top - x) * n).sum(1, keepdims=True)
    return top + n * (np.interp(r, [.16, .34, .6], [-1.2, min(share, -.15), share]) * r)[:, None]


def tube(p, r, sides=8, flat=1., wall=None, open_=False):
    """A tube along a line, a little flattened toward the wall, with round ends; open_: it begins with a clean cut, and one looks into it; 2: it ends with one too."""
    from scipy.ndimage import gaussian_filter1d
    t = unit(np.gradient(p, axis=0))
    u = np.zeros_like(p)
    u[0] = unit(np.cross(t[0], [.3, .5, .81]))
    for i in range(1, len(p)):
        u[i] = unit(u[i - 1] - t[i] * (u[i - 1] @ t[i]))
    if wall is not None:
        foot, n = wall.onto(p)
        off = np.linalg.norm(p - foot, axis=1)[:, None]                       # on the wall it is flattened against it, in the fat toward the viewer
        side = np.sign(n @ AHEAD)[:, None]
        n = unit(gaussian_filter1d(mix(n, AHEAD * np.where(side == 0, 1, side), ease(off, 3, 9)), 3, axis=0, mode='nearest'))
        want = np.cross(t, n)                                                 # as long as the sine of the angle: where the tube runs straight at the viewer it says nothing, and the last direction is carried on
        k = np.argmax(np.linalg.norm(want, axis=1))
        u[k] = unit(want[k])
        for way in (range(k + 1, len(p)), range(k - 1, -1, -1)):
            last = u[k]
            for i in way:
                last = unit(last - t[i] * (last @ t[i]))
                last = u[i] = unit(last + want[i] * (1 if want[i] @ last >= 0 else -1))
        u = unit(gaussian_filter1d(u, 2, axis=0, mode='nearest'))
        u = unit(u - t * np.einsum('ij,ij->i', u, t)[:, None])
    w = np.cross(t, u)
    ends = [(p[0] - t[0] * r[0] * k, r[0] * m) for k, m in ((.55, .12), (.42, .62))], [(p[-1] + t[-1] * r[-1] * k, r[-1] * m) for k, m in ((.42, .62), (.55, .12))]
    if open_:
        ends = [(p[0] + t[0] * r[0] * 1.6, .45 * r[0]), (p[0] + t[0] * r[0] * .9, .70 * r[0]), (p[0] + t[0] * .04, .74 * r[0]), (p[0] - t[0] * .06, .80 * r[0]), (p[0] - t[0] * .06, .93 * r[0])], ends[1]
        if open_ == 2:
            ends = ends[0], [(p[-1] + t[-1] * .06, .93 * r[-1]), (p[-1] + t[-1] * .06, .80 * r[-1]), (p[-1] - t[-1] * .04, .74 * r[-1]), (p[-1] - t[-1] * r[-1] * .9, .70 * r[-1]), (p[-1] - t[-1] * r[-1] * 1.6, .45 * r[-1])]
    P = np.concatenate([[e[0] for e in ends[0]], p, [e[0] for e in ends[1]]])
    R = np.concatenate([[e[1] for e in ends[0]], r, [e[1] for e in ends[1]]])
    U, V = (np.concatenate([[x[0]] * len(ends[0]), x, [x[-1]] * len(ends[1])]) for x in (u, w))
    ang = np.arange(sides) / sides * 2 * np.pi
    q = P[:, None] + R[:, None, None] * (np.cos(ang)[None, :, None] * U[:, None] + flat * np.sin(ang)[None, :, None] * V[:, None])
    m = len(P)
    i = np.arange(m * sides).reshape(m, sides)
    a, b, c, d = i[:-1].ravel(), np.roll(i, -1, 1)[:-1].ravel(), np.roll(i, -1, 1)[1:].ravel(), i[1:].ravel()
    f = [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
    f.append(np.array([[i[0, 0], i[0, k + 1], i[0, k]] for k in range(1, sides - 1)]))
    f.append(np.array([[i[-1, 0], i[-1, k], i[-1, k + 1]] for k in range(1, sides - 1)]))
    f = np.concatenate(f)
    q = q.reshape(-1, 3)
    x = q[f]
    if np.einsum('ij,ij->', x[:, 0] - q.mean(0), np.cross(x[:, 1] - q.mean(0), x[:, 2] - q.mean(0))) < 0:
        f = f[:, ::-1]
    ring = lambda x: np.repeat(np.concatenate([[x[0]] * len(ends[0]), x, [x[-1]] * len(ends[1])]), sides, 0)
    under = 1 - ease(np.linalg.norm(p - wall.onto(p)[0], axis=1), .7, 2.6) if wall is not None else 0 * r      # 1 where it runs under the coat
    return q, f, ring(t), ring(under)


def main():
    wall = Wall()
    rng = np.random.default_rng(23)
    lesser, greater = curves(wall)
    print('lesser curve', round(lesser.length, 1), 'mm, greater curve', round(greater.length, 1), 'mm along the outline')
    T = Tree(wall)
    SL, SG = lesser.length, greater.length
    G = lambda x: SG - x                                                      # along the greater curve measured from the outlet, as its vessels run
    from scipy.ndimage import gaussian_filter1d

    # ------------------------------------------------ the main vessels, in the fat
    def main_line(curve, knots, wind=.8, wave=15., seed=1):
        """knots: s, t, a, half width. One smooth line through them, winding a little."""
        k = np.array(knots, float)
        x = np.append(0, np.cumsum(np.hypot(np.diff(k[:, 0]), np.diff(k[:, 1]))))
        u = np.arange(0, x[-1], .5)
        from scipy.interpolate import PchipInterpolator
        s, t, a, r = (PchipInterpolator(x, k[:, i])(u) for i in range(4))
        g = np.random.default_rng(seed)
        inside = ease(u, 8, 22) * ease(x[-1] - u, 8, 22)
        ph = np.cumsum(np.interp(u, np.linspace(0, x[-1], 12), g.uniform(.75, 1.3, 12))) * .5 * 2 * np.pi / wave
        t = t + wind * np.sin(ph) * inside
        a = a + .35 * wind * np.sin(ph * 1.3 + 1) * inside
        p = curve.at(s, t, a)
        p = round_off(gaussian_filter1d(p, 2.5, axis=0, mode='nearest'), r)
        q = run(p)
        n = int(q[-1] / STEP)
        w = np.linspace(0, q[-1], n)
        return np.stack([np.interp(w, q, p[:, i]) for i in range(3)], 1), np.interp(w, q, r), np.interp(w, q, s)

    def beside_it(p, r, curve, s, rv, outward=1, gap=.45):
        """A vein beside an artery, on the side away from the wall."""
        t = unit(np.gradient(p, axis=0))
        a = curve.way('a', np.clip(s, 0, curve.length))
        b = unit(np.cross(a, t))
        o = curve.way('o', np.clip(s, 0, curve.length))
        mid = len(b) // 2
        b = b * np.sign((b[mid] * o[mid]).sum()) * outward
        q = p + b * (r + rv + gap)[:, None]
        q = gaussian_filter1d(q, 2, axis=0, mode='nearest')
        return q

    la, lv, ra, rv = half('left gastric artery'), half('left gastric vein'), half('right gastric artery'), half('right gastric vein')
    pa, r, s = main_line(lesser, [(26, 27, -9, la), (15, 25, -7, la), (6, 18, -3, la), (5, 10, 1, la), (16, 7.2, 1.6, la * .96), (SL * .35, 6.8, 1.9, la * .78), (SL * .62, 6.4, 1.9, .55), (SL * .8, 6.8, 1.9, .66), (SL - 12, 8, 1.6, ra), (SL - 3, 13, .5, ra), (SL + 2, 26, -2, ra)], 1.0, 16, 3)
    LA = T.add(pa, r, 'artery', 'lesser', cut=2)
    w = np.interp(s, [0, SL * .35, SL * .62, SL * .8, SL - 12, SL + 5], [lv, lv * .74, .8, .95, rv, rv])
    pv = beside_it(pa, r, lesser, s, w)
    k = np.argmax((np.arange(len(s)) > np.argmin(s)) & (s > 27))              # near the cardia the vein leaves the artery and turns off by itself, toward the portal vein
    pv, w = np.concatenate([lesser.at(np.array([37., 32, 27, 24.]), np.array([27.5, 22, 17.5, 14.2]), np.array([-7., -4, -1, .8])), pv[k:]]), np.concatenate([np.full(4, lv), w[k:]])
    q = soft_line(pv)
    w = np.interp(np.linspace(0, 1, len(q)), run(pv) / run(pv)[-1], w)
    q[1:-1] = gaussian_filter1d(q, 3, axis=0, mode='nearest')[1:-1]
    LV = T.add(round_off(q, w, 2.4), w, 'vein', 'lesser', cut=2)

    ra, rv, la, lv = half('right gastroepiploic artery'), half('right gastroepiploic vein'), half('left gastroepiploic artery'), half('left gastroepiploic vein')
    pg, r, sg = main_line(greater, [(G(-13), 8, -17, ra), (G(-5), 6.5, -9, ra), (G(5), 6, -2, ra * .97), (G(20), 9, 1.2, ra * .93), (G(42), 13.5, 1.9, ra * .85), (G(SG * .38), 15.5, 1.9, ra * .62), (G(SG * .52), 15.5, 1.9, .75), (G(SG * .62), 15, 1.9, la * .85), (G(SG * .68), 17, 1.2, la), (G(SG * .715), 24, -1, la), (G(SG * .735), 32, -4, la)], 1.1, 17, 4)
    GA = T.add(pg, r, 'artery', 'greater', cut=2)
    f = G(sg) / SG
    w = np.interp(f, [0, .1, .38, .52, .62, .75], [rv, rv * .92, rv * .66, 1.0, lv * .85, lv])
    GV = T.add(beside_it(pg, r, greater, sg, w), w, 'vein', 'greater', cut=2)

    # ------------------------------------------------ from them, stems to both walls
    def stem(curve, main_id, s0, side, r0, length, over=None, slant=0., start=None, lean=0.):
        """side 1: to the front wall, -1 to the back. Leaves the main vessel, climbs onto the wall, runs over it. over: a vessel it has to cross."""
        m = T.items[main_id]
        if start is None:
            to = m['p'] - curve.at(s0)
            i = np.argmin(np.abs(to @ curve.way('t', s0)) + .3 * np.linalg.norm(to, axis=1))      # its spot abreast of there
            A = m['p'][i]
        else:
            A = start
        best = None
        for ds in (0, 1.6, -1.6, 3.2, -3.2, 4.8, -4.8, 6.4, -6.4):
            way = route(curve, main_id, s0 + lean + ds, side, r0, length, over, slant, A)
            if way is None:
                continue
            P, R = way[:2]
            d, i = cKDTree(T.pts).query(P, k=16)
            deep = np.where(T.who[i] == main_id, -9, T.rad[i] + R[:, None] + .15 - d).max()
            if best is None or deep < best[0] - .01:
                best = deep, way
            if deep <= 0:
                break
        if best is None or best[0] > .12:
            return None
        return best[1]

    def start_of(A):
        """How thick the trunk is where a branch leaves it."""
        d, i = cKDTree(T.pts).query(A)
        return T.rad[i] if d < .3 else None

    def route(curve, main_id, s0, side, r0, length, over, slant, A):
        name = T.items[main_id]['where']
        away = wall.from_lesser if curve is lesser else wall.from_greater
        c = curve.at(s0)
        o, a = curve.way('o', s0), curve.way('a', s0) * side
        t_ = curve.way('t', s0)
        lead = lambda x: unit(wall.get(away, x) + slant * wall.get(wall.down, x))
        x, n = wall.onto(c + a * 5.5)
        d = unit(a + lead(x) * .4)
        d = unit(d - n * (d @ n))
        W = T.walk(x, d, r0, length, {main_id}, np.random.default_rng(int(abs(s0) * 100) + side), lead, wave=9 + 5 * ((s0 * .37) % 1))
        if W is None or len(W[0]) * STEP < min(length * .35, 9):
            return None
        X, R = W
        Y = on_coat(wall, X, R)
        ta, ha, sa = (A - c) @ o, (A - c) @ a, (A - c) @ t_
        knots = [A]
        if over is not None:                                                 # over the artery that runs between the vein and the wall
            q = T.items[over]
            k = np.argmin(np.linalg.norm(q['p'] - (A * .5 + c * .5), axis=1))
            B, rb = q['p'][k], q['r'][k]
            tb, hb = (B - c) @ o, (B - c) @ a
            top = hb + rb + r0 + .5
            knots += [c + o * (ta * .5 + tb * .5) + a * (top - .1) + t_ * sa * .75, c + o * tb + a * top + t_ * sa * .55, c + o * max(tb * .5, 1.8) + a * max(top * .9, 3.0) + t_ * sa * .2]
        else:
            knots += [c + o * (ta * .62) + a * mix(ha, 3., .45) + t_ * sa * .7, c + o * max(ta * .28, 1.3) + a * 3.6 + t_ * sa * .25]
        P = soft_line(np.concatenate([knots, Y[2:6]]))
        long = len(Y) > 7
        P = np.concatenate([P, Y[6:]]) if long else soft_line(np.concatenate([knots, Y[2:]]))
        P[1:-1] = gaussian_filter1d(P, 1.2, axis=0, mode='nearest')[1:-1]
        k = len(P) - len(R[6:])
        RR = np.concatenate([np.full(k, r0), R[6:]]) if long else np.interp(np.arange(len(P)), [0, len(P) - 1], [r0, R[-1]])
        if start_of(A) is not None:                                          # it leaves its trunk with a wide mouth
            wide = min(r0 * 1.9, start_of(A) * .96)
            RR = RR + max(wide - r0, 0) * np.exp(-(run(P) / (start_of(A) + .6)) ** 2)
        return P, RR, X, lead

    stems = []

    def pair(curve, a_id, v_id, s0, side, r0, length, slant=0., vein_side=1):
        lean = rng.uniform(-6, 6)
        A = stem(curve, a_id, s0, side, r0, length, None, slant, lean=lean)
        if A is None:
            return
        i = T.add(A[0], A[1], 'artery', T.items[a_id]['where'], {a_id})
        V = None
        for k in (vein_side, -vein_side):
            s1 = s0 + k * (r0 * 2.5 + .6)
            V = stem(curve, v_id, s1, side, r0 * 1.42, length * .92, a_id, slant, lean=lean)
            if V is not None and len(V[2]) * STEP > length * .4:
                break
        j = None
        if V is not None:
            j = T.add(V[0], V[1], 'vein', T.items[v_id]['where'], {v_id})
        stems.append((i, j, k, A, V))

    for side in (1, -1):
        for f0, r0, L in ((.10, .72, 44), (.24, .80, 54), (.38, .78, 56), (.53, .66, 48), (.68, .56, 36), (.83, .50, 26)):
            pair(lesser, LA, LV, SL * (f0 + (.05 if side < 0 else 0)), side, r0, L + rng.uniform(-3, 3), .75)
        for i, f0 in enumerate(np.linspace(.045, .655, 11)):
            pair(greater, GA, GV, G(SG * (f0 + (.028 if side < 0 else 0))), side, (.62, .50, .70)[i % 3] * mix(1.05, .85, f0), mix(30, 56, ease(f0, .02, .3)) * (1, .7, 1.1)[i % 3], .15)
    # ------------------------------------------------ the short gastric vessels, cut off toward the spleen
    for i, f0 in enumerate((.755, .795, .835, .875, .912)):
        s0 = G(SG * f0)
        lean = (i - 2) * 1.5
        for kind, r0, shift in (('artery', half('short gastric artery'), 0), ('vein', half('short gastric vein'), half('short gastric artery') + half('short gastric vein') + .5)):
            knots = [(s0 + 9 + shift + lean, 28, -2, r0), (s0 + 5 + shift + lean * .6, 18, 1.5, r0), (s0 + shift, 8, 2.2, r0 * .97)]
            start = greater.at(*[np.array([k[c_] for k in knots]) for c_ in (0, 1, 2)])
            root = None
            for side in (1, -1):
                S = stem(greater, GA, s0 + shift, side, r0 * .8, (42, 48, 44, 48, 36)[i] * (1 if kind == 'artery' else .9), None, 0., start[-1])
                if S is None:
                    continue
                if root is None:
                    line = soft_line(np.concatenate([start, S[0][2:3]]))
                    root = T.add(line, r0 * np.interp(run(line)[-1] - run(line), [0, 1, 7], [.8, .8, 1]), kind, 'greater', cut=1)      # as thin at its end as the branches it splits into
                j = T.add(S[0], S[1], kind, 'greater', {root})
                stems.append((j, None, -1 if kind == 'artery' else 1, S, None) if kind == 'artery' else (None, j, 1, None, S))

    # ------------------------------------------------ forks: the artery to one side, the vein to the other
    def forks(i, S, side, kind, depth=0, every=9.):
        if i is None or S is None:
            return
        X, lead = S[2], S[3]
        R = np.interp(np.linspace(0, 1, len(X)), np.linspace(0, 1, len(S[1])), S[1])
        at, k = rng.uniform(4, 8), 0
        total = len(X) * STEP
        while at < total - 5:
            j = int(at / STEP)
            x, r = X[j], R[j] * .74
            if r < .23:
                break
            _, n = wall.onto(x)
            t = unit(X[min(j + 2, len(X) - 1)] - X[j])
            b = np.cross(n, t) * (side if depth == 0 else (1 if k % 2 else -1))
            ang = np.radians(rng.uniform(34, 58))
            L = (total - at) * rng.uniform(.45, .75)
            C = T.walk(x, unit(t * np.cos(ang) + b * np.sin(ang)), r, L, {i}, rng, lead, wave=rng.uniform(7, 11), pull=.05)
            off = wall.get(getattr(wall, T.items[i]['where']), C[0][[0, -1]]) if C is not None else None
            if C is not None and len(C[0]) * STEP > 4 and not (off[1] < 14 and off[1] < off[0] - 1):      # none runs back to the curve it comes from
                Y = on_coat(wall, *C)
                q = T.add(Y, C[1], kind, T.items[i]['where'], {i})
                if depth < 1 and r > .36:
                    forks(q, (Y, C[1], C[0], lead), side, kind, depth + 1, every)
            at += every * rng.uniform(.7, 1.4)
            k += 1
    for i, j, k, A, V in stems:
        forks(i, A, -k, 'artery')
        forks(j, V, k, 'vein')

    # ------------------------------------------------ the vagus nerve
    z, F = np.load(f'{TMP}/skin.npz'), wall.F
    ce = z['e_way'].shape[1]
    E = wall.p[wall.zone == 1].reshape(-1, ce, 3)                              # rows from the cardia up
    M = z['e_mid']
    def on_gullet(row, turn, lift):
        """A spot on the esophagus: row from the cardia, turn in degrees from its front toward the body's left."""
        i = np.clip(row, 0, len(E) - 1.001)
        i0 = int(i)
        t = z['e_t'][i0]
        m = unit(AHEAD - t * (t @ AHEAD))
        r = unit(np.cross(t, m))
        r = r if r @ FRAME[0] > 0 else -r
        w = m * np.cos(np.radians(turn)) + r * np.sin(np.radians(turn))
        ways = z['e_way'][i0]
        j = np.argmax(ways @ w)
        q = mix(E[i0, j], E[min(i0 + 1, len(E) - 1), j], i - i0)
        return q + ways[j] * lift
    rows = len(E)
    rt = half('vagus trunk')
    nerve = []

    def cord(points, r, joins=(), where='nerve', wiggle=.25, seed=0, push=None):
        p = soft_line(np.array(points))
        g = np.random.default_rng(seed)
        off = gaussian_filter1d(g.normal(size=(len(p), 3)), 5, axis=0) * 3 * wiggle
        p = p + off * (ease(np.arange(len(p)), 0, 6) * ease(len(p) - 1 - np.arange(len(p)), 0, 6))[:, None]
        r = np.interp(np.linspace(0, 1, len(p)), np.linspace(0, 1, np.size(r)), np.atleast_1d(r))
        for _ in range(40):                                                  # lifted clear of every vessel it crosses
            d, i = cKDTree(T.pts).query(p, k=12)
            need = T.rad[i] + r[:, None] + .25 - d
            need[np.isin(T.who[i], list(joins))] = -1
            k = np.argmax(need, 1)
            deep = np.maximum(need[np.arange(len(p)), k], 0)
            if deep.max() < .02:
                break
            out_ = wall.onto(p)[1] if push is None else push(p)
            p = p + out_ * gaussian_filter1d(deep, 3, mode='nearest')[:, None] * 1.5
        j = T.add(p, r, 'nerve', where, joins)
        return j, p

    def lift(face):
        def go(p):
            k = np.argmin(np.linalg.norm(p[:, None] - lesser.c[None, ::4], axis=2), 1) * 4
            low = ease(p[:, 2], 1139, 1129)[:, None]                          # on the esophagus: off its wall; below it: toward the viewer or away from him
            return unit(mix(wall.onto(p)[1], lesser.a[k] * face + .15 * lesser.o[k], low))
        return go
    for face, a0, turns, mid_t, mid_a in ((1, 0, (28, -8, -34), 4.0, 6.0), (-1, 1, (180 + 10, 180 + 28, 180 + 42), 4.0, -6.0)):
        size = rt if face > 0 else rt * 1.12
        k = np.linspace(rows - 1.5, 6, 6)
        trunk = [on_gullet(r, np.interp(r, [6, rows * .5, rows], turns[::-1]), size * (.72 if face > 0 else 1.4)) for r in k]
        s_ = np.array([3., 9, 18, 30, 45, 62, 80])
        s_ = s_[s_ < SL - 40]
        s_ = np.append(s_, SL - 44)
        line = lesser.at(s_, np.full(len(s_), mid_t), np.full(len(s_), mid_a))
        t0, p0 = cord([*trunk, *line], np.concatenate([np.full(6, size), np.linspace(size * .8, size * .42, len(s_))]), seed=5 + a0, push=lift(face))
        # its branches to the wall, and the crow's foot
        away = wall.from_lesser
        for n_, s0 in enumerate((12, 26, 41, 56) if face > 0 else (16, 31, 47)):
            i = np.argmin(np.linalg.norm(p0 - lesser.at(s0, mid_t, mid_a), axis=1))
            c = lesser.at(s0)
            a = lesser.way('a', s0) * face
            x, n = wall.onto(c + a * 9)
            lead = lambda x: unit(wall.get(away, x) + .9 * wall.get(wall.down, x))
            d = lead(x)
            C = T.walk(x, unit(d - n * (d @ n)), size * .36, rng.uniform(20, 28), {t0}, rng, lead, end=.13, curl=.25, gap=.25)
            if C is None:
                continue
            Y = on_coat(wall, *C, share=.45)
            cord(np.concatenate([p0[i:i + 1], c[None] + a * 7.2 + lesser.way('o', s0) * 1.6, Y[1:]]), np.concatenate([[size * .36] * 2, C[1][1:]]), {t0}, wiggle=0.)
        s0 = SL - 44
        for spread in (-.7, 0., .75):
            c = lesser.at(s0 + 3)
            a = lesser.way('a', s0) * face
            x, n = wall.onto(c + a * (8.5 + 2 * spread))
            lead = lambda x, k=spread: unit(wall.get(away, x) * (.35 + .55 * k) + wall.get(wall.down, x))
            d = lead(x)
            C = T.walk(x, unit(d - n * (d @ n)), size * .34, rng.uniform(18, 25), {t0}, rng, lead, end=.13, curl=.2, gap=.2)
            if C is None:
                continue
            Y = on_coat(wall, *C, share=.45)
            cord(np.concatenate([p0[-1:], Y[1:]]), np.concatenate([[size * .40], C[1][1:]]), {t0}, wiggle=0.)
        # one stub toward the liver, one toward the celiac plexus
        i = 5 * len(p0) // 14
        i = np.argmin(np.linalg.norm(p0 - lesser.at(2.5, mid_t, mid_a), axis=1))
        ends = [(6, 13, 6), (7, 24, 5), (5, 34, 3)] if face > 0 else [(10, 12, -8), (18, 20, -12), (27, 27, -15)]
        cord([p0[i], *[lesser.at(*e) for e in ends]], [size * .55, size * .5], {t0}, seed=11 + a0)

    # ------------------------------------------------ the finest ones, only painted: they go on where the tubes end, and enter from the curves
    def twigs(x, d, r, L, kind, skip, lead, depth):
        C = T.walk(x, d, r, L, skip, rng, lead, end=.06, gap=.12, curl=.5, wave=rng.uniform(5, 9), pull=.05, power=.9)
        if C is None:
            return
        T.fine[kind].append(np.c_[C])
        q = T.add(C[0], C[1], 'fine', kind, show=False)
        if depth:
            for j in range(3, len(C[0]) - 3, rng.integers(4, 8)):
                _, n = wall.onto(C[0][j])
                t = unit(C[0][j + 2] - C[0][j])
                b = np.cross(n, t) * rng.choice([-1, 1])
                ang = np.radians(rng.uniform(30, 65))
                twigs(C[0][j], unit(t * np.cos(ang) + b * np.sin(ang)), C[1][j] * .75, L * rng.uniform(.3, .6), kind, skip | {q}, lead, depth - 1)
    for i, it in enumerate(list(T.items)):
        if it['kind'] in ('artery', 'vein') and it['r'][-1] < .25:
            x, n = wall.onto(it['p'][-1])
            t = it['p'][-1] - it['p'][-4]
            t = unit(t - n * (t @ n))
            T.fine[it['kind']].append(np.c_[wall.onto(it['p'][-6:])[0], it['r'][-6:]])
            twigs(x, t, .18, rng.uniform(9, 17), it['kind'], {i}, lambda x, t=t: t, 2)
    for curve, name, lo, hi, away in ((lesser, 'lesser', .03, .93, wall.from_lesser), (greater, 'greater', .06, .97, wall.from_greater)):
        for s0 in np.arange(curve.length * lo, curve.length * hi, 3.1):
            for side in (1, -1):
                x, n = wall.onto(curve.at(s0 + rng.uniform(-1, 1)) + curve.way('a', s0) * side * rng.uniform(1.5, 3.5))      # from under the fat
                d = wall.get(away, x)
                kind = rng.choice(['artery', 'artery', 'vein'])
                twigs(x, unit(d - n * (d @ n)), .17, rng.uniform(9, 20), kind, set(), lambda x, w=away: wall.get(w, x), 2)

    # ------------------------------------------------ check: nothing runs through a neighbor
    shown = [i for i, it in enumerate(T.items) if it['show']]

    def touching(gap):
        pts, who = np.concatenate([T.items[i]['p'] for i in shown]), np.concatenate([np.full(len(T.items[i]['p']), i) for i in shown])
        trees_ = cKDTree(pts)
        for i in shown:
            a = T.items[i]
            for j in np.unique(who[np.unique(np.concatenate([np.array(x, int) for x in trees_.query_ball_point(a['p'], a['r'].max() + 2.6 + gap)]))]):
                b = T.items[j]
                if j <= i or i in b['joins'] or j in a['joins'] or (a['joins'] & b['joins'] and a['kind'] == b['kind']):
                    continue
                d = np.linalg.norm(a['p'][:, None] - b['p'][None], axis=2) - a['r'][:, None] - b['r'][None]
                if d.min() < gap:
                    yield i, j, *np.unravel_index(d.argmin(), d.shape), d.min()

    for _ in range(40):                                                      # what still touches moves aside a little, the thinner one of the two
        for i, j, k, l, d in list(touching(.06)):
            if (T.items[i]['r'][k] > T.items[j]['r'][l] and l > 2) or k < 3:
                i, j, k, l = j, i, l, k
            it, other = T.items[i], T.items[j]
            m = np.arange(len(it['p']))
            it['p'] = it['p'] + unit(it['p'][k] - other['p'][l]) * ((.09 - d) * np.exp(-((m - k) / 3.5) ** 2) * ease(m, 0, 3))[:, None]
    bad = [(round(float(-d), 2), T.items[i]['kind'], T.items[j]['kind'], T.items[i]['p'][k].round(0).tolist()) for i, j, k, l, d in touching(0)]
    print('vessels and nerves', len(shown), '; pairs that touch', len(bad), sorted(bad, reverse=True)[:12])

    out = {}
    for name, kinds, where in (('stomach-arteries', 'artery', 'greater'), ('lesser-arteries', 'artery', 'lesser'), ('stomach-veins', 'vein', 'greater'), ('lesser-veins', 'vein', 'lesser'), ('vagus-branches', 'nerve', 'nerve')):
        v, f, g, s, k = [], [], [], [], 0
        for i in shown:
            it = T.items[i]
            if it['kind'] != kinds or it['where'] != where:
                continue
            big = it['r'].max()
            q, h, along, below = tube(it['p'], it['r'], 14 if big > 1.1 else 8 if big > .7 else 6 if big > .36 else 5, .8 if kinds == 'vein' else 1., wall, it['cut'])
            v.append(q); f.append(h + k); g.append(along); s.append(below)
            k += len(q)
        v, f, g, s = (np.concatenate(x) for x in (v, f, g, s))
        n = normals(v, f)
        h = thin(v, n, f, .092, .03, name=name)
        h, v, n, g, s = used(h, v, n, g, s)
        print(f'{name:20}{len(f):8} ->{len(h):7}')
        out |= {f'{name}/v': v, f'{name}/n': n, f'{name}/f': h, f'{name}/g': g, f'{name}/s': s}
    paths = {f'path{i}': np.c_[T.items[i]['p'], T.items[i]['r']] for i in shown}
    for i in shown:                                                          # where a branch slips under the coat it goes on as color
        it = T.items[i]
        foot = wall.onto(it['p'])[0]
        under = (it['r'] < .55) & (np.linalg.norm(foot - it['p'], axis=1) < 1.2)
        if it['kind'] in T.fine and under.sum() > 2:
            T.fine[it['kind']].append(np.c_[foot, it['r']][under])
    np.savez(f'{TMP}/vessels.npz', **{f'fine-{k}': np.concatenate([dense(q) for q in x]) for k, x in T.fine.items()}, **out, **paths, kinds=[T.items[i]['kind'] for i in shown], wheres=[T.items[i]['where'] for i in shown], ids=shown,
             **{f'{k}-{w}': getattr(c, w) for k, c in (('lesser', lesser), ('greater', greater)) for w in 'csoat'})


if __name__ == '__main__':
    main()
