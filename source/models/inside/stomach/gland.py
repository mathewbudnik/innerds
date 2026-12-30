"""Step 7c: one acid making gland, about 75 times enlarged and shortened: a pit with three tubes, the front one and the pit cut open. A diagram: every cell is
placed by rule in the zones of research/inside/stomach/look.md, section 4 (pit a quarter of the depth, neck and pink zone two fifths, chief cells a third).
Own axes in mm: x right, y up, z toward the viewer. Writes tmp/gland.npz; parts.py puts it in its place."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from mesh import TMP, carve, ease, loops, mix, noise, normals, run, thin, unit, used
from vessels import soft_line, tube

TOP, PIT, PINK, END = 45., 22., -14., -43.                                   # heights where the zones begin and end
CUT = 1.3                                                                    # the cut plane lies so far in front of the middle
rng = np.random.default_rng(41)


class Pipe:
    """A tube of cells along a line: s along it, turn around it, r from its middle."""

    def __init__(self, pts, inner, outer):
        self.p = soft_line(np.array(pts, float), .25)
        self.s = run(self.p)
        self.t = unit(np.gradient(self.p, axis=0))
        self.u = unit(np.array([1., 0, 0]) - self.t * self.t[:, :1])
        self.w = np.cross(self.t, self.u)
        self.inner, self.outer, self.long = inner, outer, self.s[-1]

    def at(self, s, turn, r):
        g = lambda a: np.stack([np.interp(s, self.s, a[:, k]) for k in range(3)], -1)
        return g(self.p) + g(self.t) * (np.clip(s, None, 0) + np.clip(s - self.long, 0, None))[..., None] + (g(self.u) * np.cos(turn)[..., None] + g(self.w) * np.sin(turn)[..., None]) * r[..., None]


def spread(x, y, w, wide, high, fixed_y=None, rounds=26):
    """Even out seeds on a strip that closes on itself in x; w: how much room each likes."""
    for k in range(rounds):
        q = np.c_[rng.uniform(0, wide, 9000), rng.uniform(*high, 9000)]
        dx = (q[:, :1] - x + wide / 2) % wide - wide / 2
        d = dx ** 2 + (q[:, 1:] - y) ** 2 - w
        i = d.argmin(1)
        n = np.bincount(i, minlength=len(x))
        x = (x + np.bincount(i, dx[np.arange(len(q)), i], len(x)) / n.clip(1)) % wide
        y = np.where(n > 0, np.bincount(i, q[:, 1], len(x)) / n.clip(1), y)
    return x, y


def cell(pipe, x, y, w, i, wide, r0, r1, bulge, seg=10, gap=.965, narrow=.55):
    """The body of cell i: as wide as its neighbors leave room, round at both ends, narrower toward the channel."""
    dx = (x - x[i] + wide / 2) % wide - wide / 2
    dy = y - y[i]
    near = np.argsort(dx ** 2 + dy ** 2)[1:14]
    th = np.arange(seg) / seg * 2 * np.pi
    e = np.c_[np.cos(th), np.sin(th)]
    dot = e @ np.stack([dx[near], dy[near]])
    lim = np.where(dot > 1e-6, ((dx[near] ** 2 + dy[near] ** 2) + w[i] - w[near]) / (2 * np.maximum(dot, 1e-6)), 9)
    rho = -np.log(np.exp(-lim * 4.5).sum(1)) / 4.5                            # the corners a little round
    rho = np.clip(rho, .25, 4.2) * gap
    psi = np.radians([-62, -28, 6, 38, 66])
    c, s = np.sign(np.sin(psi)) * np.abs(np.sin(psi)) ** .62, np.cos(psi) ** .42
    mid = wide / (2 * np.pi)
    rad = (r0 + r1) / 2 + c * (r1 - r0) / 2
    taper = np.interp(c, [-1, .3, 1], [narrow, 1, .98 + .1 * bulge])
    R = np.concatenate([[r0], np.repeat(rad, seg), [r1 + .25 * bulge]])
    X = np.concatenate([[0], (rho[None] * e[None, :, 0] * (s * taper)[:, None]).ravel(), [0]])
    Y = np.concatenate([[0], (rho[None] * e[None, :, 1] * (s * np.maximum(taper, .9))[:, None]).ravel(), [0]])
    v = pipe.at(y[i] + Y, (x[i] + X) / mid, R)
    k = 1 + np.arange(5 * seg).reshape(5, seg)
    a, b, c_, d = k[:-1].ravel(), np.roll(k, -1, 1)[:-1].ravel(), np.roll(k, -1, 1)[1:].ravel(), k[1:].ravel()
    f = np.concatenate([np.stack([a, b, c_], 1), np.stack([a, c_, d], 1), np.stack([np.zeros(seg, int), np.roll(k[0], -1), k[0]], 1), np.stack([np.full(seg, len(v) - 1), k[-1], np.roll(k[-1], -1)], 1)])
    q = v[f] - v.mean(0)
    return v, (f if np.einsum('ij,ij->', q[:, 0], np.cross(q[:, 1], q[:, 2])) > 0 else f[:, ::-1])


def ball(c, r, seg=9):
    psi = np.radians([-50, -12, 26, 60])
    th = np.arange(seg) / seg * 2 * np.pi
    v = np.concatenate([[[0, 0, -1.]], np.stack([np.cos(psi)[:, None] * np.cos(th), np.cos(psi)[:, None] * np.sin(th), np.repeat(np.sin(psi)[:, None], seg, 1)], -1).reshape(-1, 3), [[0, 0, 1.]]])
    k = 1 + np.arange(4 * seg).reshape(4, seg)
    a, b, c_, d = k[:-1].ravel(), np.roll(k, -1, 1)[:-1].ravel(), np.roll(k, -1, 1)[1:].ravel(), k[1:].ravel()
    f = np.concatenate([np.stack([a, b, c_], 1), np.stack([a, c_, d], 1), np.stack([np.zeros(seg, int), np.roll(k[0], -1), k[0]], 1), np.stack([np.full(seg, len(v) - 1), k[-1], np.roll(k[-1], -1)], 1)])
    return c + v * r, f


def sliced(v, f, z):
    """What lies behind the cut plane, and the flat face of the cut."""
    if v[:, 2].max() <= z:
        return (v, f), None
    if v[:, 2].min() >= z - .05:
        return None, None
    v, f, w, _ = carve(v, f, v[:, 2] - z)
    f = f[w[f].sum(1) < 0]
    if len(f) < 4:
        return None, None
    ring = max(loops(f), key=len) if len(loops(f)) else []
    cap = None
    if len(ring) > 2:
        q = np.concatenate([v[ring], v[ring].mean(0)[None]])
        n = len(ring)
        cap = q, np.stack([np.roll(np.arange(n), -1), np.arange(n), np.full(n, n)], 1)
        if np.cross(q[cap[1][0, 1]] - q[cap[1][0, 0]], q[cap[1][0, 2]] - q[cap[1][0, 0]])[2] < 0:
            cap = q, cap[1][:, ::-1]
    f, v = used(f, v)
    return (v, f), cap


class Pile:
    def __init__(self):
        self.d = {}

    def put(self, kind, v, f, n=None):
        self.d.setdefault(kind, []).append((v, normals(v, f) if n is None else n, f))

    def save(self, out, limits):
        for kind, x in self.d.items():
            k = np.cumsum([0] + [len(v) for v, _, _ in x])
            v, n, f = np.concatenate([a[0] for a in x]), np.concatenate([a[1] for a in x]), np.concatenate([a[2] + j for a, j in zip(x, k)])
            g = thin(v, n, f, limits.get(kind, .17), .14, name='gland-' + kind.replace(' ', ''))
            g, v, n = used(g, v, n)
            print(f'{kind:14}{len(x):6} pieces{len(f):8} ->{len(g):7}')
            out |= {f'{kind}/v': v, f'{kind}/n': n, f'{kind}/f': g}


def main():
    P = Pile()
    # the pit and the three tubes that open into it
    center = [(0, TOP - .5, 0), (.6, 36, .2), (-.4, 28, .4), (0, PIT - 1, .6)]
    pit = Pipe(center, None, None)
    root = np.array([0, PIT + .5, .6])
    lines = [[root, (.3, 14, .9), (-1.4, 2, .6), (1.2, -14, .4), (-.6, -30, .8), (.2, END, .6)],
             [root + [-1.2, -.6, -1.5], (-7.0, 14, -4.2), (-12.4, 3, -6.0), (-11.2, -13, -5.4), (-13.0, -29, -6.4), (-11.6, END + 1.5, -5.6)],
             [root + [1.2, -.6, -1.5], (7.2, 14.5, -4.6), (12.2, 4, -6.4), (13.2, -11, -5.8), (11.4, -27, -6.6), (12.8, END - 1.5, -6.0)]]
    tubes = [Pipe(q, None, None) for q in lines]

    # ---------------- the bed: loose tissue behind and between
    h = .62
    bx, by = np.arange(-27, 27.01, h), np.arange(END - 8, TOP + .01, h)
    X, Y = np.meshgrid(bx, by, indexing='ij')
    bq = np.stack([X.ravel(), Y.ravel()], 1)
    low = np.full(len(bq), -5.2)
    low += 1.0 * noise(np.c_[bq, 0 * bq[:, 0]], 13, 301) + .45 * noise(np.c_[bq, 0 * bq[:, 0]], 4.5, 302)
    for pipe, r in [(t, 5.7) for t in tubes]:
        d, i = cKDTree(pipe.p[:, :2]).query(bq)
        z = pipe.p[i, 2]
        low = np.maximum(low, mix(z - 1.2, low, np.interp(d, [0, r, r + 3.5, r + 7], [0, 0, 1, 1])))      # it rises around each tube and holds it by a third
    d, i = cKDTree(pit.p[:, :2]).query(bq)
    low = np.where(d < 13, np.maximum(low, mix(-1.5, low, ease(d, 8.5, 13))), low)
    for pipe, r in ((tubes[0], 4.9), (pit, None)):                           # behind what is cut open it lies deep, so that one looks at cells and not at it
        d, i = cKDTree(pipe.p[:, :2]).query(bq)
        r = mix(8.0, 5.6, pipe.s[i] / pipe.long) if r is None else r
        low = np.where(d < r + .3, np.minimum(low, mix(pipe.p[i, 2] - r - .4, low, ease(d, r * .86, r + .3))), low)
    ground = cKDTree(bq)
    axis = np.concatenate([tubes[0].p, pit.p])

    def fill(pipe, zones, wide, opened, seed_gap):
        """zones: kind, from s, to s, size of a cell, inner and outer radius (each a pair for both ends of the zone), bulge."""
        X, Y, W, K = [], [], [], []
        lo, hi = zones[0][0][1], zones[-1][0][2]
        for zone in zones:
            s0, s1 = zone[0][1], zone[0][2]
            total = wide * (s1 - s0)
            for (kind, _, _, size, r0, r1, bulge, share) in zone:
                n = max(int(round(total * share / size ** 2)), 1)
                X.append(rng.uniform(0, wide, n)); Y.append((np.arange(n) + rng.uniform(.2, .8, n)) / n * (s1 - s0) + s0); W.append(np.full(n, (size / 2) ** 2 * .9))
                K += [(kind, r0, r1, bulge, s0, s1)] * n
        x, y, w = np.concatenate(X), np.concatenate(Y), np.concatenate(W)
        x, y = spread(x, y, w, wide, (lo, hi))
        # seeds outside keep the last row of cells in bounds
        xb = np.concatenate([np.arange(0, wide, 2.6)] * 2)
        yb = np.concatenate([np.full(len(xb) // 2, lo - 1.5), np.full(len(xb) // 2, hi + 1.5)])
        x2, y2, w2 = np.concatenate([x, xb]), np.concatenate([y, yb]), np.concatenate([w, 0 * xb + 1.5])
        for i, (kind, r0, r1, bulge, s0, s1) in enumerate(K):
            t = np.clip((y[i] - s0) / (s1 - s0), 0, 1)
            a, b = mix(r0[0], r0[1], t), mix(r1[0], r1[1], t) + rng.normal() * .10
            v, f = cell(pipe, x2, y2, w2, i, wide, a, b, bulge, narrow={'pit-cells': .62, 'parietal-cells': .38, 'neck-cells': .5}.get(kind, .62))
            mid = wide / (2 * np.pi)
            far_out = {'pit-cells': .80, 'chief-cells': .70, 'neck-cells': .68, 'parietal-cells': .52}[kind]      # how far out the nucleus sits
            c = pipe.at(y2[i:i + 1], x2[i:i + 1] / mid, np.array([mix(a, b, far_out)]))[0]
            nr = {'pit-cells': .52, 'neck-cells': .50, 'parietal-cells': .78, 'chief-cells': .62}[kind]
            m = v.mean(0)
            if v[:, 2].max() < low[ground.query(v[v[:, 2].argmax(), :2])[1]]:
                continue
            if not opened:
                if np.linalg.norm(axis - m, axis=1).min() > (6.6 if m[1] > PIT - 2 else 5.6):
                    P.put(kind, v, f)
                continue
            body, cap = sliced(v, f, c_plane)
            if body is None:
                continue
            P.put(kind, *body)
            if cap is not None:
                P.put(kind + ' cut', *cap)
                nv, nf = ball(c, nr)
                part, disc = sliced(nv, nf, c_plane + .05)
                if disc is not None and np.ptp(disc[0][:, 0]) > .35:
                    P.put('nucleus', *disc)
        return x, y, w, K

    c_plane = CUT
    # pit cells: tall, from the surface down
    fill(pit, [[('pit-cells', 0., pit.long - .5, 2.25, (3.4, 1.7), (8.0, 5.6), .25, 1.)]], 2 * np.pi * 5.0, True, 0)
    for j, pipe in enumerate(tubes):
        L = pipe.long
        s = lambda h: np.interp(-h, -pipe.p[:, 1], pipe.s)
        wide = 2 * np.pi * 3.4
        neck, pink, chief = s(PIT - 1.4), s(8.), s(PINK)
        K = fill(pipe, [
            [('neck-cells', neck, pink, 2.2, (1.15, 1.1), (4.0, 4.2), .3, .62), ('parietal-cells', neck, pink, 3.7, (1.7, 1.6), (5.3, 5.6), 1.2, .38)],
            [('parietal-cells', pink, chief, 4.1, (1.5, 1.5), (5.8, 5.8), 1.5, .66), ('neck-cells', pink, chief, 2.3, (1.05, 1.05), (4.2, 4.3), .3, .16), ('chief-cells', pink, chief, 2.8, (1.05, 1.05), (4.4, 4.5), .3, .18)],
            [('chief-cells', chief, L, 2.75, (1.05, .9), (4.6, 4.7), .35, .90), ('parietal-cells', chief, L, 3.9, (1.6, 1.6), (5.7, 5.7), 1.4, .10)]], wide, j == 0, 0)
        # the blind end: a cap of chief cells
        x0 = pipe.at(np.array([L]), np.zeros(1), np.zeros(1))[0]
        d0 = pipe.t[-1]
        for a_, tilt in [(0, 0)] + [(k / 5 * 2 * np.pi, 1.0) for k in range(5)]:
            d = unit(d0 * np.cos(tilt) + (pipe.u[-1] * np.cos(a_) + pipe.w[-1] * np.sin(a_)) * np.sin(tilt))
            v, f = ball(x0 + d * 2.75, 1.0, 11)
            q = v - (x0 + d * 2.75)
            along = q @ d
            v = x0 + d * 2.75 + (q - along[:, None] * d) * 1.62 + along[:, None] * d * 1.85
            if j == 0:
                body, cap = sliced(v, f, c_plane)
                if body is not None:
                    P.put('chief-cells', *body)
                if cap is not None:
                    P.put('chief-cells cut', *cap)
                    disc = sliced(*ball(x0 + d * 3.3, .62), c_plane + .05)[1]
                    if disc is not None:
                        P.put('nucleus', *disc)
            else:
                P.put('chief-cells', v, f)
        # a few hormone cells, wedged in on the outer side
        x, y, w, kinds = K
        lo, hi = pink + 2, chief + 9
        for k in range(5):
            y0, a_ = mix(lo, hi, (k + rng.uniform(.2, .8)) / 5), rng.uniform(.15, .85) * np.pi if j else rng.choice([rng.uniform(-.1, .12), np.pi + rng.uniform(-.12, .1)]) + .25
            best = None
            for _ in range(60):                                              # where three cells meet there is room
                yy, aa = y0 + rng.uniform(-2, 2), a_ + rng.uniform(-.5, .5)
                dx = (aa * 3.4 - x + wide / 2) % wide - wide / 2
                m = np.sort(dx ** 2 + (yy - y) ** 2 - w)[0]
                best = max(best or (-99,), (m, yy, aa))
            c = pipe.at(np.array([best[1]]), np.array([best[2]]), np.array([4.75]))[0]
            o = unit(c - pipe.at(np.array([best[1]]), np.zeros(1), np.zeros(1))[0])
            v, f = ball(c, 1., 11)
            q = v - c
            v = c + q * 1.05 + (q @ pipe.t[len(pipe.t) // 2])[:, None] * pipe.t[len(pipe.t) // 2] * .55 + (q @ o)[:, None] * o * .15
            if j == 0:
                body, cap = sliced(v, f, c_plane)
                if body is not None:
                    P.put('hormone-cells', *body)
                if cap is not None:
                    P.put('hormone-cells cut', *cap)
            else:
                P.put('hormone-cells', v, f)

    # ---------------- the bed itself, the surface of the stomach on top, the thin muscle below
    edge = np.minimum.reduce([26 - np.abs(bq[:, 0]) + 1.6 * noise(np.c_[bq, 0 * bq[:, 0]], 12, 303) + .6 * noise(np.c_[bq, 0 * bq[:, 0]], 4, 304), TOP - 2.2 - bq[:, 1] + .0 * bq[:, 0], bq[:, 1] - (END - 4.2) - .5 * np.sin(bq[:, 0] / 5)])
    front, back = np.c_[bq, low], np.c_[bq, np.full(len(bq), -13.) + .8 * noise(np.c_[bq, 0 * bq[:, 0]], 10, 305)]
    from bodies import shell
    from fat import grid
    f = grid(len(bx), len(by))
    n = np.cross(front[f[:, 1]] - front[f[:, 0]], front[f[:, 2]] - front[f[:, 0]])
    f = f if n[:, 2].mean() > 0 else f[:, ::-1]
    v, g, w, more = carve(np.c_[bq, 0 * bq[:, 0]], f, edge, [front, back])
    g = g[w[g].sum(1) > 0]
    b = shell(g, v, more[0], more[1], np.zeros((len(v), 2)), np.tile([0., 1, 0], (len(v), 1)), .10, .3, rows=(0., .15, .85, 1.), bulge=.10, name='bed', bend=.06)
    out = {'bed/v': b['v'], 'bed/n': b['n'], 'bed/f': b['f']}
    print('bed', len(b['f']))
    # the thin muscle: two flat bundles across
    for k, (y0, high, z0, z1) in enumerate(((END - 6.6, 2.3, -12.5, -2.2), (END - 9.6, 1.6, -12.8, -3.0))):
        u, ang = np.arange(-25.5, 25.6, .8), np.arange(18) / 18 * 2 * np.pi
        cx, cy = np.sign(np.cos(ang)) * np.abs(np.cos(ang)) ** .5, np.sign(np.sin(ang)) * np.abs(np.sin(ang)) ** .6
        ends_ = np.sqrt(np.clip(1 - (np.abs(u) / 25.6) ** 14, 0, 1)).clip(.15)
        ring = np.stack([np.stack([np.full(18, a), y0 + .5 * np.sin(a / 5) + .35 * np.sin(a / 2.3 + k) + cy * high * e, (z0 + z1) / 2 + cx * (z1 - z0) / 2 * mix(1, e, .3)], 1) for a, e in zip(u, ends_)])
        m = len(u)
        i = np.arange(m * 18).reshape(m, 18)
        a, b_, c, d_ = i[:-1].ravel(), np.roll(i, -1, 1)[:-1].ravel(), np.roll(i, -1, 1)[1:].ravel(), i[1:].ravel()
        f = np.concatenate([np.stack([a, b_, c], 1), np.stack([a, c, d_], 1), [[i[0, 0], i[0, j + 1], i[0, j]] for j in range(1, 17)], [[i[-1, 0], i[-1, j], i[-1, j + 1]] for j in range(1, 17)]])
        v = ring.reshape(-1, 3)
        o = v[f] - v.mean(0)
        f = f if np.einsum('ij,ij->', o[:, 0], np.cross(o[:, 1], o[:, 2])) > 0 else f[:, ::-1]
        v = v + normals(v, f) * (.22 * noise(v * [.25, 1, 1], 1.7, 306 + k))[:, None]
        P.put('band', v, f)
    # small blood vessels climb between the tubes
    for pts, r in (([(-5.6, END - 3, -5.5), (-6.4, -28, -3.6), (-5.2, -10, -3.4), (-6.6, 4, -3.2), (-9.4, 16, -3.6), (-11, 30, -3.4), (-13, 39, -3.6)], .62), ([(6.6, END - 3, -5.4), (5.8, -26, -3.6), (7.0, -8, -3.4), (6.0, 6, -3.4), (9.6, 18, -3.8), (11.5, 31, -3.4), (14.5, 39, -3.6)], .55),
                   ([(-20.5, END - 2, -5), (-19.4, -26, -3.9), (-20.6, -4, -4.1), (-18.6, 14, -4), (-17, 29, -3.8), (-13, 39, -3.6)], .5), ([(20.8, END - 2, -5), (20.2, -20, -4.1), (21.2, 0, -4.2), (18.8, 18, -4), (17.6, 32, -3.8), (14.5, 39, -3.6)], .5)):
        c = soft_line(np.array(pts, float), .8)
        i = cKDTree(front[:, :2]).query(c[:, :2])[1]
        c[:, 2] = np.maximum(front[i, 2] + r * .15, c[:, 2] - 9)
        from scipy.ndimage import gaussian_filter1d
        c[:, 2] = gaussian_filter1d(c[:, 2], 2, mode='nearest')
        v, f, _ = tube(c, np.full(len(c), r), 7)
        P.put('capillary', v, f)
    # the surface of the stomach on both sides of the pit: a row of pit cells seen from the side, cut like the pit
    for side in (-1, 1):
        for x0 in np.arange(9.6, 25.5, 1.95):
            for z0 in np.arange(-10.6, 2.6, 2.1):
                c = np.array([side * (x0 + rng.uniform(-.15, .15) + (1.0 if int((z0 + 20) / 2.1) % 2 else 0)), TOP - 1.4 + .9 * ease(12.5 - x0, 0, 5) + rng.normal() * .10, z0])
                v, f = ball([0, 0, 0], 1., 6)
                v = np.sign(v) * np.abs(v) ** .72 * [1.0, 2.5, 1.06] + c
                body, cap = sliced(v, f, 1.6)
                if body is not None:
                    P.put('pit-cells', *body)
                if cap is not None:
                    P.put('pit-cells cut', *cap)
                    disc = sliced(*ball(np.array([c[0] + rng.normal() * .08, c[1] - 1.25 + rng.normal() * .12, 1.55]), .50), 1.65)[1]
                    P.put('nucleus', *disc)
    P.save(out, {'capillary': .06, 'band': .10, 'nucleus': .03})
    np.savez(f'{TMP}/gland.npz', **out)
    print('gland', sum(len(x) for k, x in out.items() if k.endswith('/f')), 'triangles')


if __name__ == '__main__':
    main()
