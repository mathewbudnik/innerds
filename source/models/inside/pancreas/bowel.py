"""Step 7: the duodenum. BodyParts3D's is a solid body; here it gets a wall 3 mm thick (our choice), crosswise folds (big and small in turn, half to two thirds
of the way round, crowded below the large papilla) and a lengthwise cut, so that its front half comes off. The folds are drawn by rule. Writes tmp/bowel.npz, tmp/bowel.png."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from atlas import charts, lay, picture, split
from mesh import TMP, ease, noise, normals, thin, unit, used
from skin import hexa, mix

THICK = 3.0
CUT = 46., 212.                                                              # the front half reaches from here to there, in degrees round the bowel (0 faces the gland, 90 the front)
STEP = .5
ROWS = (-1.25, -.96, -.72, -.36, 0, .36, .72, .96, 1.25)                      # rows of points across a fold, in shares of its half thickness: they follow its crest, so that its edge is smooth
LEAN = .30                                                                   # the folds lean downstream by this share of their height
COAT, LINING, DEEP, MUSCLE, UNDER = hexa('#c26c68'), hexa('#e58f7a'), hexa('#d4705c'), hexa('#b85a58'), hexa('#ecc9b6')   # coat: the living stomach stands in for it; lining: look.md; muscle and submucosa by eye, as on the stomach page


class Bowel:
    def __init__(self):
        z, P = np.load(f'{TMP}/bowel_line.npz'), np.load(f'{TMP}/lines.npz')
        s0 = np.arange(len(z['c'])) * .5
        self.s = np.arange(0, s0[-1] - 13, STEP)                             # cut off before its last sharp bend
        g = lambda a: np.stack([np.interp(self.s, s0, a[:, k]) for k in range(a.shape[1])], 1)
        self.c, self.t = g(z['c']), unit(g(z['t']))
        u = g(z['u']); self.u = unit(u - self.t * (u * self.t).sum(1, keepdims=True)); self.w = np.cross(self.t, self.u)
        R = gaussian_filter1d(gaussian_filter1d(z['R'], 3, axis=0, mode='nearest'), 5, axis=1, mode='wrap')
        self.R0 = g(R)
        self.spots = {k: self.spot(P[k]) for k in ('major', 'minor')}
        rng = np.random.default_rng(12)
        self.folds = []
        s, k, sm = 24., 0, self.spots['major'][0]
        while s < self.s[-1] - 5:
            crowd = ease(s, sm + 4, sm + 14)
            big = k % 2 == 0
            self.folds.append((s, rng.uniform(0, 360), rng.uniform(82, 118) if big else rng.uniform(50, 85), (rng.uniform(4.0, 5.3) if big else rng.uniform(1.6, 2.6)) * ease(s, 14, 48) * (.86 + .14 * crowd),
                               rng.uniform(-1.6, 1.6), rng.uniform(0, 6.3), rng.uniform(.50, .66)))
            s += (rng.uniform(2.9, 3.9) - .6 * crowd) ; k += 1

    def crests(self, a):
        """Where the crest of each fold runs, mm along the bowel, at each turn: never closer than 2.2 mm to the one before."""
        out, last = [], -9.
        for s, mid, half, h, tilt, ph, w in self.folds:
            x = (a - mid + 180) % 360 - 180
            last = np.maximum(s + tilt * np.sin(np.radians(x)) + .5 * np.sin(np.radians(a) * 3 + ph) + .08 * np.sin(np.radians(a) * 7 + 2 * ph), last + 2.2)
            out.append(last)
        return np.array(out)

    def rows(self, a):
        """The places along the bowel of every point of the lining, one row for each line of points."""
        C = self.crests(a); w = np.array([f[6] for f in self.folds])[:, None]
        out = [np.linspace(0, 1, 34)[:-1, None] * (C[0] + ROWS[0] * w[0])]
        for i in range(len(C)):
            out.append(C[i] + np.array(ROWS)[:, None] * w[i])
            lo = C[i] + ROWS[-1] * w[i]; hi = C[i + 1] + ROWS[0] * w[i + 1] if i + 1 < len(C) else np.full(len(a), self.s[-1])
            m = 7 if i + 1 < len(C) else 14
            out.append(lo + (hi - lo) * np.linspace(0, 1, m + 2)[1:-1 if i + 1 < len(C) else None, None])
        return np.concatenate(out)

    def spot(self, p):
        i = np.argmin(np.linalg.norm(self.c - p, axis=1))
        d = p - self.c[i]
        return self.s[i], np.degrees(np.arctan2(d @ self.w[i], d @ self.u[i])) % 360

    def outer(self, a):
        """Half width of the outside at the turns a (degrees), for every ring."""
        x = np.asarray(a) / 360 * self.R0.shape[1]
        i = np.floor(x).astype(int); q = x - i; n = self.R0.shape[1]
        return self.R0[:, i % n] * (1 - q) + self.R0[:, (i + 1) % n] * q

    def raised(self, a, S):
        """How far the lining stands above its floor, at the places S along the bowel."""
        a = np.asarray(a, float)
        A = a[None]
        up = np.zeros(S.shape)
        r = 8.
        hush = np.ones_like(up)
        for k, big in (('major', 6.2), ('minor', 3.6)):
            s, t = self.spots[k]
            y, x = S - s, np.radians((A - t + 180) % 360 - 180) * r
            hush *= 1 - np.exp(-((x / big) ** 2 + ((y - (2.5 if k == 'major' else 0)) / (big * (1.15 if k == 'major' else 1))) ** 2) ** 2)
        for (s, mid, half, h, tilt, ph, w), line in zip(self.folds, self.crests(a)):
            x = (A - mid + 180) % 360 - 180
            m = np.abs(S - line) < 5
            ends = np.clip(1 - np.abs(x / half) ** 2.4, 0, 1)
            hh = h * ends * (1 + .07 * np.sin(np.radians(A) * 5 + ph))
            y = (S - line) / w
            up = np.where(m, np.maximum(up, hh * (.90 * np.clip(1 - np.abs(y) ** 2.6, 0, 1) ** .55 + .10 * np.exp(-(y / 2.4) ** 2))), up)
        up = up * hush
        self.lean = LEAN * up
        # round the large papilla: a hood above it that comes down on both sides, a ridge over the bile duct, and a ridge below
        s, t = self.spots['major']
        y, x = S - s, np.radians((A - t + 180) % 360 - 180) * r
        ang = np.arctan2(x, -(y - .5)); rad = np.hypot(x, (y - .5) * .95)
        hood = 2.7 * np.exp(-((rad - 6.0 + .3 * np.cos(3 * ang)) / 1.05) ** 2) * ease(1.95 - np.abs(ang), 0, .8)
        above = 1.9 * np.exp(-(x / 2.5) ** 2) * ease(y, -13, -7) * ease(-y, 0, 2)
        below = (1.7 * np.exp(-(x / 1.05) ** 2) + .5 * np.exp(-(x / 2.4) ** 2)) * ease(y, 5.0, 7.5) * ease(-y, -21, -13)
        up = np.maximum(np.maximum(up, hood), above) + below * (1 - .5 * np.clip(up / 3, 0, 1))
        foot = .8 * np.exp(-((np.hypot(x, y - 1.8) - 4.3) / 1.2) ** 2)
        up = np.maximum(up, foot)
        s2, t2 = self.spots['minor']
        y2, x2 = S - s2, np.radians((A - t2 + 180) % 360 - 180) * r
        up = np.maximum(up, .35 * np.exp(-((np.hypot(x2, y2) - 2.4) / .8) ** 2))
        # the beds of both papillae
        self.bed = np.exp(-(np.hypot(x, y - 1.0) / 2.9) ** 8), np.exp(-(np.hypot(x2, y2) / 1.55) ** 8)
        P = self.place(a, np.full(S.shape, 8.), S)
        up = up + .04 * noise(P, 1.5, 41) + .14 * noise(P, 4, 42)
        return up - .9 * self.bed[0] - .7 * self.bed[1]

    def place(self, a, r, S=None):
        A = np.radians(np.asarray(a, float))[None, :, None]
        g = (lambda x: x[:, None]) if S is None else (lambda x: np.stack([np.interp(S, self.s, x[:, k]) for k in range(3)], -1))
        return g(self.c) + (g(self.u) * np.cos(A) + g(self.w) * np.sin(A)) * r[..., None]


GIRTH = 10.5 * np.pi / 180                                                    # mm of the outside for one degree round the bowel


def trees(length):
    """The fine vessels of the outside, as they come in life: over the edge that faces the gland, forking like twigs and thinning out toward the outer curve.
    Drawn by rule. Points (mm along the bowel, mm round it from that edge) and half widths."""
    rng = np.random.default_rng(31)
    P, W = [], []
    def grow(p, way, w, left, level):
        n = int(rng.uniform(5.5, 10) / .12) if level else int(rng.uniform(4, 8) / .12)
        bend = rng.uniform(-.012, .012)
        for _ in range(n):
            way = way + bend + rng.normal() * .035
            p = p + .12 * np.array([np.sin(way), np.cos(way) * left])
            w *= .9975
            P.append(p); W.append(w)
            if abs(p[1]) > 32.5 or not 0 < p[0] < length or np.cos(way) < .05:
                return
            if rng.random() < .012 and w > .07:                              # a twig on the way
                grow(p, way + rng.choice([-1, 1]) * rng.uniform(.6, 1.0), w * .45, left, 9)
        if level < 4 and w > .05:
            s = rng.choice([-1, 1])
            grow(p, way + s * rng.uniform(.35, .65), w * rng.uniform(.55, .72), left, level + 1)
            grow(p, way - s * rng.uniform(.12, .40), w * rng.uniform(.74, .86), left, level + 1)
    for left in (1, -1):
        s = rng.uniform(2, 6)
        while s < length:
            grow(np.array([s, left * .5]), rng.uniform(-.25, .25), rng.uniform(.17, .27), left, 0)
            s += rng.uniform(8, 12)
    return cKDTree(np.array(P)), np.array(W)


def quads(rows, cols):
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def main():
    B = Bowel()
    print('folds', len(B.folds), 'papillae at', {k: (round(float(s)), round(float(t))) for k, (s, t) in B.spots.items()}, 'mm along and degrees round, length', B.s[-1].round())
    net = trees(B.s[-1])
    pieces = {}
    edge = {}
    for name, a0, a1, cols in (('duodenum-front', *CUT, 62), ('duodenum', CUT[1], CUT[0] + 360, 76)):
        a = np.linspace(a0, a1, cols)
        S = B.rows(a); n = len(S)
        up = B.raised(a, S)
        R = B.outer(a); R = np.stack([np.interp(S[:, k], B.s, R[:, k]) for k in range(cols)], 1)
        r = R - THICK - up
        r = np.maximum(r, 1.6 + .3 * (r - 1.6).clip(-3, 0))
        T = np.stack([np.interp(S, B.s, B.t[:, k]) for k in range(3)], -1)
        P = B.place(a, R, S)
        In, Out = B.place(a, r, S) + T * B.lean[..., None], B.place(a, R + .30 * noise(P, 11, 45) + .10 * noise(P, 3.2, 46), S)
        f = quads(n, cols)
        shapes = []                                                          # v, n, f, kind (0 outside, 1 lining, 2 cut), what the painter wants
        fo = f; ni = normals(In.reshape(-1, 3), f)
        mid = B.place(a, 0 * R, S).reshape(-1, 3)
        def facing(v, f, sign):
            nn = normals(v, f)
            return (f, nn) if ((nn * (v - mid)).sum(1).mean() > 0) == (sign > 0) else (f[:, ::-1], -nn)
        for X, sign, kind in ((Out, 1, 0), (In, -1, 1)):
            v = X.reshape(-1, 3); g, nn = facing(v, f, sign)
            lock = np.zeros((n, cols), bool); lock[[0, -1]] = lock[:, [0, -1]] = True
            shapes.append((v, nn, g, kind, lock.ravel(), np.stack([up.ravel() if kind else 0 * up.ravel(), S.ravel(), np.tile(a, n), (np.maximum(B.bed[0], B.bed[1]) if kind else 0 * up).ravel()], 1)))
        # cut faces: along both edges and at both ends; the outer and inner edge points are those of the walls
        def face(o, i, m=5):
            q = np.linspace(0, 1, m)[None, :, None]
            v = (o[:, None] * (1 - q) + i[:, None] * q)
            return v.reshape(-1, 3), quads(len(o), m), m
        for o, i, way in ((Out[:, 0], In[:, 0], -1), (Out[:, -1], In[:, -1], 1), (Out[0], In[0], 0), (Out[-1], In[-1], 2)):
            v, g, m = face(o, i)
            nn = normals(v, g)
            if way in (0, 2):
                want = B.t[0] * -1 if way == 0 else B.t[-1]; ok = (nn @ want).mean() > 0
            else:
                j = 0 if way < 0 else -1
                tang = Out[:, j] - Out[:, 1 if j == 0 else -2]; ok = (nn * np.repeat(tang, m, 0)).sum(1).mean() > 0
            g, nn = (g, nn) if ok else (g[:, ::-1], -nn)
            lock = np.zeros((len(o), m), bool); lock[:, [0, -1]] = True; lock[[0, -1]] = True
            e = cKDTree(np.concatenate([i + (np.roll(i, -1, 0) - i) * x for x in (0, .33, .67)][:3])); e2 = cKDTree(o)
            shapes.append((v, nn, g, 2, lock.ravel(), np.stack([e.query(v)[0], e2.query(v)[0], 0 * v[:, 0], 0 * v[:, 0]], 1)))
        done = []
        for v, nn, g, kind, lock, more in shapes:
            err, bend = ((.06, .30), (.04, .24), (.05, .2))[kind]
            h = thin(v, nn, g, err, bend, lock, name='bowel')
            h, v, nn, more = used(h, v, nn, more)
            done.append((v, nn, h, np.full(len(h), kind), more))
        k = np.cumsum([0] + [len(x[0]) for x in done])
        pieces[name] = tuple(np.concatenate([x[j] for x in done]) for j in (0, 1)) + (np.concatenate([x[2] + j for x, j in zip(done, k)]), np.concatenate([x[3] for x in done]), np.concatenate([x[4] for x in done]))
        print(name, [len(x[2]) for x in done])
    names = list(pieces)
    k = np.cumsum([0] + [len(pieces[x][0]) for x in names])
    v, nn, more = (np.concatenate([pieces[x][j] for x in names]) for j in (0, 1, 4))
    f = np.concatenate([pieces[x][2] + j for x, j in zip(names, k)]); kind = np.concatenate([pieces[x][3] for x in names]); part = np.repeat(np.arange(len(names)), [len(pieces[x][2]) for x in names])
    # lay the charts by where they lie on the tube, not by how the folds face
    near = cKDTree(B.c); c = v[f].mean(1); axis = B.c[near.query(c)[1]]
    face, out_ = unit(nn[f].mean(1)), unit(c - axis)
    steep = np.abs((face * out_).sum(1)) < .55                                # the sides of the folds get charts of their own, or their picture would be stretched
    way = np.where(((kind == 2) | (kind == 1) & steep)[:, None], face, out_)
    lab, ax = charts(v, f, way, tile=20)
    uv, scale = lay(v, f, lab, ax, 1536)

    def color(p, t, b):
        q = more[f[t, 0]] * (1 - b.sum(1))[:, None] + more[f[t, 1]] * b[:, :1] + more[f[t, 2]] * b[:, 1:]
        k = kind[t][:, None]
        # outside: smooth, with fine vessels that run round it
        o = COAT * (1 + .05 * noise(p, 7, 51) + .03 * noise(p, 1.6, 52))[:, None]
        d, i = net[0].query(np.stack([q[:, 1], ((q[:, 2] + 180) % 360 - 180) * GIRTH], 1), k=3, distance_upper_bound=1.2, workers=3)
        w = np.append(net[1], .05)[i]
        ve = (np.exp(-(d / np.maximum(w, .07)) ** 2) * (w / .16).clip(.15, 1) ** .6).max(1)
        o = mix(o, hexa('#a4303a'), .68 * ve[:, None])
        o = o * (1 + .018 * np.sin(np.radians(q[:, 2]) * 60 + 2.5 * noise(p, 6, 60)) * ease(noise(p, 8, 61), -.6, .6))[:, None]      # the lengthwise muscle under the coat
        o = mix(o, o * [1.08, 1.12, 1.12], ease(noise(p, 11, 59), .2, 1.1)[:, None] * .5)
        # lining: paler on the crests, deeper red between, grained by its villi
        h = q[:, 0]
        l = mix(DEEP, LINING, ease(h, -1.2, -.4)[:, None]); l = mix(l, hexa('#efa892'), ease(h, 1.2, 4.0)[:, None] * .8)
        l = l * (1 + .04 * noise(p, .42, 61) + .045 * noise(p, .27, 62) + .025 * noise(p, 6, 63))[:, None]      # the villi: an even velvet
        l = mix(l, hexa('#e8bfa4') * (1 + .1 * noise(p, .5, 64))[:, None], ease(q[:, 3], .35, .75)[:, None])     # the bed of a papilla
        # cut: lining, submucosa, muscle in two layers, coat
        i, u = q[:, 0], q[:, 1]
        fine = 1 + .07 * noise(p, .6, 67)
        x = np.where((i < .62)[:, None], hexa('#d8795f'), UNDER)
        x = np.where(((u < 1.15) & (u > .16))[:, None], np.where((np.abs(u - .48) < .05)[:, None], hexa('#d9938a'), MUSCLE), x)
        x = np.where((u <= .16)[:, None], COAT * 1.1, x) * fine[:, None]
        return np.where(k == 0, o, np.where(k == 1, l, x))
    full = picture(f'{TMP}/bowel.png', v, f, uv, color, 1536)
    print(lab.max() + 1, 'charts,', round(scale, 1), 'dots for a mm,', round(full * 100), '% used')
    v2, f2, u2, n2 = split(v, f, uv, nn)
    out = {}
    for x, i, inner in [(x + tissue, i, inner) for i, x in enumerate(names) for inner, tissue in ((False, ':bowel wall'), (True, ':bowel lining'))]:
        keep, h = np.unique(f2[(part == i) & ((kind > 0) == inner)], return_inverse=True)
        out[f'{x}/v'], out[f'{x}/n'], out[f'{x}/u'], out[f'{x}/f'] = v2[keep].astype(np.float32), n2[keep].astype(np.float32), (u2[keep] / 1536).astype(np.float32), h.reshape(-1, 3)
    np.savez(f'{TMP}/bowel.npz', **out)


if __name__ == '__main__':
    main()
