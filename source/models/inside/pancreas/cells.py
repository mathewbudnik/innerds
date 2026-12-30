"""Step 9: the two enlarged views, both about 700 times larger than life (0.7 mm stands for 1 µm). A wedge of a lobule: 34 acini on a branching duct, three of
them cut open. An islet of 150 µm, cut open in front. All of it drawn by rule; sizes in look.md, section 2. The front is -y. Writes tmp/cells.npz, tmp/cells.png."""
import numpy as np
from scipy.spatial import cKDTree
from atlas import charts, lay, picture, split
from block import tube_field
from lines import smooth
from mesh import TMP, Box, carve, ease, even_out, least, nets, noise, normals, run, soft, thin, triangles, unit, used
from skin import hexa, mix
from tubes import steps, stub, sweep

UM = .7                                                                      # mm for one µm
R0 = 17.5 * UM                                                               # half width of an acinus
FACE = unit(np.array([0, -1, .18]))                                          # the way the cut faces look
rng = np.random.default_rng(21)
rand = lambda k, a: np.modf(np.abs(np.sin((np.asarray(k) + 1) * a) * 43758.5453))[0]


def icosphere(level):
    g = (1 + 5 ** .5) / 2
    v = unit(np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]]))
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    for _ in range(level):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        k, at = np.unique(e, axis=0, return_inverse=True); a, b, c = at.reshape(-1).reshape(3, -1) + len(v)
        v = np.concatenate([v, unit(v[k].mean(1))])
        f = np.concatenate([np.stack([f[:, 0], a, c], 1), np.stack([f[:, 1], b, a], 1), np.stack([f[:, 2], c, b], 1), np.stack([a, b, c], 1)])
    return v, f


def frame(a):
    x = unit(np.cross(a, FACE)); return x, np.cross(a, x)


class Acinus:
    """A short sausage: middle c, way a (from its mouth to its blind end), half width r, half length of its straight part h."""
    def __init__(self, c, a, r, h, k):
        self.c, self.a, self.r, self.h, self.k = np.array(c, float), unit(np.array(a, float)), r, h, k
        n = int((4 * np.pi * r * r + 4 * np.pi * r * h) / 62)
        i = np.arange(n) + .5
        th, ph = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** .5) * i + k
        u = unit(np.stack([np.cos(ph) * np.sin(th), np.sin(ph) * np.sin(th), np.cos(th)], 1) + rng.normal(size=(n, 3)) * .13)
        self.seeds = self.shell(u); self.tree = cKDTree(self.seeds)

    mouth = property(lambda s: s.c - s.a * (s.h + s.r))

    def shell(self, u):
        x, y = frame(self.a)
        g = u @ np.stack([x, y, self.a]) * self.r
        return self.c + g + self.a * np.clip((u[:, 2:3]) * 1.5, -1, 1) * self.h

    def core(self, p):
        t = np.clip((p - self.c) @ self.a, -self.h, self.h)
        q = self.c + t[..., None] * self.a
        return q, np.linalg.norm(p - q, axis=-1)

    def cell(self, p):
        """Which cell, mm to its border, share of the way from the middle line to the outside."""
        q, rad = self.core(p)
        out = q + (p - q) / np.maximum(rad, 1e-6)[..., None] * self.r
        d, i = self.tree.query(out, k=2)
        s = np.linalg.norm(self.seeds[i[..., 0]] - self.seeds[i[..., 1]], axis=-1)
        e = (d[..., 1] ** 2 - d[..., 0] ** 2) / (2 * np.maximum(s, 1e-6))
        return i[..., 0], e * np.clip(rad / self.r, .12, 1), rad / self.r


def cluster():
    """The places: three to be cut open in front, the others packed round and behind them, all with their mouths toward the stalk."""
    root = np.array([2., 6, -66])
    out = [Acinus((-25, -20, 13), (-.55, 0, .83), R0, 6.5, 0), Acinus((21, -22, -12), (.80, 0, .60), R0 * .97, 4.5, 1), Acinus((14, -17, 40), (.18, 0, .98), R0, 7.5, 2)]
    for A in out:
        A.a = unit(A.a - FACE * (A.a @ FACE))
        A.__init__(A.c, A.a, A.r, A.h, A.k)
    pts = [np.linspace(A.c - A.a * A.h, A.c + A.a * A.h, 5) for A in out]
    keep = [np.concatenate([np.linspace(A.mouth, A.mouth - A.a * 9, 4)]) for A in out]
    for _ in range(60000):
        if len(out) == 34:
            break
        z = rng.uniform(-44, 58); w = 24 + (z + 66) * .36
        c = np.array([rng.uniform(-w, w), rng.uniform(-14, 34), z])
        if (c[0] / w) ** 2 + ((c[1] - 10) / 27) ** 2 > 1:
            continue
        a = unit(unit(c - root - [0, 0, 18]) + rng.normal(size=3) * .30)
        r, h = R0 * rng.uniform(.84, 1.06), rng.choice([0, 1.5, 3, 5, 8])
        s = np.linspace(c - a * h, c + a * h, 5)
        if s[:, 1].min() < -14 or any(np.linalg.norm(s[:, None] - q[None], axis=2).min() < r + A.r + .5 for A, q in zip(out, pts)) or any(np.linalg.norm(s[:, None] - q[None], axis=2).min() < r + 3.4 for q in keep):
            continue
        out.append(Acinus(c, a, r, h, len(out))); pts.append(s)
    print(len(out), 'acini')
    return out, root


def stalk(A, root):
    """The branching duct: mouths joined two by two toward the root, then bent round the acini in the way. Lines with half widths."""
    first = [a.mouth - a.a * (9 if a.k < 3 else 2.5) for a in A]
    live = [(p, 1, i) for i, p in enumerate(first)]
    nodes, edges = list(first), []
    while len(live) > 1:
        P = np.array([p for p, _, _ in live]); D = np.linalg.norm(P[:, None] - P[None], axis=2) + 1e9 * np.eye(len(P))
        far = np.linalg.norm(P - root, axis=1)
        cost = D - .35 * np.minimum(far[:, None], far[None])
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        m = (P[i] + P[j]) / 2; m = m + unit(root - m) * min(.45 * D[i, j] + 4, np.linalg.norm(root - m) * .8)
        n = len(nodes); nodes.append(m)
        edges += [(live[i][2], n, live[i][1]), (live[j][2], n, live[j][1])]
        new = (m, live[i][1] + live[j][1], n)
        live = [x for k, x in enumerate(live) if k not in (i, j)] + [new]
    n = len(nodes); nodes.append(root); edges.append((live[0][2], n, live[0][1])); nodes = np.array(nodes)
    lines_ = [np.linspace(nodes[a], nodes[b], 9) for a, b, _ in edges]
    lead = {i: a for i, a in enumerate(A)}
    core = np.concatenate([np.linspace(a.c - a.a * a.h, a.c + a.a * a.h, 6) for a in A]); cr = np.concatenate([np.full(6, a.r) for a in A])
    width = [min(2.8 + .36 * (w - 1) ** .5, 4.8) for _, _, w in edges]
    fixed = set(range(len(A))) | {len(nodes) - 1}
    for it in range(400):
        push = np.zeros_like(nodes); cnt = np.full(len(nodes), 1e-6)
        for (a, b, _), q, w in zip(edges, lines_, width):
            d = q[:, None] - core[None]; L = np.linalg.norm(d, axis=2); o = (cr + w + .2 - L).clip(0)
            f = (d / L[..., None] * o[..., None]).sum(1) * .3
            q[1:-1] += f[1:-1] + .22 * (q[:-2] + q[2:] - 2 * q[1:-1])
            push[a] += f[0] + .22 * (q[1] - q[0]); push[b] += f[-1] + .22 * (q[-2] - q[-1]); cnt[a] += 1; cnt[b] += 1
        for i in range(len(nodes)):
            if i not in fixed:
                nodes[i] += push[i] / cnt[i] * 1.2
        for (a, b, _), q in zip(edges, lines_):
            q[0], q[-1] = nodes[a], nodes[b]
    out = []
    for (a, b, w), q, r in zip(edges, lines_, width):
        if a in lead:                                                        # into the mouth, along the middle line
            A_ = lead[a]; q = np.concatenate([[A_.mouth + A_.a * (-8.5 if a < 3 else 2)], q])
        out.append((smooth(q, .5), r))
    return out


def ball(c, n, r, sides=6, flat=.8):
    """A low dome on a cut face, for a grain or a nucleus."""
    x = unit(np.cross(n, [0, 0, 1.])); y = np.cross(n, x); t = np.arange(sides) / sides * 2 * np.pi + r * 9
    way = np.cos(t)[:, None] * x + np.sin(t)[:, None] * y
    rows = [(1, -.15), (.80, .55)] if sides < 9 else [(1, -.1), (.90, .4), (.55, .82)]
    v = np.concatenate([c + way * r * a + n * r * flat * b for a, b in rows] + [[c + n * r * flat]])
    m = [unit(way * a + n * max(b, 0) * 1.1) for a, b in rows] + [n[None]]
    k = len(rows); i = np.arange(k * sides).reshape(k, sides); j = np.roll(i, -1, 1)
    f = np.concatenate([np.stack([i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel()], 1), np.stack([i[:-1].ravel(), j[1:].ravel(), i[1:].ravel()], 1), np.stack([i[-1], j[-1], np.full(sides, k * sides)], 1)])
    if (normals(v, f)[-1] @ n) < 0:
        f = f[:, ::-1]
    return v, np.concatenate(m), f


def opened(A):
    """An acinus cut lengthwise, with the start of its duct: pieces {part: (v, n, f)}, nuclei, grains."""
    lo = np.minimum(A.mouth - A.a * 15, A.c) - A.r - 6; hi = np.maximum(A.mouth - A.a * 15, A.c + A.a * A.h) + A.r + 4
    b = Box(lo, hi, .32); g = b.points()
    _, rad = A.core(g)
    _, e, share = A.cell(g.reshape(-1, 3)); e, share = e.reshape(rad.shape), share.reshape(rad.shape)
    groove = np.exp(-(e / .55) ** 1.5)
    along = (g - A.mouth) @ A.a
    off = np.linalg.norm(g - A.mouth - along[..., None] * A.a, axis=-1)
    body = rad - A.r + 1.5 * groove * ease(share, .5, 1) - .4
    tube = np.maximum(off - 2.9 - .25 * noise(g, 4, 81), np.maximum(along - 6.0, -along - 11))
    whole = soft(body, tube, .8) if False else least(body, tube, .8)
    hollow = np.maximum(off - (1.15 - .50 * ease(along, 2, 8)), along - (2 * (A.h + A.r) - .33 * A.r))      # hair-thin: a clean slit where it is cut
    plane = (g - A.c) @ FACE - 9 * ease(-along, 4.5, 9.5) + .42 * groove * ease(share, .14, .3) * (along > 0)
    solid = np.maximum(np.maximum(whole, plane), -hollow)
    v, f = nets(b, solid); f = triangles(v, f); v = even_out(f, v, 1)
    n = unit(b.slope(solid, v, .4))
    al = (v - A.mouth) @ A.a; of = np.linalg.norm(v - A.mouth - al[:, None] * A.a, axis=1)
    w = np.maximum(of - (3.0 - .9 * ease(al, 0, 5)), al - 5.2 - .8 * noise(v, 2.5, 82)); w = np.minimum(w, al)      # < 0: duct, and the first of its cells inside the acinus
    v, f, w, (n,) = carve(v, f, w, [n]); n = unit(n)
    duct = w[f].mean(1) < 0
    pieces = {}
    for k, some in (('intercalated-duct', duct), ('acinar-cells', ~duct)):
        h = f[some]; i, c = np.unique(np.sort(np.concatenate([h[:, [0, 1]], h[:, [1, 2]], h[:, [2, 0]]]), 1), axis=0, return_counts=True)
        lock = np.zeros(len(v), bool); lock[i[c == 1]] = True
        h, vv, nn = used(thin(v, n, h, .08, .28, lock, name='cells'), v, n)
        pieces[k] = vv, nn, h
    # what shows on the cut face
    x, y = A.a, np.cross(FACE, A.a)
    s = np.arange(-A.h - A.r, A.h + A.r, .25); t = np.arange(-A.r, A.r, .25)
    P = (A.c + s[:, None, None] * x + t[None, :, None] * y).reshape(-1, 3)
    i, e, sh = A.cell(P)
    al = (P - A.mouth) @ A.a; of = np.linalg.norm(P - A.mouth - al[:, None] * A.a, axis=1)
    free = (np.maximum(of - 3.1, al - 6) > 0) & (sh < 1)
    dots, grains = [], []
    for k in np.unique(i[free]):
        m = free & (i == k) & (sh > .6) & (sh < .84) & (e > .9)
        if m.sum() > 45:
            j = np.flatnonzero(m)[np.argmax(e[m] - 6 * np.abs(sh[m] - .73))]
            dots.append((P[j], rng.uniform(1.75, 2.05)))
    D = np.array([p for p, _ in dots])
    top = .66 + .12 * rand(i, 5.7)
    ok = np.flatnonzero(free & (of > 1.25 + 0 * of) & (sh < top) & (e > .45) & (al < 2 * (A.h + A.r)))
    ok = ok[np.argsort(sh[ok] + rng.uniform(0, .5, len(ok)))]
    put = np.zeros((0, 3)); rr = []
    for j in ok:
        r = rng.uniform(.40, .50)
        if len(put) and (np.linalg.norm(put - P[j], axis=1) < .84 * (np.array(rr) + r)).any() or (np.linalg.norm(D - P[j], axis=1) < 2.3).any():
            continue
        put = np.vstack([put, P[j]]); rr.append(r)
    grains = list(zip(put, rr))
    # flat nuclei in the wall of the duct
    for z_, sg in ((-3.4, 1), (-1.2, -1), (3.4, 1), (4.4, -1)):
        dots.append((A.mouth + A.a * z_ + y * sg * (1.95 if z_ < 0 else 1.45), -.68))
    return pieces, dots, grains


def closed(A, ico):
    u, f = ico
    p = A.shell(u); _, e, _ = A.cell(p); q, rad = A.core(p); w = (p - q) / rad[:, None]
    p = p + w * (.9 * (1 - np.exp(-(e.clip(0) / 1.5))) - .55 + .25 * noise(p, 3, 83))[:, None]
    n = normals(p, f)
    if ((n * w).sum(1).mean()) < 0:
        f, n = f[:, ::-1], -n
    f = thin(p, n, f, .25, .62, None, name='acinus'); f, p, n = used(f, p, n)
    return p, n, f


def islet():
    """Cells packed round winding capillaries in a ball with an uneven edge, its front cut off."""
    R = 75 * UM; at = -.16 * R                                                # the cut lies this far before the middle
    back = lambda p: (p @ FACE) + at                                          # > 0: in front of the cut
    x, y = np.array([1., 0, 0]), unit(np.cross(FACE, [1., 0, 0])); y = y if y[2] > 0 else -y
    P = lambda a, b, deep: x * a + y * b + FACE * (-at - deep)                # a place on or behind the cut
    r1, r2 = 5 * UM, 3 * UM
    ways = [([P(-64, 40, 8), P(-50, 34, 5), P(-38, 25, 2), P(-29, 20, .8)], [r1, r1, r1 * .92, r2 * 1.25]),
            ([P(-29, 20, .8), P(-20, 25, .8), P(-10, 18, .8), P(-4, 26, .8), P(8, 27, .8), P(13, 17, .8), P(24, 18, .8), P(33, 9, 2), P(41, 12, 4), P(50, 5, 7), P(62, 4, 9)], r2),
            ([P(-29, 20, .8), P(-31, 9, .8), P(-22, 2, .8), P(-26, -9, .8), P(-14, -14, .8), P(-10, -4, .8), P(1, -3, .8), P(4, -15, .8), P(15, -17, .8), P(17, -29, 1.5), P(27, -36, 5), P(32, -48, 8), P(37, -58, 9)], r2),
            ([P(13, 17, .8), P(18, 6, .8), P(12, -4, 1.5), P(22, -9, 3), P(31, -5, 9), P(36, -16, 16), P(28, -24, 20), P(17, -29, 14), P(17, -29, 1.5)], r2),
            ([P(-29, 20, .8), P(-26, 30, 9), P(-14, 38, 17), P(-2, 34, 26), P(8, 40, 33), P(18, 30, 38), P(30, 26, 32), P(38, 14, 22), P(41, 12, 4)], r2),
            ([P(-26, -9, .8), P(-35, -14, 9), P(-33, -27, 17), P(-21, -31, 25), P(-12, -39, 30), P(0, -34, 38), P(11, -36, 28), P(20, -40, 14), P(27, -36, 5)], r2),
            ([P(-2, 34, 26), P(-10, 22, 40), P(-22, 14, 47), P(-28, 0, 40), P(-20, -12, 48), P(-6, -14, 56), P(2, -24, 50), P(0, -34, 38)], r2)]
    tubes = []
    for q, r in ways:
        p = smooth(np.array(q), .6)
        tubes.append((p, np.interp(run(p) / run(p)[-1], np.linspace(0, 1, len(np.atleast_1d(r)) if np.ndim(r) else 2), r if np.ndim(r) else [r, r])))
    pts = np.concatenate([p for p, _ in tubes]); pr = np.concatenate([r for _, r in tubes]); T = cKDTree(pts)
    edge = lambda u: R * (.95 + .10 * noise(u * 2.2, 1, 84) + .03 * noise(u * 6, 1, 85))
    # seeds, evened out
    n = 176
    g = rng.uniform(-R, R, (60000, 3)); g = g[(np.linalg.norm(g, axis=1) < edge(unit(g)) - 1.0) & (back(g) < -.8)]
    d, i = T.query(g); g = g[d > pr[i] + .8]
    s = g[rng.choice(len(g), n, replace=False)]
    for it in range(14):
        near = cKDTree(s).query(g)[1]; c = np.stack([np.bincount(near, g[:, k], n) for k in range(3)], 1) / np.maximum(np.bincount(near, minlength=n), 1)[:, None]
        s = s + (.8 if it < 12 else .5) * (c - s)
        d, i = T.query(s); m = d < pr[i] + 4.0
        s[m] += unit(s[m] - pts[i[m]] + 1e-6) * (pr[i[m]] + 4.0 - d[m])[:, None]
        o = back(s) + 3.2; s[o > 0] -= FACE * o[o > 0, None]
    near = cKDTree(s).query(g)[1]
    wide = 2 * (len(g) / 60000 * (2 * R) ** 3 / n / (4 / 3 * np.pi)) ** (1 / 3)
    # kinds: alpha and delta keep to the vessels
    d, i = T.query(s); touch = d - pr[i]
    order = np.argsort(touch + rng.gumbel(size=n) * 2.6)
    kind = np.zeros(n, int); other = order[:round(.40 * n)]; kind[other] = 1; kind[rng.permutation(other)[:round(.10 * n)]] = 2
    u, f = icosphere(3)
    out, cell = [], []
    tree = cKDTree(s)
    for k in range(n):
        lim = [np.maximum(edge(u) * 0 + 1e3, 0)]
        dd, jj = tree.query(s[k], k=26)
        N, B = [], []
        for j, dist in zip(jj[1:], dd[1:]):
            N.append((s[j] - s[k]) / dist); B.append(dist / 2 - .16)
        c = np.array(T.query_ball_point(s[k], 26))
        if len(c):
            c = c[::2]; q = pts[c] - s[k]; L = np.linalg.norm(q, axis=1)
            N += list(q / L[:, None]); B += list(np.maximum(L - pr[c] - .25, 1.2))
        N.append(FACE); B.append(-back(s[k][None])[0])
        N, B = np.array(N), np.array(B)
        cos = u @ N.T
        t = np.where(cos > .02, B / np.maximum(cos, .02), 1e3)
        lo_, hi_ = np.zeros(len(u)), np.full(len(u), 60.)                     # to the uneven outside
        for _ in range(16):
            m = (lo_ + hi_) / 2; q = s[k] + u * m[:, None]; inn = np.linalg.norm(q, axis=1) < edge(unit(q)); lo_, hi_ = np.where(inn, m, lo_), np.where(inn, hi_, m)
        t = np.concatenate([t, np.minimum(lo_, 60)[:, None]], 1).clip(.5)
        r = (t ** -14.).sum(1) ** (-1 / 14.)
        v = s[k] + u * r[:, None]
        nn = normals(v, f); g_ = f
        if ((nn * u).sum(1).mean()) < 0:
            g_, nn = f[:, ::-1], -nn
        # does any of it show: at the outside, or at the cut
        shows = (np.linalg.norm(v, axis=1) > edge(unit(v)) - 2).any() or (back(v) > -.6).any()
        if not shows:
            continue
        g_ = thin(v, nn, g_, .18, .46, None, name='islet'); g_, v, nn = used(g_, v, nn)
        out.append((kind[k], v, nn, g_)); cell += [k] * len(g_)
    print(n, 'islet cells,', len(out), 'of them at the surface and drawn;', np.bincount(kind), 'width', round(wide / UM, 1), 'um; beta cells that touch another kind', round(100 * np.mean([(kind[tree.query(s[k], k=9)[1][1:]] != 0).any() for k in np.flatnonzero(kind == 0)])), '%')
    return out, np.array(cell), s, kind, tubes, (back, FACE)


CODE = [hexa('#63ad9c'), hexa('#e39a55'), hexa('#8b7fd0')]                    # beta, alpha, delta: a code


def main():
    S, D = [], []                                                             # painted: part, v, n, f, painter's key; plain: part, tissue, v, n, f
    A, root = cluster()
    ico = icosphere(4)
    for a in A[:3]:
        pieces, dots, grains = opened(a)
        for k, (v, n, f) in pieces.items():
            S.append((k, v, n, f, a.k))
        for p, r in dots:
            D.append(('acinar-cells' if r > 0 else 'intercalated-duct', 'nucleus', *ball(p - FACE * .05, FACE, abs(r), 18, .32)))
        for p, r in grains:
            D.append(('zymogen-granules', 'grain', *ball(p - FACE * .12, FACE, r, 8, .55)))
        print('cut open:', len(dots) - 4, 'nuclei', len(grains), 'grains')
    for a in A[3:]:
        S.append(('acini', *closed(a, ico), a.k))
    st = stalk(A, root)
    pts = np.concatenate([p for p, _ in st]); b = Box(pts.min(0) - 8, pts.max(0) + 8, .85); d = np.full(b.n, 9., np.float32); g = b.points()
    for p, r in st:
        d = least(d, tube_field(b, p, np.full(len(p), r), 8), .8)
    end, down = root, unit(st[-1][0][-1] - st[-1][0][-5]); R = st[-1][1]
    some = np.linalg.norm(g - end, axis=-1) < 14
    d = np.where(some, np.maximum(d, (g - end) @ down), d)
    q = g - end; al = q @ down; hole = np.maximum(np.linalg.norm(q - al[..., None] * down, axis=-1) - R * .55, -(al + 9))
    d = np.maximum(d, -hole)
    d = d - .35 * (np.clip(noise(g, 3.6, 86), 0, 2)) * (np.abs(d) < 3)
    v, f = nets(b, d); f = triangles(v, f); v = even_out(f, v, 2); n = unit(b.slope(d, v, .9))
    f = thin(v, n, f, .16, .42, None, name='stalk'); f, v, n = used(f, v, n)
    S.append(('intercalated-duct', v, n, f, 99))
    cells, cell, seeds_, kinds, tubes, (back, _) = islet()
    for (k, v, n, f) in cells:
        S.append((('beta-cells', 'alpha-cells', 'delta-cells')[k], v, n, f, 100))
    for i, (p, r) in enumerate(tubes):
        ends = i in (0, 1, 2)
        if i == 0:
            p, r = p[::-1], r[::-1]
        p2, r2 = steps(p, r, .5)
        v, n, f = sweep(p2, r2, 12)
        if ends:
            f = f[:-12]
            rim, hole = stub(p2, r2[-1], .22, 12, 1.6)
            D += [('islet-capillaries', 'capillary cut', rim[0], normals(*rim), rim[1]), ('islet-capillaries', 'capillary hollow', hole[0], normals(*hole), hole[1])]
        D.append(('islet-capillaries', 'capillary', v, n, f))
    heart, size = np.zeros((len(seeds_), 3)), np.zeros(len(seeds_))           # nucleus on each cut face: in its middle, if the face is wide enough
    at = 0
    for (_, v, n, f) in cells:
        k = cell[at]; at += len(f); m = (back(v[f].mean(1)) > -.55) & (n[f].mean(1) @ FACE > .9)
        if m.sum() > 2:
            c = v[f[m]].mean(1); w = np.linalg.norm(np.cross(v[f[m, 1]] - v[f[m, 0]], v[f[m, 2]] - v[f[m, 0]]), axis=1); heart[k] = (c * w[:, None]).sum(0) / w.sum()
            wide = (w.sum() / 2 / np.pi) ** .5
            size[k] = min(3.2 + .5 * rand(k, 9.1), .52 * wide) if wide > 3.6 else 0
    # one picture for all that is painted
    k = np.cumsum([0] + [len(s[1]) for s in S])
    V, N = np.concatenate([s[1] for s in S]), np.concatenate([s[2] for s in S]); F = np.concatenate([s[3] + j for s, j in zip(S, k)]); key = np.repeat([s[4] for s in S], [len(s[3]) for s in S]); which = np.repeat(np.arange(len(S)), [len(s[3]) for s in S])
    cellof = np.full(len(F), -1); cellof[key == 100] = cell
    duct = np.isin(which, [i for i, s in enumerate(S) if s[0] == 'intercalated-duct'])
    # each body has charts of its own: no two share one
    way = unit(N[F].mean(1) + 1e-9)
    F2 = F
    lab, ax = charts(V, F2, way, 24)
    uv, scale = lay(V, F, lab, ax, 1536, 2)
    V0 = V.copy()

    def color(p, t, bar):
        out = np.zeros((len(p), 3)); kk = key[t]
        for a in A:
            m = kk == a.k
            if not m.any():
                continue
            q = p[m]; i, e, sh = a.cell(q)
            flat = ((q - a.c) @ FACE > -.9) & (a.k < 3)
            outer, inner = hexa('#a873ad'), hexa('#e2a3ae')
            tone = (1 + .12 * (rand(i, 3.3 + a.k) - .5))[:, None]
            c = mix(hexa('#cf8fa6'), hexa('#bb7fae'), rand(i, 7.1 + a.k)[:, None] * .6) * tone * (1 + .07 * noise(q, 1.1, 87))[:, None]
            nuc = np.linalg.norm(q - a.seeds[i], axis=1)
            c = mix(c, hexa('#7d5594'), (.50 * ease(-nuc, -2.6, -1.3))[:, None])      # the nucleus shines through
            c = mix(c, hexa('#8d4a72'), (.65 * np.exp(-(e / .42) ** 2))[:, None])
            c2 = mix(inner, outer, ease(sh, .45, .82)[:, None]) * tone
            c2 = c2 * (1 + (.09 * noise(q, .55, 88) + .05 * np.sin(e * 9)) * (.4 + .6 * ease(sh, .5, .8)))[:, None]
            c2 = mix(c2, hexa('#7c3f6b'), (.8 * np.exp(-(e / .26) ** 2))[:, None])
            al = (q - a.mouth) @ a.a; of = np.linalg.norm(q - a.mouth - al[:, None] * a.a, axis=1)
            c2 = mix(c2, hexa('#6d3557'), (ease(.92 - of, 0, .14) * (al > 0) * (al < 2 * (a.h + a.r) - .3 * a.r))[:, None])      # the space in the middle
            du = duct[t[m]]
            cd = hexa('#e9d8b4') * (1 + .06 * noise(q, .9, 89))[:, None]
            out[m] = np.where(du[:, None], cd, np.where(flat[:, None], c2, c))
        m = kk == 99
        out[m] = hexa('#e6d3ad') * (1 + .06 * noise(p[m], 2.6, 90) + .04 * noise(p[m], 1., 91))[:, None]
        m = kk == 100
        if m.any():
            q, k_ = p[m], cellof[t[m]]; s = seeds_[k_]; c = np.array(CODE)[kinds[k_]] * (1 + .16 * (rand(k_, 3.7) - .5))[:, None]
            flat = back(q) > -.55
            c = c * (1 + .06 * noise(q, 1.6, 92))[:, None]
            speck = ease(noise(q, 1.0, 93), .15, .85)     # the grains of a hormone, far too small to draw one by one
            c = mix(c, c * .62, (speck * np.where(flat, .75, .28))[:, None])
            o = heart[k_]                                                        # the nucleus where the cell is cut through, and one that shines through where it is not
            dd = np.where(flat, np.linalg.norm((q - o) - ((q - o) @ FACE)[:, None] * FACE, axis=1), 9.)
            rn = size[k_]
            out_ = unit(s); far_ = np.linalg.norm((q - s) - ((q - s) * out_).sum(1)[:, None] * out_, axis=1)
            c = mix(c, c * .55 + hexa('#4b2f6b') * .25, (.75 * ease(-far_, -3.6, -2.2) * (~flat) * (back(q) < -3))[:, None])
            inside = ease(rn - dd, -.15, .15)
            nc = hexa('#4b2f6b') * (1 + .20 * noise(q, .9, 95) + .10 * noise(q, .5, 96))[:, None]
            c = mix(c, nc, inside[:, None])
            c = mix(c, hexa('#2f1c48'), (.6 * np.exp(-((dd - rn) / .22) ** 2) * (rn > 1))[:, None])
            out[m] = c
        return out
    full = picture(f'{TMP}/cells.png', V, F, uv, color, 1536)
    print(lab.max() + 1, 'charts,', round(scale, 2), 'dots for a mm,', round(100 * full), '% used')
    v2, f2, u2, n2 = split(V, F, uv, N)
    res = {}; parts = np.array([s[0] for s in S])
    for x in dict.fromkeys(parts):
        some = np.isin(which, np.flatnonzero(parts == x)); keep, h = np.unique(f2[some], return_inverse=True)
        key_ = f'{x}:cell skin'
        res[f'{key_}/v'], res[f'{key_}/n'], res[f'{key_}/u'], res[f'{key_}/f'] = v2[keep].astype(np.float32), n2[keep].astype(np.float32), (u2[keep] / 1536).astype(np.float32), h.reshape(-1, 3)
    G = {}
    for p, t, v, n, f in D:
        G.setdefault(f'{p}:{t}', []).append((v, n, f))
    for x, l in G.items():
        k = np.cumsum([0] + [len(q[0]) for q in l])
        res[f'{x}/v'], res[f'{x}/n'], res[f'{x}/f'] = np.concatenate([q[0] for q in l]).astype(np.float32), np.concatenate([q[1] for q in l]).astype(np.float32), np.concatenate([q[2] + j for q, j in zip(l, k)])
    for x in res:
        if x.endswith('/f'):
            print(f'{x[:-2]:40}{len(res[x]):7}')
    np.savez(f'{TMP}/cells.npz', **res)


if __name__ == '__main__':
    main()
