"""Turns a tree of round, tapering vessels into one closed skin whose branches leave their parent in a flowing fork (all in mm).

The shape is the zero surface of a function: the distance to every vessel's centre line less its half-width, joined by a smooth minimum where a branch leaves
its parent. The mesh is made of rings round each centre line; at a fork a window of the parent's rings is opened and tied to the first ring of the branch
(as many corners on both), then every corner near the fork is evened out and laid on that surface."""
import numpy as np
from scipy.spatial import cKDTree

TIP = (.5, .8, .94)                                                    # places of the rings along a tapering end
FULL = lambda n: (2 * np.pi / n / np.sin(2 * np.pi / n)) ** .5      # corners this much outside the circle give an n-sided ring the area of the round one
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
arc = lambda p: np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


class Tube:
    """One vessel. p: close points of its centre line, r: its half-width at each; sides: [(from this length on, number of sides)];
    parts: [(from this length on, id of the part)]; parent: the tube it leaves (its first point lies on that one's centre line), k: reach of the blend at that fork;
    guests: for a tube that joins a vessel of the source, functions that give, for points, how far they are above the height at which the skin is to run over that vessel's wall, the direction
    away from the wall, the reach of the blend with it and the distance to the wall itself."""
    def __init__(s, name, p, r, sides, parts, parent=None, k=None, start=None, tip=1.2, guests=()):
        s.name, s.p, s.r, s.sides, s.parts, s.parent, s.start, s.tip, s.guests, s.kids, s.stop, s.dense = name, np.asarray(p, float), np.asarray(r, float), sides, parts, parent, start, tip, guests, [], None, 1.
        s.s = arc(s.p); s.L = s.s[-1]; t = np.gradient(s.p, axis=0); s.t = unit(t); s.k = k
        full = np.array([FULL(s.n_at(x)) for x in s.s]); w = np.ones(9) / 9; full = np.convolve(np.pad(full, 4, mode='edge'), w, 'valid'); s.R = s.r * full
        N = np.zeros_like(s.p); x = np.eye(3)[np.abs(s.t[0]).argmin()]; N[0] = unit(x - x @ s.t[0] * s.t[0])      # a frame carried along without twist
        for i in range(1, len(N)): N[i] = unit(N[i - 1] - N[i - 1] @ s.t[i] * s.t[i])
        s.N, s.B, s.tree = N, np.cross(s.t, N), cKDTree(s.p)
        if parent is not None: parent.kids.append(s)

    def close(s):
        """a free end grows slender over its last few millimeters"""
        s.taper = min(4.5, .3 * s.L); u = np.clip((s.s - s.L + s.taper) / s.taper, 0, 1); s.R = s.R * np.maximum(1 - u ** 2.2, 0) ** .6

    def n_at(s, x): return [n for a, n in s.sides if a <= x + 1e-9][-1]
    def part_at(s, x): return [n for a, n in s.parts if a <= x + 1e-9][-1]
    def at(s, x, y): return np.stack([np.interp(x, s.s, y[:, k]) for k in range(y.shape[1])], -1) if y.ndim > 1 else np.interp(x, s.s, y)

    def dist(s, q):
        """distance of points to the wall (inside negative), direction away from the centre line, place along it"""
        i = s.tree.query(q)[1]; best = np.full(len(q), 1e9); X = np.zeros_like(q); S = np.zeros(len(q)); m = len(s.p) - 1
        for j in (i - 1, i):
            j = np.clip(j, 0, m - 1); a, d = s.p[j], s.p[j + 1] - s.p[j]; t = np.clip(((q - a) * d).sum(1) / (d * d).sum(1), 0, 1); x = a + d * t[:, None]; e = np.linalg.norm(q - x, axis=1); b = e < best; best[b], X[b], S[b] = e[b], x[b], (s.s[j] + (s.s[j + 1] - s.s[j]) * t)[b]
        return best - np.interp(S, s.s, s.R), unit(q - X), S


def smooth(a, ga, b, gb, k):
    """smooth minimum of two distances and its gradient"""
    h = np.maximum(0, 1 - np.abs(a - b) / k); w = np.where(a < b, 1 - h / 2, h / 2)[:, None]; return np.minimum(a, b) - h * h * k / 4, ga * w + gb * (1 - w)


def family(t):
    """the tubes that shape the wall round a tube: its parent and grandparent, their branches, and its own"""
    up = [t]
    while up[-1].parent is not None and len(up) < 3: up.append(up[-1].parent)
    out = []
    def walk(x, depth):
        out.append(x)
        for c in x.kids:
            if depth > 0 or c in up: walk(c, depth - 1 if c not in up else 1)
    walk(up[-1], 1); return out


def surface(owner, q):
    """the function whose zero is the skin, for points near the tube `owner`"""
    fam = family(owner); d = {}
    for t in fam:
        lo, hi = t.p.min(0) - t.R.max() - 6, t.p.max(0) + t.R.max() + 6; m = ((q > lo) & (q < hi)).all(1); a, g = np.full(len(q), 99.), np.zeros_like(q)
        if m.any(): a[m], g[m], _ = t.dist(q[m])
        d[t] = a, g
    F, G = d[fam[0]]
    for t in fam[1:]: F, G = smooth(F, G, *d[t], t.k)
    for t in fam:
        for wall in t.guests: F, G = smooth(F, G, *wall(q)[:3])
    return F, G


def lay(owner, q, turns=6):
    for _ in range(turns):
        F, G = surface(owner, q); q = q - G * (np.clip(F, -1.5, 1.5) / np.maximum((G * G).sum(1), .25))[:, None]
    return q


class Skin:
    """The growing mesh: corners, the tube each belongs to, four- and three-sided faces with their part."""
    def __init__(s): s.v, s.own, s.free, s.f, s.lab = [], [], [], [], []
    def corners(s, q, tube, free=False): i = len(s.v); s.v += list(q); s.own += [tube] * len(q); s.free += [free] * len(q); return np.arange(i, i + len(q))
    def face(s, part, *c): s.f.append(c); s.lab.append(part)

    def band(s, a, b, part, skip=()):
        """faces between two rings a, b (b further on; both run the same way round); rings of unequal number are zipped"""
        n, m = len(a), len(b)
        if n == m:
            for j in range(n):
                if j not in skip: s.face(part, a[j], a[(j + 1) % n], b[(j + 1) % n], b[j])
            return
        V = np.array(s.v); i = j = 0; o = int(np.linalg.norm(V[b] - V[a[0]], axis=1).argmin()); b = np.roll(b, -o)
        while i < n or j < m:
            da = np.linalg.norm(V[a[(i + 1) % n]] - V[b[j % m]]) if i < n else 1e9; db = np.linalg.norm(V[a[i % n]] - V[b[(j + 1) % m]]) if j < m else 1e9
            if (da <= db and i * m <= (j + 1) * n) or j >= m: s.face(part, a[i % n], a[(i + 1) % n], b[j % m]); i += 1
            else: s.face(part, a[i % n], b[(j + 1) % m], b[j % m]); j += 1

    def cap(s, ring, tip, tube, part, out=True):
        c = s.corners([tip], tube)[0]; n = len(ring)
        for j in range(n): s.face(part, *((ring[j], ring[(j + 1) % n], c) if out else (ring[(j + 1) % n], ring[j], c)))


def windows(t, lo=-1e9):
    """for every branch of a tube: where its window lies along it (from lo on), how many columns and rows, and which way it points"""
    out = []
    for c in t.kids:
        d, _, S = t.dist(c.p); x = int(np.nonzero(d > -.15 * c.R)[0][0]); X = c.p[x]; u = float(S[x]); rc = c.R[x]; T = t.at(u, t.t); e = X - t.at(u, t.p); e = unit(e - e @ T * T); cosa = abs(unit(c.t[x]) @ T); sina = max((1 - cosa ** 2) ** .5, .55)
        n, nc = t.n_at(u), c.n_at(0); R = t.at(u, t.R); half = np.arcsin(min(.95, 1.08 * rc / R)); a = int(np.clip(round(2 * half / (2 * np.pi / n)), 1, nc // 2 - (2 if nc > 6 else 1))); b = nc // 2 - a
        out.append(dict(kid=c, u=u + .25 * rc * np.sign(unit(c.t[x]) @ T) * cosa, half=1.05 * rc / sina, a=a, b=b, e=e, X=X, rc=rc))
    out.sort(key=lambda w: w['u']); gap = lambda w: .5 * w['rc'] + .3
    for p, q in list(zip(out, out[1:])):    # two branches that leave opposite walls at one level share their rows
        if p in out and q['u'] - p['u'] < p['half'] + q['half'] + .5 and p['e'] @ q['e'] < -.2:
            out.remove(q); p['twin'] = q; b = min(p['b'], q['b']); u, half = (p['u'] + q['u']) / 2, max(p['half'], q['half'])
            for w in (p, q): w.update(u=u, half=half, a=w['a'] + w['b'] - b, b=b)
    for w in out: w['was'] = w['u']
    for _ in range(60):
        if out: out[0]['u'] = max(out[0]['u'], lo + .5 + out[0]['half'])
        for p, q in zip(out, out[1:]):      # two windows must not share a stretch
            o = p['u'] + p['half'] + gap(p) + gap(q) - q['u'] + q['half']
            if o > 0: p['u'] -= o / 2; q['u'] += o / 2
    for w in out:
        if abs(w['u'] - w['was']) > 2.6: raise ValueError(f"{w['kid'].name} leaves {t.name} too close to the fork before it ({w['was']:.1f}, moved to {w['u']:.1f})")
        if 'twin' in w: w['twin'].update(u=w['u'], second=True)
    return [x for w in out for x in ([w, w['twin']] if 'twin' in w else [w])]


def stations(t, W, s0, s1, bend, long):
    """places of the rings between s0 and s1: the rows of every window, the cuts between parts, and between them as many as the bends ask for"""
    fix = [s0, s1]; rows = []
    for w in W:
        r = np.linspace(w['u'] - w['half'], w['u'] + w['half'], w['b'] + 1); h = r[1] - r[0]; w['rows'] = r; rows.append((r[0], r[-1])); fix += list(r); e = min(1.3 * h, .5 * w['rc'] + .5)
        fix += [x for x in (r[0] - e, r[-1] + e) if s0 + .6 * e < x < s1 - .6 * e]
    free = lambda x: s0 < x < s1 and not any(a - .4 < x < b + .4 for a, b in rows)
    fix += [a for a, _ in t.parts + t.sides if free(a)]; fix = sorted(set(np.round(fix, 6))); keep = [fix[0]]; hard = {round(float(x), 6) for w in W for x in w['rows']} | {round(s0, 6), round(s1, 6)} | {round(a, 6) for a, _ in t.parts + t.sides}
    for x in fix[1:]:
        if x - keep[-1] < .45 * t.at(x, t.R) ** .5 and not (x in hard and keep[-1] in hard):
            if x in hard: keep[-1] = x
            continue
        keep.append(x)
    turn = np.r_[0, np.degrees(np.arccos(np.clip((t.t[1:] * t.t[:-1]).sum(1), -1, 1)))]; turn = np.convolve(np.pad(turn, 4, mode='edge'), np.ones(9) / 9, 'valid') / np.maximum(np.gradient(t.s), 1e-6)
    grow = np.abs(np.gradient(t.R, t.s)); need = np.maximum(np.maximum(turn / bend, 1 / (long * np.maximum(t.R, .55) ** .5)), 0) + .25 * grow / np.maximum(t.R, .4); need = need * t.dense; cum = np.r_[0, np.cumsum((need[1:] + need[:-1]) / 2 * np.diff(t.s))]; out = [keep[0]]
    for a, b in zip(keep[:-1], keep[1:]):
        inrow = any(x - 1e-6 <= a and b <= y + 1e-6 for x, y in rows); ca, cb = np.interp([a, b], t.s, cum); m = 1 if inrow else max(1, int(np.ceil(cb - ca - .25))); out += list(np.interp(np.linspace(ca, cb, m + 1)[1:], cum, t.s)) if m > 1 else [b]
    return np.array(out)


def build(root, bend=11., long=4.2, relax=45):
    """the whole tree below a tube: corners, triangles, part of every triangle. root.start: rings that come before its own (a collar on a vessel of the source), or None"""
    K = Skin(); patches = []; todo = [root]
    while todo:
        t = todo.pop(); todo += t.kids
        if not t.stop: t.close()
    def grow(t, first=None, s0=None, frame=0.):
        """rings of a tube from s0 on; first: the ring it starts with (already there)"""
        if t.parent and t.parts[0][1] != t.parent.part_at(t.dist0): t.parts = [(0., t.parent.part_at(t.dist0)), (s0 + max(1., .8 * t.at(s0, t.R)), t.parts[0][1])] + t.parts[1:]      # the fork is the parent's, the branch's own part begins at a clean ring
        for w in windows(t, s0):                                                    # the number of sides may not change beside a branch
            lo, hi = w['u'] - w['half'] - w['rc'] - 1, w['u'] + w['half'] + w['rc'] + 1; t.sides = [(hi if i and lo < x < hi else x, n) for i, (x, n) in enumerate(t.sides)]
        W = windows(t, s0); end = t.stop[0] if t.stop else t.L - t.taper
        S = stations(t, W, s0, end, bend, long); twist = [(S[0], frame)] ; d0 = None
        for w in W:                                                                 # turn the rings gently so that a row of sides faces each branch
            n = t.n_at(w['u']); d = 2 * np.pi / n; th = np.arctan2(w['e'] @ t.at(w['u'], t.B), w['e'] @ t.at(w['u'], t.N)); last = twist[-1][1]; x = th - w['a'] / 2 * d; j = np.round((x - last) / d); w['j'] = int(j) % n
            if 'second' in w: continue
            ph = x - j * d; twist += [(w['rows'][0], ph), (w['rows'][-1], ph)]
        twist = np.array(twist); rings = []
        for i, x in enumerate(S):
            if i == 0 and first is not None: rings.append(first); continue
            n = t.n_at(x); ph = np.interp(x, twist[:, 0], twist[:, 1]) + np.arange(n) * 2 * np.pi / n; c, N, B = t.at(x, t.p), t.at(x, t.N), t.at(x, t.B); T = unit(t.at(x, t.t)); N = unit(N - N @ T * T); B = np.cross(T, N)
            rings.append(K.corners(c + t.at(x, t.R) * (np.cos(ph)[:, None] * N + np.sin(ph)[:, None] * B), t))
        holes = {}
        for w in W:
            i0 = int(np.abs(S - w['rows'][0]).argmin()); w['i'] = i0
            for i in range(i0, i0 + w['b']): cols = {(w['j'] + j) % len(rings[i]) for j in range(w['a'])}; assert not cols & holes.get(i, set()), f"{w['kid'].name}: two branches in one place"; holes.setdefault(i, set()).update(cols)
        for i in range(len(S) - 1): K.band(rings[i], rings[i + 1], t.part_at((S[i] + S[i + 1]) / 2), holes.get(i, ()))
        if t.stop: t.stop[1](K, rings[-1], twist[-1][1])
        else:                                                                       # a slender end: the width goes down along a curve and the last rings close to a point
            q = np.array(K.v)[rings[-1]] - t.at(end, t.p); T0 = unit(t.at(end, t.t)); prev = rings[-1]
            for u in TIP: x = end + u * t.taper; T = unit(t.at(x, t.t)); c, k = np.cross(T0, T), 1 / (1 + T0 @ T); m = K.corners(t.at(x, t.p) + (q + np.cross(c, q) + np.cross(c, np.cross(c, q)) * k) * t.at(x, t.R) / t.at(end, t.R), t); K.band(prev, m, t.part_at(t.L)); prev = m
            K.cap(prev, t.p[-1], t, t.part_at(t.L))
        for w in W:
            i, j, a, b, n = w['i'], w['j'], w['a'], w['b'], len(rings[w['i']]); g = lambda y, x: rings[i + y][(j + x) % n]
            rim = [g(0, x) for x in range(a)] + [g(y, a) for y in range(b)] + [g(b, x) for x in range(a, 0, -1)] + [g(y, 0) for y in range(b, 0, -1)]
            c = w['kid']; c.dist0 = w['u']; m = len(rim); V = np.array(K.v); s1 = first_ring(t, c); C, T = c.at(s1, c.p), unit(c.at(s1, c.t)); q = V[rim] - C; q = q - (q @ T)[:, None] * T; N = unit(c.at(s1, c.N)); N = unit(N - N @ T * T); B = np.cross(T, N)
            way = np.arctan2(q @ B, q @ N); ph0 = np.angle(np.exp(1j * (way - np.arange(m) * 2 * np.pi / m)).mean())       # the rim runs the same way round as the ring
            ph = ph0 + np.arange(m) * 2 * np.pi / m; ring = K.corners(C + c.at(s1, c.R) * (np.cos(ph)[:, None] * N + np.sin(ph)[:, None] * B), c, True); part = t.part_at(w['u']); steps = 1 + (w['rc'] > 1.25) + 2 * (w['rc'] > 4); prev = rim
            for x in range(1, steps): mid = K.corners(V[rim] * (1 - x / steps) + np.array(K.v)[ring] * x / steps, t, True); K.band(prev, mid, part); prev = mid
            K.band(prev, ring, part); patches.append((t, c, w, s1)); grow(c, ring, s1, ph0)
    if root.start: first, s0, frame = root.start(K); grow(root, first, s0, frame)
    else:
        n = root.n_at(0); s0 = root.tip * root.r[0]; ph = np.arange(n) * 2 * np.pi / n; c = root.at(s0, root.p); T, N = unit(root.at(s0, root.t)), root.at(s0, root.N); N = unit(N - N @ T * T); B = np.cross(T, N); ring = lambda f, y: c - T * y + f * root.at(s0, root.R) * (np.cos(ph)[:, None] * N + np.sin(ph)[:, None] * B)
        a, b = K.corners(ring(1, 0), root), K.corners(ring(.66, .62 * s0), root); K.band(b, a, root.part_at(0)); K.cap(b, root.p[0], root, root.part_at(0), out=False); grow(root, a, s0, 0.)
    v = np.array(K.v); own = K.own; free = np.array(K.free)
    for t, c, w, s1 in patches: free |= np.linalg.norm(v - w['X'], axis=1) < w['half'] + .9 * w['rc'] + .7 * c.k
    kinds = sorted(set(own) - {None}, key=id); idx = {t: np.array([i for i, o in enumerate(own) if o is t]) for t in kinds}
    e = np.array([(f[i], f[(i + 1) % len(f)]) for f in K.f for i in range(len(f))]); deg = np.bincount(e[:, 0], minlength=len(v)); ends = {i for i in range(len(v)) if deg[i] > 6}; free[list(ends)] = False
    F = np.nonzero(free)[0]
    for turn in range(relax):
        m = np.zeros_like(v); np.add.at(m, e[:, 0], v[e[:, 1]]); np.add.at(m, e[:, 1], v[e[:, 0]]); m /= np.maximum(2 * deg, 1)[:, None]; step = np.zeros_like(v); step[F] = .5 * (m - v)[F]
        for t in kinds:
            i = idx[t][free[idx[t]]]
            if len(i): _, G = surface(t, v[i]); G = unit(G); d = step[i]; v[i] = lay(t, v[i] + d - (d * G).sum(1)[:, None] * G, 2)
    for t in kinds:                                                                 # every other corner near a fork lies on the blended wall as well
        i = idx[t][~np.isin(idx[t], list(ends))]; F0, _ = surface(t, v[i]); i = i[np.abs(F0) < (1.6 if t.guests else .8)]; v[i] = lay(t, v[i], 6)
    tri, lab, of = [], [], {}
    for f, l in zip(K.f, K.lab):
        for x in zip(f, f[1:] + f[:1]): of.setdefault(frozenset(x), set()).add(l)
    for f, l in zip(K.f, K.lab):                                                    # a face of four corners is cut the shorter way; beside a border between two parts from every second corner of the ring, on both sides alike: each part is shaded by itself, and cuts that all run one way would turn its shading there
        if len(f) == 4:
            a, b, c, d = f; way = np.linalg.norm(v[a] - v[c]) <= np.linalg.norm(v[b] - v[d])
            for i, x in enumerate(zip(f, f[1:] + f[:1])):
                if len(of[frozenset(x)]) > 1: way = (i + x[0]) % 2 == 0
            f = [(a, b, c), (a, c, d)] if way else [(a, b, d), (b, c, d)]
        else: f = [f]
        tri += f; lab += [l] * len(f)
    tri = np.array(tri); b = np.array([(i, j, 8 - i - j) for i in range(9) for j in range(9 - i)]) / 8
    for t in kinds:                                                                 # and a wall that the skin covers must not come out through the middle of a face: the corners there are raised by what is missing
        f = tri[np.isin(tri, idx[t]).any(1)]; share = b[None] * np.isin(f, idx[t])[:, None]      # face, point of the face, corner: how far the point follows that corner
        for wall in t.guests * 8:
            low = np.where(share.sum(2) > .7, .04 - wall(np.einsum('kj,fjx->fkx', b, v[f]).reshape(-1, 3))[3].reshape(len(f), -1), 0); j = low.argmax(1); k = np.arange(len(f)); x = share[k, j]; up = np.zeros(len(v))
            np.maximum.at(up, f, x * (low[k, j].clip(0) / np.maximum((x * x).sum(1), .1))[:, None]); i = np.nonzero(up)[0]; v[i] += up[i, None] * wall(v[i])[1]
    return v, tri, np.array(lab), own


def collar(t, F, k, dip=.2, deep=1.3):
    """the start of a tube that rises out of a wall with which it does not share its skin: a vessel of the source, or one of these whose branch belongs to another part (F: distance to that wall and the direction
    away from it). It stands in the wall like a post, closed by itself, with a short flare: the blend, of the reach k, of the tube with the wall lowered by dip * k. So it meets the wall at some 40 degrees and not flat,
    and goes on under it, first outward, then `deep` mm straight down to a hidden cap: when the page thins both, each by itself, the line where they cross stays a clean ring and no gap opens.
    Every corner stays on its own line along the tube, at one angle round it, so that the flare is as even where the tube leans over the wall as on its other side; there, in the crotch, it is narrower, as in life"""
    def start(K):
        n = t.n_at(0); th = np.arange(2 * n) * np.pi / n; x = int(np.nonzero(F(t.p)[0] > 0)[0][0]); g = F(t.p[x:x + 1])[1][0]
        ray = lambda s, j: unit(np.cos(th[j])[:, None] * t.at(s, t.N) + np.sin(th[j])[:, None] * t.at(s, t.B)); at = lambda s, off, j=slice(None): t.at(s, t.p) + (t.at(s, t.R) + off)[:, None] * ray(s, j)
        k_ = k * np.clip(1 + .9 * np.minimum(ray(np.full(2 * n, t.s[x]), slice(None)) @ g, 0), .35, 1); sink = dip * k_; flare = lambda y: y + k_ * (1 - 2 * (y / k_) ** .5)      # how far that blend stands off the tube, y above the lowered wall
        free = next(t.s[i] for i in range(x, len(t.p)) if (F(at(np.full(2 * n, t.s[i]), 0 * th))[0] > .55 * k_).all()); S = np.arange(0, free + 5, .05)
        def through(off, y):                                                        # where the lines `off` beside the tube, followed from outside, come down to the height y over the wall
            a = F(at(np.repeat(S, 2 * n), np.tile(off, len(S)), np.tile(np.arange(2 * n), len(S))))[0].reshape(-1, 2 * n) - y; i = len(S) - 2 - (a < 0)[::-1][1:].argmax(0); j = np.arange(2 * n); return S[i] + .05 * (-a[i, j] / np.maximum(a[i + 1, j] - a[i, j], 1e-6)).clip(0, 1)
        low, out = through(flare(sink), 0 * th), flare(.4 * sink); under = through(out, -.6 * sink); top = max(free, low.max() + .3 * k_.min() + .1); mid = []
        for m, j in ((.28, np.arange(2 * n)), (.62, np.arange(0, 2 * n, 2))):
            z = low[j] + m * (top - low[j]); o = np.linspace(0, 1, 60)[:, None] * out[j]; q = at(np.tile(z, 60), o.ravel(), np.tile(j, 60)); f = smooth(F(q)[0] + np.tile(sink[j], 60), 0 * q, o.ravel(), 0 * q, np.tile(k_[j], 60))[0].reshape(60, -1)
            i = np.where((f >= -1e-6).any(0), (f >= -1e-6).argmax(0), 59); mid.append(at(z, o[i, np.arange(len(j))], j))
        skirt = at(under, out); a, ga = F(skirt); foot = skirt - ga * (a + deep)[:, None]
        U, S1, Q, A, B = (K.corners(y, None) for y in (foot[::2], skirt, at(low, flare(sink)), *mid)); first = K.corners(at(np.full(n, top), np.zeros(n), np.arange(0, 2 * n, 2)), t); part = t.part_at(0); K.cap(U, foot.mean(0) - g * .3, None, part, out=False)
        for a, b in ((U, S1), (S1, Q), (Q, A), (A, B), (B, first)): K.band(a, b, part)
        return first, float(top), 0.
    return start


def lip(t, F, s, end=False, m=24, over=.8, up=2.2, sunk=.3):
    """where a tube goes on from the end of a vessel of the source, or (end) goes over into one; F as above, s the place of its first or last whole ring. The skin
    passes through that wall between two rings of m corners that follow it closely, one (`over` mm beyond the whole ring) just outside it and one (`up` mm beyond) `sunk` under it; from there it goes
    straight down and is closed by a hidden cap. (The steeper the skin dips under that wall, and the sooner the wall below draws in under the skin (HIDE in mends.py), the more level the line where the two
    cross stays once the page has thinned both: where they run side by side it grows teeth.)"""
    way = 1 if end else -1
    def ring(x, n, f, frame, deep=None):
        ph = frame + np.arange(n) * 2 * np.pi / n; T, N = unit(t.at(x, t.t)), t.at(x, t.N); N = unit(N - N @ T * T); d = np.cos(ph)[:, None] * N + np.sin(ph)[:, None] * np.cross(T, N); q = t.at(x, t.p) + f * t.at(x, t.R) * d
        for _ in range(0 if deep is None else 12): a, g = F(q); q = q - d * ((a + deep) / np.maximum((g * d).sum(1), .5))[:, None]      # along its own ray, so that the corners stay evenly spaced
        return q
    def rim(K, frame, part):
        I, S, Q, E = (K.corners(y, None) for y in (ring(s + way * (up + 1.5), m // 2, .5, frame), ring(s + way * (up + .6), m, 1, frame, 1.3), ring(s + way * up, m, 1, frame, sunk), ring(s + way * over, m, 1, frame, -.09))); K.cap(I, t.at(s + way * (up + 1.5), t.p), None, part, out=end)
        for a, b in ((I, S), (S, Q), (Q, E)): K.band(*((b, a) if end else (a, b)), part)
        return E
    def start(K):
        n, w = t.n_at(s), windows(t, s)[0]; d = 2 * np.pi / n; x = np.arctan2(w['e'] @ t.at(w['u'], t.B), w['e'] @ t.at(w['u'], t.N)) - w['a'] / 2 * d; frame = x - np.round(x / d) * d      # turned as the first fork wants it
        Q = rim(K, frame, t.part_at(0)); first = K.corners(ring(s, n, 1, frame), t); K.band(Q, first, t.part_at(0)); return first, s, frame
    def stop(K, last, frame): K.band(last, rim(K, frame, t.part_at(t.L)), t.part_at(t.L))
    return (s, stop) if end else start


def first_ring(t, c):
    """where a branch has come clear of its parent, so that its first whole ring can stand there"""
    d, _, _ = t.dist(c.p); x = int(np.nonzero(d > 0)[0][0]); ph = np.arange(8) * np.pi / 4
    for i in range(x, len(c.p)):
        q = c.p[i] + c.R[i] * (np.cos(ph)[:, None] * c.N[i] + np.sin(ph)[:, None] * c.B[i])
        if t.dist(q)[0].min() > .3 * c.R[i] + .12: return float(c.s[i])
    raise ValueError(f'{c.name} never leaves {t.name}')


def split(v, f, lab):
    """one closed mesh per part. Where two parts meet, both have the same ring of corners and are closed there by the same flat lid. (The page thins every part by itself; a square edge holds
    the ring in its place then, while a hidden sleeve that goes on into the neighbour comes out through its wall. It also works out the shading part by part: a ring in the lid close to its rim
    leaves the lid only slivers there, cut like the wall beside them (build), too small to tilt the shading of the wall; at half this distance the thinning draws it into the wall.)"""
    out = {}
    for part in dict.fromkeys(lab):
        g = f[lab == part]; e = np.vstack([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]); have = {(int(a), int(b)) for a, b in e}; nxt = {b: a for a, b in have if (b, a) not in have}      # the border, run through so that new faces fit
        V, G = [v], [g]; n = len(v)
        while nxt:
            loop = [next(iter(nxt))]
            while nxt[loop[-1]] != loop[0]: loop.append(nxt[loop[-1]])
            for a in loop: del nxt[a]
            A = np.array(loop); m = len(A); c = v[A].mean(0); r = np.linalg.norm(v[A] - c, axis=1).mean(); j = np.arange(m); j1 = (j + 1) % m
            V += [c + (v[A] - c) * (.988 - .06 / r), c[None]]; B = n + j; w = A % 2; G += [np.stack([A[j], A[j1], B[(j + 1 - w) % m]], 1), np.stack([A[(j + w) % m], B[j1], B[j]], 1), np.stack([B[j], B[j1], np.full(m, n + m)], 1)]; n += m + 1
        W, H = np.vstack(V), np.vstack(G); use, inv = np.unique(H, return_inverse=True); out[part] = W[use], inv.reshape(-1, 3)
    return out
