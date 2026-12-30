"""From centre lines and half-widths to clean closed meshes (millimetres).

A vessel is a line with a half-width. Vessels of one part that spring from each other become one closed skin: the branch grows out of a hole in the grid of its parent, and the points round
the fork are laid on a surface that flows from one into the other. Where a vessel of one part springs from a vessel of another part they are made as one skin too, and only then cut apart along the
first full ring of the branch, so that the parent keeps a short stump: both pieces share the points of that ring and its shading, and each is closed by a flat lid that the other hides. Lids have points and shading of their own, so that a part shown alone ends in a clean face.
A vessel that springs from a shape of the source flares out on to it, takes over its shading there and closes just beneath its surface."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from geom import _closest, arc, pseudo_normals, tangent

unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
fade = lambda u: np.where(u <= 1, 1., np.where(u >= 1.8, 0., .5 + .5 * np.cos(np.pi * np.clip((u - 1) / .8, 0, 1))))      # 1 inside, 0 outside


class Vessel:
    """p: centre line, r: half-width (number or one per point). start / end: 'cap' (flat, hidden in a neighbour), 'tip' (rounded), for the end ('face', direction) (flat, square to it, where it meets its mirror image), ('hole', vessel it springs from or opens into), ('sunk', key of a source shape), or for the start ('butt', the vessel it continues).
    tri: 0 round, .125 three-sided with rounded corners, one of which points along `up` (one direction per point, or one for all). flat: (how many times as wide as thick, one number per point; the direction in which it is thin), the area stays.
    k: how wide it flares at its root, turn: how much it may bend between two rings, fine: greatest distance between rings within 8 mm of its forks and of its root, or (distance, place along it): within 8 mm of that place."""
    def __init__(s, name, part, p, r, sides=8, start='cap', end='tip', tri=0., up=None, flat=None, k=1.6, turn=.2, dense=.4, fine=None):
        p = np.asarray(p, float); keep = np.r_[True, np.diff(arc(p)) > 1e-3]; r, tri, up, wide, thin = (y if y is None or np.ndim(y) == 0 or len(np.atleast_1d(y)) != len(p) else np.asarray(y)[keep] for y in (r, tri, up, *(flat or (None, None)))); p = p[keep]; a = arc(p); n = max(6, int(np.ceil(a[-1] / dense))); u = np.linspace(0, a[-1], n + 1); I = lambda y: np.interp(u, a, np.broadcast_to(np.asarray(y, float), (len(p),)))
        s.name, s.part, s.sides, s.start, s.end, s.k, s.turn, s.fine = name, part, sides, start, end, k, turn, fine; s.next = []; s.p = CubicSpline(a, p)(u) if len(p) > 3 else np.stack([I(p[:, j]) for j in range(3)], 1); s.r = I(r); s.s = u = arc(s.p); s.t = tangent(s.p); s.t[-1] = end[1] if end[0] == 'face' else s.t[-1]; s.L = u[-1]; s.tri = I(tri) if np.any(tri) else None; s.kids = []; s.tree = cKDTree(s.p)
        if up is not None: w = np.broadcast_to(np.asarray(up, float), (len(p), 3)); w = np.stack([I(w[:, j]) for j in range(3)], 1); s.N = unit(w - (w * s.t).sum(1, keepdims=True) * s.t)
        else:
            s.N = np.zeros_like(s.p); x = np.eye(3)[np.abs(s.t[0]).argmin()] if not (isinstance(start, tuple) and start[0] == 'butt') else start[1].N[-1]; s.N[0] = unit(x - (x @ s.t[0]) * s.t[0])
            for i in range(1, len(s.p)): x = s.N[i - 1]; s.N[i] = unit(x - (x @ s.t[i]) * s.t[i])
        s.wide = None if flat is None else I(wide); s.thin = None if flat is None else np.stack([I(np.broadcast_to(np.asarray(thin, float), (len(p), 3))[:, j]) for j in range(3)], 1)
        if flat is not None: s.thin = unit(s.thin - (s.thin * s.t).sum(1, keepdims=True) * s.t)
        s.turned = up is not None; s.B = np.cross(s.t, s.N); s.tw = np.zeros(len(s.p)); s.lo, s.hi = s.p.min(0) - s.r.max(), s.p.max(0) + s.r.max()
        for e, last in ((start, False), (end, True)):
            if isinstance(e, tuple) and e[0] == 'hole': e[1].kids.append((s, last))
            if isinstance(e, tuple) and e[0] == 'butt': e[1].next.append(s)

    def at(s, u, y): return np.interp(u, s.s, y) if y.ndim == 1 else np.stack([np.interp(u, s.s, y[:, j]) for j in range(y.shape[1])], -1)

    def near(s, x):
        """signed distance to the wall, direction away from it, and the place along the line"""
        i = s.tree.query(x)[1]; best = np.full(len(x), 1e9); J = np.zeros(len(x), int); T = np.zeros(len(x))
        for j in (np.clip(i - 1, 0, len(s.p) - 2), np.clip(i, 0, len(s.p) - 2)):
            a, e = s.p[j], s.p[j + 1] - s.p[j]; t = np.clip(((x - a) * e).sum(1) / (e * e).sum(1), 0, 1); d = np.linalg.norm(x - a - e * t[:, None], axis=1); m = d < best; best[m], J[m], T[m] = d[m], j[m], t[m]
        mix = lambda y: y[J] + (y[J + 1] - y[J]) * (T if y.ndim == 1 else T[:, None]); v = x - mix(s.p); L = np.maximum(np.linalg.norm(v, axis=1), 1e-9); r = mix(s.r); g = v / L[:, None]; u = mix(s.s)
        if s.tri is not None:
            N, B = mix(s.N), mix(s.B); f = np.arctan2((v * B).sum(1), (v * N).sum(1)); a = mix(s.tri); q = r * (1 + a * np.cos(3 * f)); dq = -3 * r * a * np.sin(3 * f)
            side = np.cross(mix(s.t), g); return L - q, unit(g - side * (dq / L)[:, None]), u
        if s.wide is not None:                                                                            # to first order
            N, e, t = unit(mix(s.thin)), mix(s.wide)[:, None], unit(mix(s.t)); c, w = (g * N).sum(1, keepdims=True) * N, (g * t).sum(1, keepdims=True) * t; M = c * e + (g - c - w) / e + w; D = 1 + ((M - g) * g).sum(1, keepdims=True); h = g + r[:, None] * D ** -1.5 * (M - D * g) / L[:, None]; k = np.maximum(np.linalg.norm(h, axis=1), 1); return (L - r / D[:, 0] ** .5) / k, h / k[:, None], u
        return L - r, g, u

    def ring(s, u, n, phase=0.):
        """one cross-section; its corners lie a little outside the round wall, so that the many-sided section has the same area"""
        c, N, B = s.at(u, s.p), unit(s.at(u, s.N)), unit(s.at(u, s.B)); f = np.arange(n) * 2 * np.pi / n + phase + s.at(u, s.tw); r = s.at(u, s.r) * (2 * np.pi / n / np.sin(2 * np.pi / n)) ** .5
        q = r * (1 + s.at(u, s.tri) * np.cos(3 * f)) if s.tri is not None else np.full(n, r); w = np.cos(f)[:, None] * N + np.sin(f)[:, None] * B
        if s.wide is not None: e, T = s.at(u, s.wide) ** .5, unit(s.at(u, s.thin)); w = e * w + (1 / e - e) * (w @ T)[:, None] * T      # a circle pressed flat: more corners where the bend is sharp
        return c + w * q[:, None]


def smin(a, ga, b, gb, k):
    """the smaller of two distances, rounded where they are alike"""
    k = np.maximum(k, 1e-6); h = np.maximum(k - np.abs(a - b), 0) / k; w = np.where(a < b, 1 - h / 2, h / 2)[:, None]
    return np.minimum(a, b) - h * h * k / 4, ga * w + gb * (1 - w)


class Solid:
    """closest point on a finished mesh"""
    def __init__(s, v, f):
        n = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1); f = f[n > 1e-9]; s.c = v[f]; s.n = pseudo_normals(v, f); P, I = [], []
        for w in ((1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6), (.05, .05, .9), (.05, .9, .05), (.9, .05, .05)): P.append((s.c * np.array(w)[None, :, None]).sum(1)); I.append(np.arange(len(f)))
        s.i = np.concatenate(I); s.tree = cKDTree(np.concatenate(P)); s.v, s.f = v, f

    def near(s, x): d, g = s(x); return d, g, np.zeros(len(d))

    def __call__(s, x):
        x = np.atleast_2d(x); t = s.i[s.tree.query(x, k=min(12, len(s.i)))[1]]; c = s.c[t]; d, g, _ = _closest(x, c[:, :, 0], c[:, :, 1], c[:, :, 2], s.n[t]); return d, g


class Skin:
    """the common skin of vessels that spring from, continue or open into one another"""
    def __init__(s, vessels, solids=None):
        s.X = np.zeros((4096, 3)); s.n = 0; s.fixed = np.zeros(4096, bool); s.Q, s.qo, s.T, s.to = [], [], [], []; s.zone, s.all, s.flat, s.given, s.solids = [], [], [], [], solids or {}
        for v in vessels:
            if not (isinstance(v.start, tuple) and v.start[0] in ('hole', 'butt')): s.grow(v)
        for v in s.all:
            if isinstance(v.end, tuple) and v.end[0] == 'hole': s.arrive(v)
        s.X = s.X[:s.n]; s.fixed = s.fixed[:s.n]; s.Q = np.array(s.Q, int).reshape(-1, 4); s.T = np.array(s.T, int).reshape(-1, 3); s.qo = np.array(s.qo, int); s.to = np.array(s.to, int); s.relax(); s.triangles(); s.zone and s.refine()

    def add(s, x, fix=False):
        x = np.atleast_2d(x); m = s.n + len(x)
        if m > len(s.X): s.X = np.vstack([s.X, np.zeros((m, 3))]); s.fixed = np.r_[s.fixed, np.zeros(m, bool)]
        s.X[s.n:m] = x; s.fixed[s.n:m] = fix; s.n = m; return np.arange(m - len(x), m)

    def strip(s, a, b, v):
        m = len(a); k = np.arange(m); k1 = (k + 1) % m; s.Q += np.stack([a[k], a[k1], b[k1], b[k]], 1).tolist(); s.qo += [v.no] * m

    def zip(s, a, fa, b, fb, v):
        """joins two rings whose counts differ; fa, fb: their angles, both rising by one turn"""
        na, nb = len(a), len(b); o = int(np.abs(np.angle(np.exp(1j * (fb - fa[0])))).argmin()); b = np.roll(b, -o); fb = np.roll(fb, -o); fb = fa[0] + np.angle(np.exp(1j * (fb[0] - fa[0]))) + np.unwrap(np.r_[fb, fb[0]]) - fb[0]; fa = np.r_[fa, fa[0] + 2 * np.pi]; i = j = 0
        while i < na or j < nb:
            if j >= nb or (i < na and fa[i + 1] + fa[i] <= fb[j + 1] + fb[j] ): s.T.append([a[i % na], a[(i + 1) % na], b[j % nb]]); i += 1
            else: s.T.append([a[i % na], b[(j + 1) % nb], b[j % nb]]); j += 1
            s.to.append(v.no)

    def fork(s, w, other, end=False):
        """where the line of w leaves (or, at its end, enters) the vessel `other`: index and place on w, place on other, steepness, half-width"""
        q = w.p[::-1] if end else w.p; r = w.r[::-1] if end else w.r; d = other.near(q)[0]; out = np.nonzero(d > 0)[0]; i = max(int(out[0]) if len(out) else len(q) - 1, 1)
        x = q[i]; so = other.near(x[None])[2][0]; to = unit(other.at(so, other.t)); tw = unit(q[min(i + 2, len(q) - 1)] - q[max(i - 2, 0)]); return i, x, so, max(np.sqrt(max(0, 1 - (tw @ to) ** 2)), .42), r[i]

    def rim(s, v, w, so, f, rb, way):
        """how far from a fork, along the wall of the parent, the wall of the branch meets it"""
        for d in np.arange(.6 * rb, 3 * rb, .1 * rb):
            u = so + way * d
            if u < 0 or u > v.L or w.near((v.at(u, v.p) + (np.cos(f) * v.at(u, v.N) + np.sin(f) * v.at(u, v.B)) * v.at(u, v.r))[None])[0][0] > .15 * rb: break
        return d

    def grow(s, v):
        """the grid of one vessel, with the openings for its branches, and then these branches"""
        v.no = len(s.all); s.all.append(v); n = v.sides; dl = 2 * np.pi / n; forks = []; kind = lambda e: e[0] if isinstance(e, tuple) else e
        for w, end in v.kids:
            i, x, so, sn, rb = s.fork(w, v, end); R = v.at(so, v.r); K = int(np.clip(round(2.3 * rb / (R * dl)), 1, min(n // 2, w.sides // 2 - 1))); c = v.at(so, v.p); q = (w.p[::-1] if end else w.p)[min(i + 3, len(w.p) - 1)] - c
            f = np.arctan2(q @ v.at(so, v.B), q @ v.at(so, v.N)); lo, hi = (s.rim(v, w, so, f, rb, e) for e in (-1, 1)); forks.append(dict(w=w, end=end, x=x, so=so, lo=so - lo, hi=so + hi, a=max(lo, hi), K=K, Ku=max(1, w.sides // 2 - K), f=f, rb=rb, k=rb * w.k * sn ** .5))
        forks.sort(key=lambda f: f['so'])
        if not v.turned and forks:                                                                      # turn the grid so that its lines run into the forks
            m = []
            for f in forks: z = f['f'] / dl - f['K'] / 2 - (m[-1] if m else 0); m.append((m[-1] if m else 0) + z - round(z))
            S = [f['so'] for f in forks]; v.tw = v.tw + np.interp(v.s, S, np.array(m) * dl) * (np.interp(v.s, [0, max(S[0], .1)], [0, 1]) if kind(v.start) in ('hole', 'butt') else 1)
        # where the rings stand: closer in bends, at changes of width and at the forks
        ds = v.s[1] - v.s[0]; box = lambda y, k: np.convolve(np.pad(y, k, mode='edge'), np.ones(2 * k + 1) / (2 * k + 1), 'valid'); kap = box(np.linalg.norm(np.gradient(v.t, v.s, axis=0), axis=1), 3); bend = box(np.abs(np.gradient(np.gradient(v.r, v.s), v.s)), 4)
        h = np.minimum(np.clip(2.1 * v.r + 1.9, 1.6, 4.5), v.turn / np.maximum(kap, 1e-6)); h = np.maximum(np.minimum(h, np.sqrt(.18 * np.maximum(v.r, .8) / np.maximum(bend, 1e-6))), .35)
        for f in forks: h = np.where((v.s > f['lo'] - .1) & (v.s < f['hi'] + .1), np.minimum(h, (f['hi'] - f['lo']) / f['Ku']), h)
        fine, places = v.fine if isinstance(v.fine, tuple) else (v.fine, [f['so'] for f in forks] + [0.] * (kind(v.start) == 'hole'))
        for z in np.atleast_1d(places) if fine else (): h = np.where(np.abs(v.s - z) < 8, np.minimum(h, fine), h)
        u0 = s.leave(v, v.start[1], False) if kind(v.start) in ('hole', 'sunk') else 0.; u1 = v.L - s.leave(v, v.end[1], True) if kind(v.end) in ('hole', 'sunk') else v.L; fixed = [u0, u1]
        for e, u in ((v.start, u0), (v.end, u1)):
            if kind(e) == 'hole': h = np.minimum(h, np.maximum(1.25 * v.at(u, v.r), .6) + .4 * np.abs(v.s - u))
        for i in range(1, len(h)): h[i] = min(h[i], h[i - 1] + .4 * ds)
        for i in range(len(h) - 2, -1, -1): h[i] = min(h[i], h[i + 1] + .4 * ds)
        for f in forks: fixed += [float(np.clip(z, u0, u1)) for z in np.linspace(f['lo'], f['hi'], f['Ku'] + 1)]
        fixed.sort(); keep = [fixed[0]]
        for z in fixed[1:-1]:
            if min(z - keep[-1], fixed[-1] - z) > .55 * v.at(z, h): keep.append(z)
        keep.append(fixed[-1]); G = np.r_[0, np.cumsum((1 / h[1:] + 1 / h[:-1]) / 2 * ds)]; U = [keep[0]]
        for a, b in zip(keep[:-1], keep[1:]): ga, gb = np.interp([a, b], v.s, G); U += np.interp(np.linspace(ga, gb, max(1, int(round(gb - ga))) + 1)[1:], G, v.s).tolist()
        U = np.array(U); U[0], U[-1] = u0, u1; phase = 0.
        if kind(v.start) == 'hole': phase = s.match(v, v.loop, u0)
        if kind(v.start) == 'butt': phase = v.start[1].last_phase
        if kind(v.end) == 'face': v.tw = v.tw + v.s / v.L * (round(phase / dl) * dl - phase)              # its last corners lie as they do in the mirror image
        rings = [s.add(v.ring(u, n, phase)) for u in U]; ang = lambda u: np.arange(n) * dl + phase + v.at(u, v.tw)
        if kind(v.start) == 'butt': s.fuse(rings[0], v.start[1].last_ring); rings[0] = v.start[1].last_ring
        elif kind(v.start) == 'hole': s.foot(v, v.start[1], v.loop, rings[0], u0, ang(u0), False)
        elif kind(v.start) == 'sunk': s.sink(v, v.start[1], rings[0], False)
        elif v.start == 'tip': s.tip(v, rings[0], False)
        else: s.lid(v, rings[0], v.p[0], False)
        v.last_phase, v.last_ring, v.last = phase + v.tw[-1], rings[-1], (u1, ang(u1))
        if kind(v.end) == 'sunk': s.sink(v, v.end[1], rings[-1], True)
        elif v.end == 'tip': s.tip(v, rings[-1], True)
        elif kind(v.end) in ('cap', 'face'): s.lid(v, rings[-1], v.p[-1], True)
        gone = np.zeros((len(U), n), bool); G = np.array(rings)                                          # the skin, less the openings
        for f in forks:
            j0 = int(np.abs(U - f['lo']).argmin()); j1 = max(int(np.abs(U - f['hi']).argmin()), j0 + 1)
            if j1 > len(U) - 1: j0, j1 = len(U) - 2, len(U) - 1
            K = f['K'] + (1 if j1 - j0 + f['K'] < 3 else 0); k0 = int(round((f['f'] - phase - v.at(f['so'], v.tw)) / dl - K / 2)); cells = [(j, (k0 + k) % n) for j in range(j0, j1) for k in range(K)]
            if any(gone[c] for c in cells): raise ValueError(f'{v.name}: the openings for its branches overlap at {f["w"].name}')
            for c in cells: gone[c] = True
            k = lambda i: (k0 + i) % n; loop = np.array([G[j0, k(i)] for i in range(K)] + [G[j, k(K)] for j in range(j0, j1)] + [G[j1, k(i)] for i in range(K, 0, -1)] + [G[j, k(0)] for j in range(j1, j0, -1)]); s.zone.append((f['x'], f['a'] + 1.6 * f['rb'] + .3, f['w'], f['k'], f['end']))
            if f['end']: f['w'].loop_end = loop
            else: f['w'].loop = loop
        for j in range(len(U) - 1):
            for k in range(n):
                if not gone[j, k]: s.Q.append([G[j, k], G[j, (k + 1) % n], G[j + 1, (k + 1) % n], G[j + 1, k]]); s.qo.append(v.no)
        for f in forks:
            if not f['end']: s.grow(f['w'])
        for w in v.next: s.grow(w)

    def fuse(s, a, b): s.X[a] = s.X[b]

    def leave(s, v, other, end):
        """how far from its end the first full ring of a vessel stands clear of the other one"""
        far = s.solids[other] if isinstance(other, str) else other
        for u in np.arange(0, min(v.L * .8, 40), .2):
            if far.near(v.ring(v.L - u if end else u, 12))[0].min() > .12 * v.at(v.L - u if end else u, v.r): return u
        raise ValueError(f'{v.name} does not get clear of {other if isinstance(other, str) else other.name}')

    def angles(s, v, loop, u):
        """the points of an opening, in the order in which they go round the vessel that starts there"""
        x = s.X[loop]; c, N, B = x.mean(0), unit(v.at(u, v.N)), unit(v.at(u, v.B)); f = np.unwrap(np.arctan2((x - c) @ B, (x - c) @ N))
        if f[-1] < f[0]: loop = np.r_[loop[:1], loop[1:][::-1]]; x = s.X[loop]; f = np.unwrap(np.arctan2((x - c) @ B, (x - c) @ N))
        return loop, np.maximum.accumulate(f)

    def match(s, v, loop, u):
        """turns a ring so that its corners face those of an opening"""
        _, f = s.angles(v, loop, u); return float(np.angle(np.exp(1j * (f - np.linspace(0, 2 * np.pi, len(f), endpoint=False))).mean())) - float(v.at(u, v.tw))

    def foot(s, v, parent, loop, ring, u, fr, end):
        """rows of points between an opening of the parent and the first (or last) full ring of the vessel; they belong to the parent"""
        loop, f = s.angles(v, loop, u); n = len(ring); fr = f[0] + np.angle(np.exp(1j * (fr - f[0]))) if 0 else fr; A = s.X[loop]; ff = np.r_[f, f[0] + 2 * np.pi]; z = f[0] + (fr - f[0]) % (2 * np.pi); AA = np.vstack([A, A[:1]]); a = np.stack([np.interp(z, ff, AA[:, j]) for j in range(3)], 1); b = s.X[ring]
        gap = np.linalg.norm(a - b, axis=1); m = int(np.clip(round((gap.mean() + gap.max()) / 2 / max(2 * np.pi * v.at(u, v.r) / n * 1.15, .42)), 1, 6)); last = None
        for i in range(1, m): row = s.add(a + (b - a) * i / m); s.link(loop, f, row, fr, parent, end) if last is None else s.way(last, row, parent, end); last = row
        s.link(loop, f, ring, fr, parent, end) if last is None else s.way(last, ring, parent, end)

    def link(s, loop, f, row, fr, v, end):
        if len(loop) == len(row) and not end:
            o = int(np.abs(np.angle(np.exp(1j * (fr - f[0])))).argmin()); s.strip(loop, np.roll(row, -o), v); return
        k = len(s.T); s.zip(loop, f, row, fr, v)
        if end: s.T[k:] = [t[::-1] for t in s.T[k:]]

    def way(s, a, b, v, end): s.strip(b, a, v) if end else s.strip(a, b, v)

    def arrive(s, v):
        """the end of a vessel that opens into another one"""
        u, f = v.last; s.foot(v, v.end[1], v.loop_end, v.last_ring, u, f, True)

    def sink(s, v, other, ring, end):
        """the flared foot of a vessel on the wall of a shape of the source"""
        solid = s.solids[other]; line, r = (v.p[::-1], v.r[::-1]) if end else (v.p, v.r); i = max(int(np.nonzero(solid(line)[0] > 0)[0][0]), 1); x, rb = line[i], r[i]; g = solid(x[None])[1][0]; tw = unit(line[i + 2] - line[max(i - 2, 0)]); sn = max(np.sqrt(max(0, (tw @ g) ** 2)), .45); k = .7 * rb; R = s.X[ring]; c = R.mean(0); q = x + unit(R - c) * (rb + k)
        for _ in range(60):
            d1, g1 = solid(q); q = q - (d1 + .15)[:, None] * g1; d2, g2, _ = v.near(q); h = g2 - (g2 * g1).sum(1, keepdims=True) * g1; q = q - np.clip((d2 - k * .6) / np.maximum((h * h).sum(1), .08), -.4, .4)[:, None] * h; a, b = np.roll(q, 1, 0), np.roll(q, -1, 0); t = unit(b - a); q = q + .5 * (((a + b) / 2 - q) * t).sum(1, keepdims=True) * t      # evenly spaced round the foot
        d1, g1 = solid(q); q = q - (d1 + .15)[:, None] * g1; m = int(np.clip(round(np.linalg.norm(q - R, axis=1).mean() / max(2 * np.pi * rb / len(R) * 1.1, .4)), 3, 6)); last = rim = s.add(q, True); s.given.append((rim, solid(q)[1])); s.zone.append((x, 2.3 * rb / sn + k, None, 0, end)); v.on = getattr(v, 'on', []) + [(solid, k, x, 2.6 * rb / sn + k)]
        for i in range(1, m): row = s.add(q + (R - q) * i / m); s.way(last, row, v, end); last = row
        s.way(last, ring, v, end); s.lid(v, rim, q.mean(0) - solid(q.mean(0)[None])[1][0] * .5 * rb, end)

    def tip(s, v, ring, end):
        j = -1 if end else 0; t = v.t[j] * (1 if end else -1); x = s.X[ring]; c = x.mean(0); a = s.add(c + (x - c) * .74 + t * .5 * v.r[j]); s.way(a, ring, v, end) if not end else s.strip(ring, a, v); s.lid(v, a, c + t * .86 * v.r[j], end, False)

    def lid(s, v, ring, x, end, flat=True):
        q = s.add(x, True)[0]; m = len(ring); s.flat += [q] * flat; s.T += [[ring[k], ring[(k + 1) % m], q] if end else [ring[(k + 1) % m], ring[k], q] for k in range(m)]; s.to += [v.no] * m

    def field(s, x):
        """distance to all vessels, rounded at their forks, and the direction away from them"""
        d, g = np.full(len(x), 1e3), np.zeros((len(x), 3)); z = {}
        for o, a, w, k, _ in s.zone: z.setdefault(w, []).append((o, a, k))
        for v in s.all:
            i = np.nonzero(((x > v.lo - 3) & (x < v.hi + 3)).all(1))[0]
            if not len(i): continue
            e, h, _ = v.near(x[i]); k = np.zeros(len(i))
            for o, a, kk in z.get(v, []): k = np.maximum(k, kk * fade(np.linalg.norm(x[i] - o, axis=1) / (a * 1.15)))
            for w, end in v.kids:
                if w.no < v.no:                                                                         # a vessel that opens into this one was met before
                    for o, a, kk in z.get(w, []): k = np.maximum(k, kk * fade(np.linalg.norm(x[i] - o, axis=1) / (a * 1.15)))
            d[i], g[i] = smin(d[i], g[i], e, h, k)
        for v in s.all:
            for solid, k, o, a in getattr(v, 'on', []):
                m = np.linalg.norm(x - o, axis=1) < a * 1.2
                if m.any(): e, h = solid(x[m]); d[m], g[m] = smin(d[m], g[m], e, h, np.full(m.sum(), k))
        return d, g

    def relax(s):
        """evens out the points round the forks and lays them on the common smooth surface"""
        X = s.X; T = s.T; loose = T[~s.fixed[T].any(1)]; E = np.unique(np.sort(np.vstack([s.Q[:, [0, 1]], s.Q[:, [1, 2]], s.Q[:, [2, 3]], s.Q[:, [3, 0]], loose[:, [0, 1]], loose[:, [1, 2]], loose[:, [2, 0]]]), 1), axis=0); w = np.zeros(len(X))
        for o, a, *_ in s.zone: w = np.maximum(w, fade(np.linalg.norm(X - o, axis=1) / a))
        w[s.fixed] = 0; used = np.zeros(len(X), bool); used[E.ravel()] = True; m = np.nonzero((w > 0) & used)[0]; near = np.zeros(len(X), bool); near[m] = True; E = E[near[E].any(1)]
        if not len(m): return
        up = s.lift(X[m]); wm = w[m, None]
        for it in range(30):
            S = np.zeros_like(X); c = np.zeros(len(X)); L = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
            for a, b in ((0, 1), (1, 0)): np.add.at(S, E[:, a], X[E[:, b]] * L[:, None]); np.add.at(c, E[:, a], L)
            D = S[m] / np.maximum(c[m], 1e-9)[:, None] - X[m]; d, g = s.field(X[m]); gn = unit(g); D -= (D * gn).sum(1, keepdims=True) * gn; X[m] += .45 * wm * D
            for _ in range(2): d, g = s.field(X[m]); X[m] -= np.clip(d - up, -.8, .8)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), .2) * np.minimum(1, wm * 3)

    def lift(s, x):
        """how far the corners of a many-sided tube stand outside the round one"""
        out = np.zeros(len(x)); best = np.full(len(x), 1e9)
        for v in s.all:
            i = np.nonzero(((x > v.lo - 2) & (x < v.hi + 2)).all(1))[0]
            if len(i): d, _, u = v.near(x[i]); z = v.at(u, v.r) * ((2 * np.pi / v.sides / np.sin(2 * np.pi / v.sides)) ** .5 - 1); k = d < best[i]; out[i[k]] = z[k]; best[i[k]] = d[k]
        return out

    def triangles(s):
        """cuts the four-sided cells along the diagonal that folds less"""
        X, Q = s.X, s.Q; a, b, c, d = (X[Q[:, j]] for j in range(4)); fold = lambda p, q, r, t: (unit(np.cross(q - p, r - p)) * unit(np.cross(r - p, t - p))).sum(1)
        one = fold(a, b, c, d) + 1e-3 * (np.linalg.norm(a - c, axis=1) < np.linalg.norm(b - d, axis=1)) >= fold(b, c, d, a); F = np.vstack([np.where(one[:, None], Q[:, [0, 1, 2]], Q[:, [1, 2, 3]]), np.where(one[:, None], Q[:, [0, 2, 3]], Q[:, [1, 3, 0]]), s.T]); own = np.r_[s.qo, s.qo, s.to]
        ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0]); s.F, s.own = F[ok], own[ok]

    def refine(s, turns=5):
        """round the forks, where few long edges would cut across the hollow between two vessels: edges are turned, or cut in two, until the mesh follows the smooth surface"""
        part = np.array([v.part for v in s.all])
        def around(x):
            w = np.zeros(len(x)); r = np.full(len(x), 9.)
            for o, a, v, k, _ in s.zone:
                if v is not None: d = np.linalg.norm(x - o, axis=1) / a; w = np.maximum(w, fade(d)); r = np.where(d < 1.4, np.minimum(r, k / v.k), r)
            return w, r
        def off(x): d = s.field(x)[0] - s.lift(x); return np.where(d > 0, d, -.35 * d)                   # a chord across a hollow is seen, the flat faces of a round tube are not
        for turn in range(turns):
            for cut in (False, False, True):
                X, F = s.X, s.F; w, _ = around(X); near = (w > .05) & ~s.fixed; D = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); C = np.r_[F[:, 2], F[:, 0], F[:, 1]]; t = np.tile(np.arange(len(F)), 3); n = len(X); key = D[:, 0] * n + D[:, 1]; o = np.argsort(key); back = D[:, 1] * n + D[:, 0]; k = o[np.searchsorted(key[o], back)]; e = np.nonzero((D[:, 0] < D[:, 1]) & near[D[:, 0]] & near[D[:, 1]])[0]
                a, b, c, d, t1, t2 = D[e, 0], D[e, 1], C[e], C[k[e]], t[e], t[k[e]]; mid = (X[a] + X[b]) / 2; dev = off(mid); used = np.zeros(len(F), bool)
                if not cut:
                    m = (part[s.own[t1]] == part[s.own[t2]]) & near[c] & near[d] & ~np.isin(np.minimum(c, d) * n + np.maximum(c, d), np.minimum(D[:, 0], D[:, 1]) * n + np.maximum(D[:, 0], D[:, 1])); a, b, c, d, t1, t2, dev, mid = (z[m] for z in (a, b, c, d, t1, t2, dev, mid))
                    if not len(a): continue
                    g = unit(s.field(mid)[1]); shape = lambda p, q, r: (lambda q1: (q1 * g).sum(1) / np.maximum(np.maximum(((X[q] - X[p]) ** 2).sum(1), ((X[r] - X[q]) ** 2).sum(1)), ((X[p] - X[r]) ** 2).sum(1)))(np.cross(X[q] - X[p], X[r] - X[p]))
                    new = np.minimum(shape(a, d, c), shape(d, b, c)); was = np.minimum(shape(a, b, c), shape(b, a, d)); gain = dev - off((X[c] + X[d]) / 2) + .08 * (np.clip(new, -1, .8) - np.clip(was, -1, .8)); taken = set()
                    for i in np.argsort(-gain):
                        if gain[i] < .015: break
                        if new[i] < .12 or used[t1[i]] or used[t2[i]] or (min(c[i], d[i]), max(c[i], d[i])) in taken: continue
                        used[[t1[i], t2[i]]] = True; taken.add((min(c[i], d[i]), max(c[i], d[i]))); s.F[t1[i]] = [a[i], d[i], c[i]]; s.F[t2[i]] = [d[i], b[i], c[i]]
                else:
                    _, r = around(mid); L = np.linalg.norm(X[a] - X[b], axis=1); go = (dev > np.maximum(.05, .1 * r)) & (L > np.maximum(.32, .5 * r)); add, own = [], []
                    for i in np.argsort(-dev / np.maximum(r, .5)):
                        if not go[i] or used[t1[i]] or used[t2[i]]: continue
                        used[[t1[i], t2[i]]] = True; q = s.add(mid[i])[0]; s.F[t1[i]] = [a[i], q, c[i]]; s.F[t2[i]] = [b[i], q, d[i]]; add += [[q, b[i], c[i]], [q, a[i], d[i]]]; own += [s.own[t1[i]], s.own[t2[i]]]
                    s.X, s.fixed = s.X[:s.n], s.fixed[:s.n]
                    if add: s.F = np.vstack([s.F, add]); s.own = np.r_[s.own, own]
            X, F = s.X, s.F; w, _ = around(X); w[s.fixed] = 0; m = np.nonzero(w > 0)[0]; loose = F[~s.fixed[F].any(1)]; D = np.vstack([loose[:, [0, 1]], loose[:, [1, 2]], loose[:, [2, 0]]]); E, inv, num = np.unique(np.sort(D, 1), axis=0, return_inverse=True, return_counts=True); up = s.lift(X[m])
            P = np.tile(part[s.own[~s.fixed[F].any(1)]], 3); first = np.full(len(E), '', P.dtype); first[inv.ravel()] = P; border = np.zeros(len(X), bool); border[D[first[inv.ravel()] != P].ravel()] = True; slide = np.where(border, .0, w)[m, None]; T = loose[(w[loose] > 0).any(1)]
            def turned():
                """points of triangles that look inwards"""
                q = X[T]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); bad = (unit(n) * unit(s.field(q.mean(1))[1])).sum(1) < .15; out = np.zeros(len(X), bool); out[T[bad].ravel()] = True; return out
            was = turned()
            for it in range(6):
                S = np.zeros_like(X); c = np.zeros(len(X)); L = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1); keep = X.copy()
                for a, b in ((0, 1), (1, 0)): np.add.at(S, E[:, a], X[E[:, b]] * L[:, None]); np.add.at(c, E[:, a], L)
                D = S[m] / np.maximum(c[m], 1e-9)[:, None] - X[m]; d, g = s.field(X[m]); gn = unit(g); D -= (D * gn).sum(1, keepdims=True) * gn; X[m] += .25 * slide * D
                for _ in range(2): d, g = s.field(X[m]); X[m] -= np.clip(d - up, -.8, .8)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), .2) * np.minimum(1, w[m, None] * 3)
                now = turned() & ~was; X[now] = keep[now]
        for it in range(40):                                                                             # triangles that still look inwards: their points go to the middle of their neighbours
            bad = np.nonzero(turned() & ~s.fixed)[0]
            if not len(bad): break
            S = np.zeros_like(X); c = np.zeros(len(X))
            for a, b in ((0, 1), (1, 0)): np.add.at(S, E[:, a], X[E[:, b]]); np.add.at(c, E[:, a], 1)
            X[bad] += .7 * (S[bad] / c[bad, None] - X[bad]); up = s.lift(X[bad])
            for _ in range(2): d, g = s.field(X[bad]); X[bad] -= np.clip(d - up, -.8, .8)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), .2)
        s.creases(w, around(X)[1], part); s.settle((w > 0) & ~s.fixed & ~border, around(X)[1])

    def creases(s, w, r, part):
        """creases sharper than a right angle, deep in the forks: the points there go to the middle of their neighbours but never far beneath the smooth surface, or edges are turned; only what makes a place smoother is kept"""
        X, F = s.X, s.F; can = (w > 0) & ~s.fixed; up = np.zeros(len(X)); up[can] = s.lift(X[can]); own = part[s.own]; face = lambda q: unit(np.cross(q[..., 1, :] - q[..., 0, :], q[..., 2, :] - q[..., 0, :])); cost = lambda c: np.maximum(0, .35 - c) ** 2
        for it in range(90):
            if it % 9 == 0:
                T = np.nonzero(can[F].any(1))[0]; side = {(int(F[t, j]), int(F[t, (j + 1) % 3])): int(t) for t in T for j in range(3)}; edge = np.array([k for k in side if k[0] < k[1] and k[::-1] in side]); pair = np.array([(side[a, b], side[b, a]) for a, b in edge.tolist()])
                E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
            f = face(X[F]); c = (f[pair[:, 0]] * f[pair[:, 1]]).sum(1); sharp = np.nonzero(c < .12)[0]
            if not len(sharp): break
            if it % 9 == 8:
                used = set()
                for i in sharp[np.argsort(c[sharp])]:
                    (a, b), (t1, t2) = map(int, edge[i]), map(int, pair[i]); x, y = int(F[t1].sum()) - a - b, int(F[t2].sum()) - a - b; ring = [side.get(k) for k in ((x, b), (a, x), (y, a), (b, y))]
                    if {t1, t2} & used or own[t1] != own[t2] or (x, y) in side or (y, x) in side or None in ring: continue
                    n1, n2, n3, n4 = f[ring]; m1, m2 = face(X[[[a, y, x], [y, b, x]]]); was = cost(np.array([c[i], f[t1] @ n1, f[t1] @ n2, f[t2] @ n3, f[t2] @ n4])).sum(); now = cost(np.array([m1 @ m2, m2 @ n1, m1 @ n2, m1 @ n3, m2 @ n4])).sum()
                    if now < was - .02: F[t1], F[t2] = [a, y, x], [y, b, x]; used |= {t1, t2, *ring}
                continue
            q = np.zeros(len(X), bool); q[F[pair[sharp].ravel()].ravel()] = True
            for _ in range(it % 3): q[E[q[E].any(1)]] = True                                             # with their neighbours, and with these ones' neighbours
            bad = np.nonzero(q & can)[0]; Y = X.copy(); S = np.zeros_like(X); m = np.zeros(len(X)); inner = E[q[E].all(1)]; group = connected_components(coo_matrix((np.ones(len(inner)), inner.T), (len(X),) * 2), directed=False)[1]; group[~(q & can)] = -1
            for a, b in ((0, 1), (1, 0)): np.add.at(S, E[:, a], X[E[:, b]]); np.add.at(m, E[:, a], 1)
            Y[bad] += (.5 if it % 9 < 6 else .2) * (S[bad] / np.maximum(m[bad, None], 1) - X[bad]); d, g = s.field(Y[bad]); e = d - up[bad]; most = .12 * np.minimum(r[bad], 2); Y[bad] -= (e - np.clip(e, -most, 4 * most))[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), .2)
            fy = face(Y[F]); cy = (fy[pair[:, 0]] * fy[pair[:, 1]]).sum(1); where = np.maximum(group[F[pair[:, 0]]].max(1), group[F[pair[:, 1]]].max(1)); k = where >= 0; gain = np.bincount(where[k], cost(c[k]) - cost(cy[k]), group.max() + 1); good = bad[gain[group[bad]] > 1e-6]; X[good] = Y[good]

    def settle(s, can, r):
        """the creases that are left: each point there tries small steps in all directions, near the smooth surface, and takes the one that leaves the faces round it flattest"""
        X, F = s.X, s.F; rng = np.random.default_rng(1); at = {(int(t[j]), int(t[(j + 1) % 3])): int(t[(j + 2) % 3]) for t in F for j in range(3)}; edge = np.array([k for k in at if k[0] < k[1] and k[::-1] in at and can[list(k)].any()]); C = np.array([[at[a, b], at[b, a]] for a, b in edge.tolist()]); rings = {}
        cos = lambda a, b, c, d: (unit(np.cross(X[b] - X[a], X[c] - X[a])) * unit(np.cross(X[a] - X[b], X[d] - X[b]))).sum(1)
        for turn in range(24):
            sharp = np.nonzero(cos(edge[:, 0], edge[:, 1], C[:, 0], C[:, 1]) < .3)[0]
            for v in np.unique(np.c_[edge[sharp], C[sharp]]):
                if not can[v]: continue
                if v not in rings:
                    q = [next(b for a, b in at if a == v)]
                    while at.get((v, q[-1])) not in (None, q[0]): q.append(at[v, q[-1]])
                    rings[v] = (np.array(q), np.array([at.get((b, a), -1) for a, b in zip(q, q[1:] + q[:1])])) if at.get((v, q[-1])) == q[0] else None
                if rings[v] is None or (rings[v][1] < 0).any(): continue
                q, o = rings[v]; q1 = np.roll(q, -1); x = X[v] + np.vstack([np.zeros(3), rng.normal(size=(60, 3)) * min(r[v], 2) * .3 * .88 ** turn]); d, g = s.field(x); e = d - s.lift(x[:1])[0]; most = .12 * min(r[v], 2)
                n = np.cross(X[q] - x[:, None], X[q1] - x[:, None]); size = np.linalg.norm(n, axis=2); side = np.maximum(np.maximum(np.linalg.norm(X[q] - x[:, None], axis=2), np.linalg.norm(X[q1] - x[:, None], axis=2)), np.linalg.norm(X[q1] - X[q], axis=1)); flat = (size / side).min(1); n = unit(n); out = unit(np.cross(X[q] - X[q1], X[o] - X[q1]))
                cost = (np.maximum(0, .5 - (n * np.roll(n, -1, 1)).sum(2)) ** 2).sum(1) + (np.maximum(0, .5 - (n * out).sum(2)) ** 2).sum(1) + 9 * ((flat < min(flat[0], .15)) | (e < min(e[0], -most)) | (e > max(e[0], 4 * most)) | ((n * unit(g)[:, None]).sum(2).min(1) < min((n[0] * unit(g[:1])).sum(1).min(), .1))); X[v] = x[cost.argmin()]

    def parts(s):
        """{part: (points, triangles, normals)}"""
        X, F, own = s.X, s.F, s.own; N = unit(s.field(X)[1]); fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); M = np.zeros_like(X); [np.add.at(M, F[:, j], fn) for j in range(3)]; M = unit(M); w = np.where(s.fixed, 0, np.clip(((N * M).sum(1) - .5) / .3, 0, 1))[:, None]; N = unit(N * w + M * (1 - w))      # deep in a fork, the shading of the faces
        free = np.ones(len(X), bool); fn = unit(fn)
        for i, n in s.given: N[i] = n; free[i] = False
        for _ in range(40): off = ((N[F] * fn[:, None]).sum(2) < .25) & free[F] & ~np.isin(F, s.flat).any(1)[:, None]; np.add.at(N, F[off], .1 * np.repeat(fn[:, None], 3, 1)[off]); N = unit(N)      # no corner shaded from behind
        name = np.array([v.part for v in s.all]); out = {}
        for part in dict.fromkeys(name.tolist()):
            G = F[name[own] == part]; E = np.sort(np.vstack([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); D = np.vstack([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]); _, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); open_ = D[cnt[inv.ravel()] == 1]; V, NN = X, N
            shut = np.isin(G, s.flat); lids = [G[(G == q).any(1)] for q in np.unique(G[shut])]; G = G[~shut.any(1)]; nxt = {int(b): int(a) for a, b in open_}      # closed ends, and rims that were cut
            while nxt:
                i = next(iter(nxt)); loop = [i]
                while nxt.get(loop[-1]) is not None and nxt[loop[-1]] != i: loop.append(nxt.pop(loop[-1]))
                nxt.pop(loop[-1], None); loop = np.array(loop); lids.append(np.stack([loop, np.roll(loop, -1), np.full(len(loop), len(V))], 1)); V = np.vstack([V, X[loop].mean(0)]); NN = np.vstack([NN, np.zeros(3)])
            for T in lids:                                                                               # each lid with its own points and shading
                use, t = np.unique(T, return_inverse=True); t = t.reshape(-1, 3); q = V[use]; n = np.zeros_like(q); fn = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]); [np.add.at(n, t[:, j], fn) for j in range(3)]
                G = np.vstack([G, t + len(V)]); V = np.vstack([V, q]); NN = np.vstack([NN, unit(n)])
            use = np.unique(G); new = np.full(len(V), -1); new[use] = np.arange(len(use)); out[part] = V[use], new[G], NN[use]
        return out
