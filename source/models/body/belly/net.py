"""A net of vessels as one closed skin, loops included. Vessels are lines with a radius at every point; where three or more meet, their last rings are joined by
the smallest skin that holds them all (a convex hull without the rings' own faces), so no tube ends inside another one."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull


def arc(p): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
def unit(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Net:
    def __init__(s): s.node, s.fixed, s.room, s.edge = [], [], [], []
    def add_node(s, p, fixed=False, room=0.): s.node.append(np.array(p, float)); s.fixed.append(fixed); s.room.append(room); return len(s.node) - 1
    def add(s, a, b, q, r, **tag):
        q = np.array(q, float); q[0], q[-1] = s.node[a], s.node[b]; s.edge.append(dict(a=a, b=b, q=q, r=np.array(r, float), **tag)); return len(s.edge) - 1
    def split(s, e, i, room=0.):
        """puts a node at point i of edge e; the edge keeps its first half, a new edge gets the rest"""
        E = s.edge[e]; n = s.add_node(E['q'][i], room=room); F = {k: v for k, v in E.items()}
        for k in ('q', 'r', 'u', 'h'):
            if k in E: F[k] = E[k][i:].copy(); E[k] = E[k][:i + 1].copy()
        F['a'], E['b'] = n, n; s.edge.append(F); return n, len(s.edge) - 1
    def drop(s, k):
        """takes out edge k, whose far end is free; the two pieces of the vessel that it left become one again"""
        n = s.edge.pop(k)['a']; i, j = [m for m, e in enumerate(s.edge) if n in (e['a'], e['b'])]; A, B = s.edge[i], s.edge[j]
        for e, right in ((A, A['b'] == n), (B, B['a'] == n)):
            if not right: e['q'], e['r'], e['a'], e['b'] = e['q'][::-1], e['r'][::-1], e['b'], e['a']
        A['q'], A['r'], A['b'] = np.vstack([A['q'], B['q'][1:]]), np.r_[A['r'], B['r'][1:]], B['b']; s.edge.pop(j)


class Curve:
    """smooth line by arc length, with its radius"""
    def __init__(s, q, r):
        t = arc(q); k = np.r_[True, np.diff(t) > 1e-6]; t, q, r = t[k], q[k], r[k]; s.L = t[-1]; s.f = CubicSpline(t, q); s.d = s.f.derivative(); s.dd = s.d.derivative(); s.t, s.rr = t, r
    def p(s, x): return s.f(x)
    def tan(s, x): return unit(s.d(x))
    def r(s, x): return np.interp(x, s.t, s.rr)
    def bend(s, x): d, e = s.d(x), s.dd(x); return np.linalg.norm(np.cross(d, e), axis=-1) / np.maximum(np.linalg.norm(d, axis=-1), 1e-9) ** 3


def ring(p, t, u, r, n):
    a = np.arange(n) * 2 * np.pi / n; w = np.cross(t, u); return p + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * w)


def places(c, a, b, tol, most, turn=9.):
    """places along a curve between a and b, close together where it bends: never more than turn (radians) or tol (mm) from one to the next"""
    x = np.linspace(a, b, max(int((b - a) / .25), 8) + 1); k = np.maximum(c.bend(x), 1e-6); step = np.clip(np.minimum(np.sqrt(8 * tol / k), turn / k), 1.1 * c.r(x), most); f = np.r_[0, np.cumsum(np.diff(x) * (1 / step[1:] + 1 / step[:-1]) / 2)]; n = max(1, int(np.ceil(f[-1] - .15))); return np.interp(np.linspace(0, f[-1], n + 1), f, x)


def rooted(c, e, r, n, u, fillet=.75):
    """the first rings of a vessel that comes out of a larger one, whose wall is the distance field e["into"], its direction there e["along"] and its half-width e["wide"]: its rim under that wall, then three rings that follow the wall and round off the corner between the two.
    Returns the rings and the place where the vessel goes on as a plain tube"""
    x = np.linspace(0, min(8., .7 * c.L), 81); d = e['into'](c.p(x))[0]; i = max(int((d > 0).argmax()), 1); out = x[i - 1] + (x[i] - x[i - 1]) * d[i - 1] / (d[i - 1] - d[i]); p, t = c.p(out), c.tan(out); u = unit(u - (u @ t) * t)
    a = np.arange(n) * 2 * np.pi / n; rim = np.cos(a)[:, None] * u + np.sin(a)[:, None] * np.cross(t, u); f = np.clip(.84 * e['wide'] / np.maximum(np.abs(rim @ unit(np.cross(e['along'], t))), 1e-3) - r, .03, min(fillet, .7 * r)); s = np.linspace(4., -2 * e['wide'], 90); R = []; end = out
    for wide, high in ((.8, .1), (.3, .36), (0., 1.)):
        q = p + (r + wide * f)[:, None] * rim; h = np.maximum(high * f, .06); d = e['into']((q[:, None] + s[None, :, None] * t).reshape(-1, 3))[0].reshape(n, -1) - h[:, None]; j = np.where((d < 0).any(1), (d < 0).argmax(1), d.argmin(1)).clip(1); d0, d1 = d[np.arange(n), j - 1], d[np.arange(n), j]; g = s[j - 1] + (s[j] - s[j - 1]) * np.clip(d0 / np.where(d0 - d1 == 0, 1, d0 - d1), 0, 1); R.append(q + g[:, None] * t); end = max(end, out + g.max())
    return [R[0] - .5 * e['into'](R[0])[1], *R], end + .45 * r, u


def skin(net, sides, tol=.08, most=6., turn=.42, report=None, memo=None):
    """closed mesh of the whole net. A node with one edge is a free end and is closed with a blunt point; an edge with "into" flows out of the wall of a larger vessel (see rooted).
    tol, most, turn: see places(); an edge with "ease" may bend so many times more from one ring to the next; memo: a dictionary that keeps the work done on the forks for the next call"""
    C = [Curve(e['q'], e['r']) for e in net.edge]; at = {}; memo = {} if memo is None else memo
    for k, e in enumerate(net.edge): at.setdefault(e['a'], []).append((k, 0)); at.setdefault(e['b'], []).append((k, 1))
    N = [sides(float(np.median(e['r'])), e) for e in net.edge]; trim = np.zeros((len(C), 2)); size = {n: 1. for n in at}; forks = [n for n in at if len(at[n]) > 2]

    def thin(k, x):
        """a vessel is a little thinner next to a fork that has too little room"""
        e, L = net.edge[k], C[k].L; f = 1.
        for n, d in ((e['a'], x), (e['b'], L - x)): f = f * (size[n] + (1 - size[n]) * np.clip((d - 4) / 4, 0, 1))
        return C[k].r(x) * f

    def cut(k, s, x, n, u=None, m=10):
        """the section of vessel k at x mm from its fork n, on a plane square to the line from the fork, so that vessels that part and then run on side by side still face away from each other"""
        c = C[k]; y = x if s == 0 else c.L - x; p, t = c.p(y), c.tan(y) * (1 if s == 0 else -1); w = unit(p - net.node[n]); w = t if w @ t < .75 else w; u = unit(np.cross(t, [0.31, 0.77, 0.55])) if u is None else u
        q = ring(p, t, u, float(thin(k, y)), m); return p, w, q - np.outer((q - p) @ w / (t @ w), t)

    def fit(n):
        """how far from the fork every vessel has to start, so that all its rings lie on one convex skin"""
        inc = at[n]; key = n, *((s, C[k].rr.tobytes(), size[net.edge[k]['a']], size[net.edge[k]['b']]) for k, s in inc)
        if key not in memo: memo[key] = search(inc, n)
        return memo[key]

    def search(inc, n):
        d = np.array([.35 * thin(k, 0. if s == 0 else C[k].L) + .05 for k, s in inc])
        for _ in range(300):
            E = [cut(k, s, x, n) for (k, s), x in zip(inc, d)]; worst = np.array([max(((q - p) @ w).max() for j, (_, _, q) in enumerate(E) if j != i) for i, (p, w, _) in enumerate(E)]) + .04
            if (worst <= 0).all(): return d, True
            d = d + np.clip(worst, 0, .3) * (worst > 0)
            if any(x > .85 * C[k].L for (k, s), x in zip(inc, d)): return d, False
        return d, False

    todo = set(forks); bad = []
    for _ in range(14):
        ok = {}
        for n in todo:
            d, ok[n] = fit(n)
            for (k, s), x in zip(at[n], d): trim[k, s] = x
        again = {n for n in todo if not ok[n]}
        for k, e in enumerate(net.edge):
            if trim[k].sum() > C[k].L - .25: again |= {n for n in (e['a'], e['b']) if len(at[n]) > 2}
        if not again: break
        for n in again: size[n] *= .88
        todo = again
    else: bad = sorted(again)
    def tilted(k, joint, p, t, u, r, m):
        w = unit(p - net.node[joint[0]]); s = t if joint[1] == 0 else -t; w = s if w @ s < .75 else w; q = ring(p, t, u, r, m); return q - np.outer((q - p) @ w / (t @ w), t)

    V, F, at_node, count = [], [], {}, 0
    for k, (c, e) in enumerate(zip(C, net.edge)):
        n = N[k]; a, b = trim[k, 0], c.L - trim[k, 1]
        w = e.get('ease', 1.); rings, foot = [], None; u = unit(np.cross(c.tan(a), [0.31, 0.77, 0.55]))
        if e.get('into'): rings, a, u = rooted(c, e, float(c.r(0.)), n, u); foot = c.p(0.), -c.tan(0.), 0.
        x = places(c, a, b, tol * w, most, turn * w); P, T, R = c.p(x), c.tan(x), thin(k, x); u = unit(u - (u @ T[0]) * T[0]); lead = len(rings)
        for i in range(len(x)):
            if i:                                                                   # frame carried along without twist
                v1 = P[i] - P[i - 1]; c1 = v1 @ v1; uL = u - 2 / c1 * (v1 @ u) * v1; tL = T[i - 1] - 2 / c1 * (v1 @ T[i - 1]) * v1; v2 = T[i] - tL; c2 = v2 @ v2; u = uL - (2 / c2 * (v2 @ uL) * v2 if c2 > 1e-14 else 0); u = unit(u - (u @ T[i]) * T[i])
            joint = (e['a'], 0, trim[k, 0]) if i == 0 and not lead and len(at[e['a']]) > 2 else (e['b'], 1, trim[k, 1]) if i == len(x) - 1 and len(at[e['b']]) > 2 else None
            rings.append(ring(P[i], T[i], u, R[i], n) if not joint else tilted(k, joint, P[i], T[i], u, R[i], n))
        m = lead + len(x); ids = np.arange(count, count + n * m).reshape(m, n); V.append(np.concatenate(rings)); count += n * m
        for i in range(m - 1): p, q = ids[i], ids[i + 1]; F.append(np.c_[p, np.roll(p, -1), np.roll(q, -1)]); F.append(np.c_[p, np.roll(q, -1), q])
        for side, nd, idr, pt, tt, rr in ((0, e['a'], ids[0], *(foot or (P[0], -T[0], R[0]))), (1, e['b'], ids[-1], P[-1], T[-1], R[-1])):
            if len(at[nd]) == 1:                                                    # a free end lies hidden in a wall: a blunt point is enough
                V.append((pt + tt * .5 * rr)[None]); A = np.c_[idr, np.roll(idr, -1), np.full(n, count)]; count += 1; F.append(A if side else A[:, ::-1])
            else: at_node.setdefault(nd, []).append(idr)
    V = np.concatenate(V); flaws = 0
    for nd, rings in at_node.items():
        idx = np.concatenate(rings); who = np.repeat(np.arange(len(rings)), [len(r) for r in rings]); P = V[idx]
        if len(rings) == 2: raise ValueError('a node with two edges')
        H = ConvexHull(P, qhull_options='QJ Pp' if False else 'Qt'); S = H.simplices; n = np.cross(P[S[:, 1]] - P[S[:, 0]], P[S[:, 2]] - P[S[:, 0]]); S = np.where(((n * H.equations[:, :3]).sum(1) < 0)[:, None], S[:, ::-1], S); keep = ~((who[S[:, 0]] == who[S[:, 1]]) & (who[S[:, 1]] == who[S[:, 2]])); 
        if len(set(S.ravel())) < len(idx) or (~keep).sum() != sum(len(r) - 2 for r in rings): flaws += 1; bad.append((nd, 'hull'))
        F.append(idx[S[keep]])
    F = np.concatenate(F)
    if report is not None: report.update(flaws=flaws, bad=bad, narrowed={n: round(x, 2) for n, x in size.items() if x < .99}, trims=float(trim.max()))
    return V, F


def closed(f):
    """every edge is used once in each direction"""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); n = f.max() + 1; a = np.sort(e[:, 0].astype(np.int64) * n + e[:, 1]); b = np.sort(e[:, 1].astype(np.int64) * n + e[:, 0]); return len(a) == len(b) and (a == b).all() and (np.diff(a) > 0).all()
