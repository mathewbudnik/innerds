"""How a nerve is given its branches on a surface (the skin, or an organ).
The surface is strewn with ends to be reached, evenly, as far apart as the table asks. Then the end that lies farthest from every nerve so far
is reached first, and so on until none is left uncovered: the long branches come first, the short ones fill in between them. Each branch leaves
the place on the net from which it can go on forward at an acute angle, and bends over to its end."""
import numba as nb
import numpy as np
from scipy.spatial import cKDTree

unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


@nb.njit(cache=True)
def _strew(p, r, cell):
    """keep points in the order given, each at least r away from those kept before (a grid of cells holds what has been kept)"""
    lo = np.array([p[:, 0].min(), p[:, 1].min(), p[:, 2].min()]); d = np.array([int((p[:, k].max() - lo[k]) / cell) + 1 for k in range(3)]); head = np.full(d[0] * d[1] * d[2], -1); nxt = np.full(len(p), -1); keep = np.zeros(len(p), np.bool_)
    for i in range(len(p)):
        a, b, c = int((p[i, 0] - lo[0]) / cell), int((p[i, 1] - lo[1]) / cell), int((p[i, 2] - lo[2]) / cell); m = int(r[i] / cell) + 1; ok = True
        for x in range(max(0, a - m), min(d[0], a + m + 1)):
            for y in range(max(0, b - m), min(d[1], b + m + 1)):
                for z in range(max(0, c - m), min(d[2], c + m + 1)):
                    j = head[(x * d[1] + y) * d[2] + z]
                    while j >= 0 and ok:
                        if (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 + (p[i, 2] - p[j, 2]) ** 2 < r[i] * r[i]: ok = False
                        j = nxt[j]
                    if not ok: break
                if not ok: break
            if not ok: break
        if ok: keep[i] = True; k = (a * d[1] + b) * d[2] + c; nxt[i] = head[k]; head[k] = i
    return keep


def strew(rng, p, weight, spacing):
    """which of the points p to use as ends: evenly spread, `spacing` apart, whatever the density of p (weight: the area each stands for)"""
    m = min(len(p), int(40 * (weight / spacing ** 2).sum()) + 200); i = rng.choice(len(p), m, replace=False, p=weight / weight.sum()); return i[_strew(p[i], .86 * spacing[i], float(max(np.median(spacing), 3.)))]


@nb.njit(cache=True, parallel=True)
def _near(q, zone, new, zones, d):
    for i in nb.prange(len(q)):
        for j in range(len(new)):
            if zones[j] == zone[i]:
                e = (q[i, 0] - new[j, 0]) ** 2 + (q[i, 1] - new[j, 1]) ** 2 + (q[i, 2] - new[j, 2]) ** 2
                if e < d[i]: d[i] = e


@nb.njit(cache=True, parallel=True)
def _cost(a, na, zone, p, n, t, zones, busy, fork, bend, out, g, most):
    for i in nb.prange(len(p)):
        if zones[i] != zone: out[i] = 1e9; continue
        x, y, z = a[0] - p[i, 0], a[1] - p[i, 1], a[2] - p[i, 2]; d = np.sqrt(x * x + y * y + z * z) + 1e-6; c = (x * t[i, 0] + y * t[i, 1] + z * t[i, 2]) / d; s = na[0] * n[i, 0] + na[1] * n[i, 1] + na[2] * n[i, 2]
        out[i] = d * (1 + fork * (1 - c)) * (1 + bend * (1 - s)) + busy[i]
        w = (x * g[i, 0] + y * g[i, 1] + z * g[i, 2]) / d
        if w < most: out[i] *= 1 + 30 * min(1., (most - w) / .3)                                    # a branch that would turn back on the nerve it came from


class Net:
    """threads as one long list of points. p lies on the surface that is being served; true is where the point really runs, if that is known already
    (on the middle line of a nerve, on a course through the depth), else empty. up[i] is the point before i, towards the nerve. kind: TUBE for the
    nerves that are there already (they are not drawn again), DRAWN for what the net adds. zone: whose ends it may serve, -1 for nobody's. big: what an
    end counts when the thickness of its stem is reckoned. go: which way the nerve or course ran from which the branch set out (nothing where a nerve comes to the skin: there it parts to all sides). rad: how wide a branch may be where it leaves a nerve that is there already. tag: what a line is for (a row of table.json)."""
    TUBE, DRAWN = 0, 1
    def __init__(s, seed=7):
        s.rng = np.random.default_rng(seed); s.n = 0; s.cap = 0; s.p = s.nor = s.t = s.true = s.go = np.zeros((0, 3)); s.up = s.zone = s.part = s.line = s.kind = np.zeros(0, int); s.busy = s.big = s.rad = np.zeros(0); s.lines = 0; s.ids = []; s.tag = ''; s.tags = []

    def _room(s, m):
        if s.n + m <= s.cap: return
        c = max(2 * s.cap, s.n + m, 20000)
        for k in ('p', 'nor', 't', 'true', 'go', 'up', 'zone', 'part', 'line', 'kind', 'busy', 'big', 'rad'): a = getattr(s, k); b = np.zeros((c, *a.shape[1:]), a.dtype); b[:s.n] = a[:s.n]; setattr(s, k, b)
        s.cap = c

    def nerve(s, pid):
        if pid not in s.ids: s.ids.append(pid)
        return s.ids.index(pid)

    def lay(s, p, nor, up, zone, part, true=None, t=None, kind=1, rad=0.):
        """a new line of points p (on the surface, with its normals); its first point hangs on point `up`, or on nothing (-1)"""
        m = len(p); s._room(m); i = np.arange(s.n, s.n + m); s.p[i] = p; s.nor[i] = nor; q = np.vstack([s.p[up], p]) if up >= 0 else p
        s.t[i] = t if t is not None else unit(np.gradient(q, axis=0))[-m:] if len(q) > 1 else 0; s.go[i] = s.t[i]; s.up[i] = np.r_[up, i[:-1]]; s.zone[i] = zone; s.part[i] = part; s.line[i] = s.lines; s.kind[i] = kind; s.busy[i] = 0; s.big[i] = 1; s.rad[i] = rad; s.true[i] = np.nan if true is None else true; s.lines += 1; s.tags.append(s.tag); s.n += m; return i

    # ------------------------------------------------------------ growing
    def grow(s, S, ends, zone, reach, fork=5.0, bend=1.2, step=3.0, swing=.045, skip=.5, rooms=None, spare=10.):
        """reach the points `ends` of the surface S (indices), each from the lines of its own zone. reach: the wanted spacing at each end"""
        q, nq = S.v[ends], S.n[ends]; d = np.full(len(q), 1e12); _near(q, zone, s.p[:s.n], s.zone[:s.n], d); out = np.empty(0); open_ = np.ones(len(q), bool); lost = []
        while True:
            e = np.sqrt(d); w = np.where(open_, e / reach ** .5, -1); k = int(w.argmax())
            if w[k] <= 0: break
            open_[k] = False
            if e[k] < skip * reach[k]: continue
            if e[k] > 1e5: lost.append(k); continue
            if len(out) < s.n: out = np.empty(s.cap)
            o = out[:s.n]; _cost(q[k], nq[k], zone[k], s.p[:s.n], s.nor[:s.n], s.t[:s.n], s.zone[:s.n], s.busy[:s.n], fork, bend, o, s.go[:s.n], -.1); c = np.argpartition(o, min(220, s.n - 1))[:220]; c = c[np.argsort(o[c])]; done = False; tried = []
            for i in c:
                if o[i] > 1e8 or len(tried) > 7: break
                if any(np.linalg.norm(s.p[i] - x) < 7 for x in tried): continue
                P, N = s.bough(S, i, q[k], nq[k], step, swing, reach[k])
                if P is None or (rooms is not None and (rooms[zone[k]].query(P, distance_upper_bound=spare)[0] > spare).mean() > .12): tried.append(s.p[i].copy()); continue
                j = s.lay(P, N, i, zone[k], s.part[i]); e = unit(q[k] - s.p[i]); s.go[j] = s.go[i] if s.go[i].any() and e @ s.go[i] > -.1 else e; _near(q, zone, P, s.zone[j], d); s.crowd(i, .55 * reach[k]); done = True; break
            if not done: lost.append(k)
        return lost

    def crowd(s, i, room):
        """the places next to a fork are the last to fork again"""
        w = np.linalg.norm(s.p[:s.n] - s.p[i], axis=1); m = w < room; s.busy[:s.n][m] += (room - w[m]) * .9

    def bough(s, S, i, a, na, step, swing, reach):
        """a branch from point i to the place a: it leaves close to the course of its nerve and bends over; None if there is no way over the surface"""
        p, t, d = s.p[i], s.t[i], np.linalg.norm(a - s.p[i])
        if d < 1e-6: return None, None
        e = (a - p) / d; u0 = unit(e + 1.1 * t) if t @ e > -.5 else unit(e + .4 * t); u1 = unit(e + .5 * (e - u0)); m = max(2, int(np.ceil(d / step))); x = np.linspace(0, 1, m + 1)[1:, None]
        P = (2 * x ** 3 - 3 * x ** 2 + 1) * p + (x ** 3 - 2 * x ** 2 + x) * d * u0 + (3 * x ** 2 - 2 * x ** 3) * a + (x ** 3 - x ** 2) * d * u1; y = x[:, 0]
        if d > 2.2 * reach * .5: f, g = s.rng.uniform(.8, 1.9), s.rng.uniform(0, 2 * np.pi); P = P + (swing * d ** .8 * 1.5 * s.rng.uniform(.4, 1) * np.sin(np.pi * y) * np.sin(2 * np.pi * f * y + g))[:, None] * unit(np.cross(na + s.nor[i], e))
        Q, N = S.onto(P); g = np.linalg.norm(np.diff(np.vstack([p, Q]), axis=0), axis=1); l = g.sum()
        if l > 1.7 * d + 4 or g.max() > 4 * step or S.off(Q) or np.linalg.norm(Q[-1] - a) > 4 or (N[1:] * N[:-1]).sum(1).min(initial=1) < .1: return None, None
        for _ in range(3): Q[:-1] = (np.vstack([p, Q[:-2]]) + 2 * Q[:-1] + Q[1:]) / 4 if len(Q) > 1 else Q[:-1]
        Q, N = S.onto(Q); q = np.vstack([p, Q]); o = unit(np.diff(q, axis=0)); air = ((o * np.vstack([s.nor[i], N[:-1]])).sum(1) > .5) & ((o * N).sum(1) < -.5)      # a step from one face to another that looks at it, as between two fingers
        c = np.vstack([Q, (q[1:] + q[:-1]) / 2]); k = S.tree.query(c)[1]; return (None, None) if air.any() or ((c - S.v[k]) * S.n[k]).sum(1).max() > 1.3 else (Q, N)


class Surface:
    def __init__(s, v, n, mesh=5.): s.v, s.n, s.mesh = v, n, np.broadcast_to(mesh, len(v)); s.tree = cKDTree(v)              # mesh: a place farther than this from the nearest point is off the surface
    def off(s, q): d, i = s.tree.query(q); return (d > s.mesh[i]).any()
    def onto(s, q):
        """the nearest places on the surface, with its normals, evened out over a few points"""
        d, i = s.tree.query(q, 6); w = 1 / (d + .6); w /= w.sum(1, keepdims=True); n = unit((s.n[i] * w[..., None]).sum(1)); c = (s.v[i] * w[..., None]).sum(1); return q - ((q - c) * n).sum(1, keepdims=True) * n, n
