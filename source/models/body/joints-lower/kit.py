"""Tools of this piece. Millimetres, the body's own frame (+X the body's left, -Y its front, +Z up).

    B('left-femur')           a part of the body as a Solid: exact signed distance (positive outside) and the way out
    pick(...)                 the point of a solid under a pixel of a tools/desk/solid.py picture
    slice_png(...)            a cut through any parts, drawn in lines
    band(...)                 a closed, rounded band laid taut between two attachments and kept clear of what it runs over
    shell, fill, loft         the same for any patch, for an outline, for a row of closed rings
    audit(v, f)               is a shape closed, turned outwards, free of thin triangles and of crossings
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
os.environ.setdefault('NUMBA_CACHE_DIR', f'{HERE}/tmp/numba')
sys.dont_write_bytecode = True
sys.path[:0] = [f'{ROOT}/tools', f'{ROOT}/models/body/nerves']
import numba as nb
import numpy as np
from scipy.spatial import cKDTree
import body_now as now
import geom as G

A = lambda *p: np.array(p, float)
unit = lambda x: np.asarray(x, float) / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))


# ---------------------------------------------------------------- the body
def weld(v, f, size=.01):
    k = np.round(v / size).astype(np.int64); _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True); f = inv.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; return v[first], f


def pieces(n, f):
    """which connected piece each point belongs to"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.vstack([f[:, :2], f[:, 1:]]); return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), directed=False)[1]


def part(name):
    """points (mm) and triangles of a part of the body, 'right-...' as it is"""
    v, f = now.part(name); return weld(v * 1000, f)


def source(key, mirror=False):
    """a shape as the source itself has it, welded and without loose crumbs (in the map it may one day be the one that this piece has cut or bent)"""
    import bp3d
    v, f = bp3d.arrays(key); v, f = weld(v * 1000 * [-1 if mirror else 1, 1, 1], f[:, ::-1] if mirror else f); lab = pieces(len(v), f)[f[:, 0]]; ar = np.bincount(lab, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2)
    f = f[(ar[lab] >= 2) | (ar[lab] >= ar.max() / 100)]; u = np.unique(f); w = np.full(len(v), -1); w[u] = np.arange(len(u)); return v[u], w[f]


@nb.njit(parallel=True, fastmath=True, cache=False)
def _winding(p, a, b, c):
    out = np.zeros(len(p))
    for i in nb.prange(len(p)):
        t = 0.
        for j in range(len(a)):
            ax, ay, az = a[j, 0] - p[i, 0], a[j, 1] - p[i, 1], a[j, 2] - p[i, 2]; bx, by, bz = b[j, 0] - p[i, 0], b[j, 1] - p[i, 1], b[j, 2] - p[i, 2]; cx, cy, cz = c[j, 0] - p[i, 0], c[j, 1] - p[i, 1], c[j, 2] - p[i, 2]
            la, lb, lc = (ax * ax + ay * ay + az * az) ** .5, (bx * bx + by * by + bz * bz) ** .5, (cx * cx + cy * cy + cz * cz) ** .5
            t += np.arctan2(ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx), la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (bx * cx + by * cy + bz * cz) * la + (cx * ax + cy * ay + cz * az) * lb)
        out[i] = t / (2 * np.pi)
    return out


def winding(v, f, p):
    """how often a surface runs round each point: 1 inside, 0 outside, also where it crosses itself"""
    t = v[f]; return _winding(np.ascontiguousarray(p), t[:, 0].copy(), t[:, 1].copy(), t[:, 2].copy())


class Solid:
    """One or more closed shapes: signed distance (positive outside), direction that leads out, first hits of rays. whole=False: an open surface; the side its triangles face is the outside.
    sure=True: which side a point is on is settled by winding (slower), for shapes that cross themselves, near which the nearest triangle may face the wrong way."""
    def __init__(s, v, f, step=1.2, whole=True, sure=False):
        v, f = weld(np.asarray(v, float), np.asarray(f)); ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; f = f[ar > 1e-6]
        lab = pieces(len(v), f)[f[:, 0]]; vol = np.bincount(lab, np.einsum('ij,ij->i', v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))); f = np.where((vol[lab] < 0)[:, None], f[:, ::-1], f) if whole else f
        ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; p, t = G.scatter(v, f, ar, step)
        F = s.F = G.Field.__new__(G.Field); F.names = ['x']; F.load((p, t, v[f], G.pseudo_normals(v, f), np.zeros(len(f), np.int32))); s.v, s.f, s.box, s.sure = v, f, (v.min(0), v.max(0)), sure

    def __call__(s, p, reach=np.inf):
        p = np.asarray(p, float); d, g = s.F(p.reshape(-1, 3), reach)
        if s.sure: t = np.where((winding(s.v, s.f, p.reshape(-1, 3)) > .5) == (d < 0), 1, -1); d, g = d * t, g * t[:, None]
        return d.reshape(p.shape[:-1]), g.reshape(p.shape)

    def hit(s, o, d):
        """how far along d the surface is first met from each point o (nan: never)"""
        o = np.atleast_2d(np.asarray(o, float)); n = G.rays(s.v, s.f, o, np.broadcast_to(unit(d), o.shape))[1]; return np.where(n < 1e8, n, np.nan)

    def onto(s, p, off=0.):
        """the nearest place at a given distance from the surface (below 0: inside)"""
        p = np.asarray(p, float).copy()
        for _ in range(3): d, g = s(p); p = p + g * (off - d)[..., None]
        return p


_kept = {}
def B(name, mirror=False):
    """a part of the body, or several joined; mirror: seen in a mirror (x turned round)"""
    k = (name if isinstance(name, str) else tuple(name), mirror)
    if k not in _kept:
        v, f = part(name); _kept[k] = Solid(v * [-1, 1, 1], f[:, ::-1]) if mirror else Solid(v, f)
    return _kept[k]


def nearest(solids, p, reach=30.):
    """distance to the nearest of several solids, the way away from it, and which it is"""
    p = np.asarray(p, float); q = p.reshape(-1, 3); sd, g, who = np.full(len(q), float(reach)), np.zeros((len(q), 3)), np.full(len(q), -1)
    for k, s in enumerate(solids):
        i = np.flatnonzero(((q > s.box[0] - reach) & (q < s.box[1] + reach)).all(1))
        if len(i): d, h = s.F(q[i], max(reach, 12.)); m = d < sd[i]; sd[i[m]], g[i[m]], who[i[m]] = d[m], h[m], k
    return sd.reshape(p.shape[:-1]), g.reshape(p.shape), who.reshape(p.shape[:-1])


# ---------------------------------------------------------------- looking
def view(az, el):
    """camera axes of tools/desk/solid.py: right, up, towards the camera"""
    a, e = np.radians(az), np.radians(el); d = A(np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)); r = A(np.cos(a), np.sin(a), 0); return r, np.cross(d, r), d


def pick(solid, az, el, at, wide, size, px, py):
    """the point of a solid seen at a pixel of a picture made by tools/desk/solid.py"""
    r, u, d = view(az, el); o = np.asarray(at, float) + r * (px / size - .5) * wide + u * (.5 - py / size) * wide + d * 400
    t = solid.hit(o, -d)[0]; return o - d * t


def cut(v, f, o, n):
    """the lines in which a mesh meets a plane, each running anticlockwise round the shape as seen from the side n points to"""
    s = (v - o) @ n; s = np.where(s == 0, 1e-9, s); t = s[f]; k = (t.min(1) < 0) & (t.max(1) > 0); f, t = f[k], t[k]; out = []
    if not len(f): return np.zeros((0, 2, 3))
    for a, b in ((0, 1), (1, 2), (2, 0)):
        w = t[:, a] / np.where(t[:, a] == t[:, b], 1, t[:, a] - t[:, b]); ok = (t[:, a] > 0) != (t[:, b] > 0); out.append((ok, v[f[:, a]] + (v[f[:, b]] - v[f[:, a]]) * w[:, None]))
    Z, X = np.stack([a[0] for a in out], 1), np.stack([a[1] for a in out], 1); L = X[Z].reshape(-1, 2, 3)
    turn = ((L[:, 1] - L[:, 0]) * np.cross(n, np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]))).sum(1) < 0; L[turn] = L[turn, ::-1]; return L


def slice_png(path, items, o, n, up=(0, 0, 1), wide=80, size=700, marks=()):
    """items: [((v, f), colour), ...]; o: middle of the picture; n: the way one looks from; draws the cut lines, 10 mm ticks and marks"""
    from PIL import Image, ImageDraw
    n = unit(n); up = np.asarray(up, float); up = unit(up - (up @ n) * n); r = np.cross(up, n); im = Image.new('RGB', (size, size), (16, 16, 20)); d = ImageDraw.Draw(im); o = np.asarray(o, float)
    to = lambda p: (size / 2 + ((p - o) @ r) / wide * size, size / 2 - ((p - o) @ up) / wide * size)
    for k in range(-20, 21):
        t = size / 2 + k * 10 / wide * size
        if 0 < t < size: d.line([(t, 0), (t, 6)], (90, 90, 90)); d.line([(0, t), (6, t)], (90, 90, 90))
    for (v, f), c in items:
        for a, b in cut(v, f, o, n): d.line([to(a), to(b)], c, 2)
    for p, c in marks: x, y = to(np.asarray(p, float)); d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=c)
    im.save(path)


def around(p, reach, skip=()):
    """parts of the body near any of some points: [(part, distance)], nearest first"""
    p = np.atleast_2d(p); t = cKDTree(p / 1000); out = {}; lo, hi = p.min(0) / 1000 - reach / 1000, p.max(0) / 1000 + reach / 1000
    for s in now.SHAPES.values():
        if s['part'] in skip: continue
        a, n = s['v']; v = np.asarray(now._V[a:a + n]); v = v[((v > lo) & (v < hi)).all(1)]
        if len(v):
            d = t.query(v)[0].min() * 1000
            if d < reach: out[s['part']] = min(d, out.get(s['part'], 1e9))
    return sorted(out.items(), key=lambda k: k[1])


# ---------------------------------------------------------------- shapes
def curve(p, n=None, t=None):
    """n points (or the points at fractions t of its length) of a smooth curve through some points of any dimension"""
    p = np.asarray(p, float); q = p.reshape(len(p), -1)
    if len(p) == 2: x = lambda u: q[0] + (q[1] - q[0]) * u[:, None]; T = np.r_[0., 1.]
    else:
        from scipy.interpolate import CubicSpline, PchipInterpolator
        T = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(q, axis=0), axis=1), 1e-6) ** .75)]; T /= T[-1]; x = CubicSpline(T, q, bc_type='natural') if len(p) > 2 else None
    u = np.linspace(0, 1, 400); c = x(u); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; t = np.linspace(0, 1, n) if t is None else np.asarray(t, float)
    return x(np.interp(t * L[-1], L, u)).reshape((len(t),) + p.shape[1:])


def grid_faces(P, cuts=(), ring=False):
    """triangles of a grid of points (m, n, 3), each square cut along its flatter diagonal; ring: the last column joins the first.
    cuts: [(column, first row)]: the grid is slit along that column from that row on; gives (points, triangles, index) with the slit's points doubled"""
    m, n = P.shape[:2]; I = np.arange(m * n).reshape(m, n); V = P.reshape(-1, 3); L, R = I.copy(), I.copy()                 # L: index used by the squares left of a column, R: right of it
    for c, r in cuts: k = np.arange(r + 1, m); L[k, c] = len(V) + np.arange(len(k)); V = np.vstack([V, P[k, c]])
    c0 = np.arange(n if ring else n - 1); c1 = (c0 + 1) % n; a, b, d, e = R[:-1][:, c0].ravel(), L[:-1][:, c1].ravel(), R[1:][:, c0].ravel(), L[1:][:, c1].ravel()
    k = np.linalg.norm(V[a] - V[e], axis=1) <= np.linalg.norm(V[b] - V[d], axis=1)
    f = np.vstack([np.where(k[:, None], np.stack([a, d, e], 1), np.stack([a, d, b], 1)), np.where(k[:, None], np.stack([a, e, b], 1), np.stack([b, d, e], 1))]); return V, f


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); N = np.zeros_like(v)
    for k in range(3): np.add.at(N, f[:, k], n)
    return unit(N)


def rims(f):
    """the open edges of a patch, as closed loops of points in the order in which its triangles run"""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); k = e[:, 0].astype(np.int64) << 32 | e[:, 1]; r = e[:, 1].astype(np.int64) << 32 | e[:, 0]; e = e[~np.isin(k, r)]; nx = dict(e.tolist()); assert len(nx) == len(e), 'the patch touches itself in a point'; out = []
    while nx:
        a = next(iter(nx)); L = [a]
        while (b := nx.pop(L[-1])) != a: L.append(b)
        out.append(np.array(L))
    return out


def shell(top, bot, f, bulge=.5, who=False):
    """closed shape between two copies of a patch; its rim is rounded by one row of points (bulge None: left plain). f runs counterclockwise as seen from the top side. who: also which point of the patch each point belongs to"""
    n = len(top); V, F, at = [top, bot], [f, f[:, ::-1] + n], 2 * n; W = np.r_[np.arange(n), np.arange(n), np.concatenate(rims(f))]; mid = (top + bot) / 2; N = normals(mid, f)
    if bulge is None: W = W[:2 * n]
    for L in rims(f):
        if bulge is None: L1 = np.roll(L, -1); F += [np.stack([L1, L, L + n], 1), np.stack([L1, L + n, L1 + n], 1)]; continue
        a, b = np.roll(L, 1), np.roll(L, -1); t = unit(mid[b] - mid[a]); out = unit(np.cross(t, N[L])); r = mid[L] + out * (np.linalg.norm(top[L] - bot[L], axis=1) * bulge)[:, None]
        k = np.arange(len(L)); k1 = (k + 1) % len(L); q = at + k; q1 = at + k1; t0, t1, b0, b1 = L[k], L[k1], L[k] + n, L[k1] + n
        F += [np.stack([t1, t0, q], 1), np.stack([t1, q, q1], 1), np.stack([q1, q, b0], 1), np.stack([q1, b0, b1], 1)]; V.append(r); at += len(L)
    v, f = np.vstack(V), np.vstack(F); f = f if G.volume(v, f) > 0 else f[:, ::-1]; return (v, f, W) if who else (v, f)


def lens(n, edge=.4, p=2.2):
    """places across a band and its relative thickness there: full in the middle, `edge` at the sides"""
    x = np.linspace(-1, 1, n); x = np.sign(x) * (.55 * abs(x) + .45 * np.sin(abs(x) * np.pi / 2)); return x, edge + (1 - edge) * np.maximum(0, 1 - abs(x) ** p) ** (1 / p)


def outward(P, core):
    """which way is out for every point of a sheet (m, n, 3) that is wrapped round a place: its normals, evened out"""
    N = normals(*grid_faces(P)).reshape(P.shape); N = N * np.sign((N * unit(P - core)).sum(-1).mean())
    for _ in range(4): M = np.pad(N, ((1, 1), (1, 1), (0, 0)), mode='edge'); N = unit(M[1:-1, 1:-1] + .5 * (M[:-2, 1:-1] + M[2:, 1:-1] + M[1:-1, :-2] + M[1:-1, 2:]))
    return N


def press(P, walls, half, along=None, most=9., out=None):
    """moves points out of walls = [(solid, room)], the last wall having the last word; half: how far the middle of the sheet must stay off besides the room.
    out: directions; a wall (solid, room, True) is then looked at from outside, so that the sheet cannot slip behind a tendon that runs free"""
    P = P.copy(); half = np.broadcast_to(half, P.shape[:-1])
    for S, room, *over in walls:
        if over and out is not None:                                                                            # also between the rows, where a round tendon could stand out
            w = np.arange(0, 1, .2)[:, None, None]; at = lambda x: (x[:-1] * (1 - w[..., None]) + x[1:] * w[..., None]) if x.ndim > 2 else x[:-1] * (1 - w) + x[1:] * w
            q, o = at(P[None][0]), unit(at(out)); h = 14 - np.nan_to_num(S.hit((q + 14 * o).reshape(-1, 3), -o.reshape(-1, 3)), nan=1e3).reshape(q.shape[:-1]); x = np.clip(h + at(half) + at(np.broadcast_to(room, half.shape)), 0, most) / ((1 - w) ** 2 + w ** 2)
            up = np.zeros(half.shape); up[:-1] = (x * (1 - w)).max(0); up[1:] = np.maximum(up[1:], (x * w).max(0)); P = P + out * up[..., None]
        room = np.broadcast_to(room, P.shape[:-1]); d, g = S(P, float((half + room).max()) + 6.); x = np.clip(half + room - d, 0, most)
        if along is not None: c = (g * along).sum(-1); P = P + along * (x / np.maximum(c, .35) * (c > 0))[..., None]
        else: P = P + g * x[..., None]
    return P


def taut(P, walls, half, hold, turns=220, u=.5, v=.12, bend=12, along=None, ring=False, w=None, out=None):
    """A sheet of fibres P (m, n, 3), fibres along m, drawn tight between its held rows and kept off the walls: like cloth pulled over what lies under it."""
    m, n = P.shape[:2]; free = ~np.broadcast_to(np.asarray(hold).reshape(m, -1), (m, n)); fr = free[..., None]; w = 1. if w is None else w
    for k in range(turns):
        Q = P.copy(); Q[1:-1] += u * w * ((P[:-2] + P[2:]) / 2 - P[1:-1])
        if ring: Q += v * ((np.roll(P, 1, 1) + np.roll(P, -1, 1)) / 2 - P)
        elif n > 2: Q[:, 1:-1] += v * ((P[:, :-2] + P[:, 2:]) / 2 - P[:, 1:-1])
        P = np.where(fr, press(Q, walls, half, along, out=out) if walls else Q, P)
    for k in range(bend):                                                                                      # take out kinks where the sheet lands on something
        D = np.zeros_like(P); D[1:-1] = (P[:-2] + P[2:]) / 2 - P[1:-1]; E = np.zeros_like(P); E[1:-1] = (D[:-2] + D[2:]) / 2 - D[1:-1]; Q = P - .5 * E; P = np.where(fr, Q, P)
        if walls and k % 3 == 2: P = np.where(fr, press(P, walls, half, along, out=out), P)
    return P


LEAD = np.array([0, .45, 1.4, 3.])                                                                             # how far the first rows of a grip lie from its end: the last one in the bone, the next already clear of it


def bow(x): return 1 - np.maximum(0, 1 - abs(x) ** 2.2) ** (1 / 2.2)                                           # the outline of a rounded end: how far it falls back at x across it, both as shares


def narrow(P, C, s, q, x, d, t, corner, far):
    """makes the last rows P of a sheet narrower along the round outline of its end: C, s: its dense fibres and the way along them; q: how far along them the points lie; x: places across; d: mm of each row from the end (far: the end the fibres run to); t: mm over which the end is rounded; corner: how much of the breadth is left at the very end"""
    for r in np.flatnonzero(d < t * (1 - bow(corner))):
        b = np.maximum(0, 1 - (1 - bow(corner) - d[r] / t) ** 2.2) ** (1 / 2.2)
        for j in range(len(x)): o = q[r, j] + (s[-1] - s[-1, j] if far else 0 * s[0]); e = np.stack([[np.interp(o[i], s[:, i], C[:, i, c]) for c in range(3)] for i in range(len(x))]); P[r, j] = [np.interp(b * x[j], x, e[:, c]) for c in range(3)]


def laid(C, x, m, tip, lead, corner=1.):
    """m rows of points along dense fibres C (k, n, 3): the ends are rounded (the outermost fibres stop up to tip mm before the middle ones, but only as far as they still lie on the bone there), next to an end on bone the rows lie at the distances LEAD. Gives points and how far each row is from the two ends.
    corner: how much of the breadth is left at the very end; below 1 the last rows get narrower along the same round outline, so that a corner is turned in several small steps"""
    s = np.vstack([np.zeros(C.shape[1]), np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=2), axis=0)]); at = lambda q: np.stack([np.stack([np.interp(q[:, j], s[:, j], C[:, j, c]) for c in range(3)], 1) for j in range(C.shape[1])], 1); short = bow(corner * x); stop = []
    for z, t, far in ((lead[0], tip[0], False), (lead[1], tip[1], True)):
        q = np.linspace(0, 1, 9)[:, None] * t * short
        if z: on = z[0](at(s[-1] - q if far else q))[0] < (.8 if corner == 1 else 2.5); on[0] = True; q = np.where(np.logical_and.accumulate(on), q, 0); w = q.max(0); h = len(w) // 2; w[:h + 1] = np.minimum.accumulate(w[:h + 1]); w[h:] = np.minimum.accumulate(w[h:][::-1])[::-1]
        else: w = q[-1]
        stop.append(s[-1] - w if far else w)
    s0, s1 = stop; da, db = (LEAD if z else np.array([0, .7, 2.]) for z in lead); w = np.linspace(0, 1, m - len(da) - len(db) + 2)[1:-1, None]; q = np.vstack([s0 + da[:, None], (s0 + da[-1]) * (1 - w) + (s1 - db[-1]) * w, s1 - db[::-1, None]]); P, da, db = at(q), (q - s0).mean(1), (s1 - q).mean(1)
    for d, t, far in ((da, tip[0], False), (db, tip[1], True)): narrow(P, C, s, q, x, d, t, corner, far)
    return P, da, db


def onto(S, p, off, w):
    """the place at a given distance from the surface that is reached without moving along w, the way across a band: else the corners of its end would be drawn out sideways where the bone falls away"""
    p0 = np.asarray(p, float); p, q = p0.copy(), S.onto(p0, off)
    for _ in range(5): d, g = S(p); g = g - (g * w).sum(-1, keepdims=True) * w; c = np.linalg.norm(g, axis=-1, keepdims=True); p += g * np.clip((off - d)[..., None] / np.maximum(c, .35) ** 2, -2, 2)
    way = np.linalg.norm(p - p0, axis=-1); return np.where(((way > 1.5 * np.linalg.norm(q - p0, axis=-1) + .5) | (abs(S(p)[0] - off) > .6))[..., None], q, p)      # where that leads far off or into a ridge: the nearest place


across = lambda P: unit(np.gradient(P, axis=-2))                                                               # for each point of rows of points the way across the band


def seam(top, bot, S, i, T, low, d, least=.5):
    """lays the end row i of a band into the bone S and brings the row next to it steeply up to the surface of the band, so that bone and band meet in a clean line. d: directions of the fibres there, away from the end"""
    j = i + 1 if i == 0 else i - 1; steep = np.clip((d * S(S.onto(bot[j], .5))[1]).sum(-1), 0, 1); w, w1 = across(bot[i]), across(bot[j]); top[i], bot[i] = onto(S, top[i], -.7, w), onto(S, bot[i], -1.1, w)
    top[j] = onto(S, top[j], .85 * np.maximum(T[j] - low, least), w1); bot[j] = onto(S, bot[j], -.5 + .9 * steep ** 2, w1)


def clear(P, N, S, room, ring=False, turns=4, most=None):
    """lifts a grid of points (m, n, 3) along N until the sheet between them, too, is `room` mm off the solid S; most: how far each point may go"""
    P0, m, n = P, len(P), P.shape[1]; k = n if ring else n - 1; j = np.arange(k)
    for _ in range(turns):
        up = np.zeros((m, n))
        for a in (0, .25, .5, .75, 1):
            for b in (0, .33, .67, 1):
                c = [(r, (j + q) % n, w) for r, w1 in ((0, 1 - a), (1, a)) for q, w2 in ((0, 1 - b), (1, b)) if (w := w1 * w2)]; x = np.maximum(0, room - S(sum(P[r:m - 1 + r][:, i] * w for r, i, w in c))[0]) / sum(w ** 2 for *_, w in c)
                for r, i, w in c: up[r:m - 1 + r, i] = np.maximum(up[r:m - 1 + r, i], x * w)
        P = P + N * up[..., None]
        if most is not None: P = P0 + N * np.minimum(((P - P0) * N).sum(-1), most)[..., None]
    return P


def lie(P, T, S, k, low, d, least=.5):
    """lays the rows k of a sheet, d mm from its end, on the bone S, its underside `low` mm in it and at least `least` mm of its thickness T above it; where the fibres come straight at the bone they go into it instead. On the bone they run evenly side by side, whatever small bumps it has"""
    e = d.argmin(); o = np.where(d >= 3.5, d, np.inf).argmin(); st = np.clip((unit(P[o] - P[e]) * S(S.onto(P[e], .5))[1]).sum(-1), 0, 1) ** 2; T[k] = np.maximum(T[k], (low + least) * (1 - ease(st, .5, .9))); w = across(P[k]); off = (1 - st) * (T[k] / 2 - low) + st * (d[k][:, None] - .6)
    i = np.flatnonzero(k); i = i[(i > 0) & (i < len(P) - 1)]; i = i[k[i - 1] & k[i + 1]]
    for _ in range(8 if len(i) else 1):
        P[k] = onto(S, P[k], off, w); g = np.linalg.norm(P[i] - P[i - 1], axis=2, keepdims=True); h = np.linalg.norm(P[i + 1] - P[i], axis=2, keepdims=True); t = unit(P[i + 1] - P[i - 1]); D = (P[i - 1] * h + P[i + 1] * g) / (g + h) - P[i]; P[i] += .6 * (D - (D * t).sum(-1, keepdims=True) * t)
    P[k] = onto(S, P[k], off, w)


def band(rows, m, n, thick, a=None, b=None, walls=(), edge=.4, turns=220, bend=12, v=.12, ends=(.6, .6), rise=5., p=2.2, bulge=.5, core=None, tip=(2.5, 2.5), low=.3, fade=.2, fill=None, corner=1., least=.5):
    """A ligament. rows: lines across it (each two or more points, from one edge to the other), in order along its fibres; the first lies on bone a, the last on bone b: (solid, mm of fibre that lie on it); no bone: it fades out there.
    m by n points; thick: mm along it (number or list); walls: what it runs over: [(solid, room)]; edge: how thin it is at its two edges; ends: how thin it gets towards the ends, over `rise` mm; tip: how much its ends are rounded (mm between the middle and the corners), corner: see laid; low: how deep its underside lies in the bone it grips, least: how far it stands out of that bone at its very ends.
    core: the place it is wrapped round (see press: out). fill: (solid, mm): where its underside is nearer to this bone than that, it is thickened until it meets the bone."""
    x, prof = lens(n, edge, p); R = np.stack([curve(r, t=(x + 1) / 2) for r in rows])
    for S, i in ((a, 0), (b, -1)): R[i] = onto(S[0], R[i], 0., across(R[i])) if S else R[i]
    P, da, db = laid(curve(R, 1200), x, m, tip, (a, b), corner); s = da / (da + db)
    T = np.interp(s, np.linspace(0, 1, len(np.atleast_1d(thick))), np.atleast_1d(thick)) if np.ndim(thick) < 2 else np.interp(s, *np.array(thick)); hold = np.zeros(m, bool)
    for S, d, e in ((a, da, ends[0]), (b, db, ends[1])): T = T * (e + (1 - e) * ease(d, 0, max(S[1], rise))) if S else T * (fade + (1 - fade) * ease(d, 0, rise))
    T = T[:, None] * prof[None]
    for S, d in ((a, da), (b, db)):
        if S:
            k = d <= max(S[1], .5); hold |= k; lie(P, T, S[0], k, low, d, least)
    P = taut(P, walls, T / 2, hold, turns, .5, v, bend, out=None if core is None else outward(P, core)); V, f = grid_faces(P); N = normals(V, f).reshape(P.shape); up = 1 if not (a or b) else np.sign((N[0] * (a or b)[0](P[0 if a else -1])[1]).sum()); top, bot = P + N * up * T[..., None] / 2, P - N * up * T[..., None] / 2
    if fill: d, g = fill[0](bot); bot -= g * (np.maximum(0, d + low) * (1 - ease(d, fill[1] * .6, fill[1])))[..., None]
    if a: seam(top, bot, a[0], 0, T, low, unit(P[2] - P[0]), least)
    if b: seam(top, bot, b[0], m - 1, T, low, unit(P[-3] - P[-1]), least)
    for S in (a, b):
        if S: top[1:-1] = clear(top[1:-1], up * N[1:-1], S[0], .12)                                              # no bone shows through between the points
    return unfold(*shell(top.reshape(-1, 3), bot.reshape(-1, 3), f if up > 0 else f[:, ::-1], bulge))


def loft(R, cap=(.0, .0)):
    """closed shape through rings of points R (m, k, 3), its two ends closed by a middle point (moved out by `cap` mm)"""
    m, k = R.shape[:2]; V, f = grid_faces(R, ring=True); c = R[[0, -1]].mean(1); d = unit(c - np.stack([R[1].mean(0), R[-2].mean(0)])); c = c + d * np.array(cap)[:, None]; j = np.arange(k); j1 = (j + 1) % k; q = m * k
    f = np.vstack([f, np.stack([np.full(k, q), j, j1], 1), np.stack([np.full(k, q + 1), q - k + j1, q - k + j], 1)]); V = np.vstack([V, c]); return (V, f) if G.volume(V, f) > 0 else (V, f[:, ::-1])


def cord(line, a, b, wide, thick, fan=(10., 10.), k=16, step=3., most=.8, p=2.2, lip=.5, walls=(), full=False):
    """A strong cord between two marks on bone. a, b: (solid, middle, long direction, half length, half breadth) of the marks; line: places its middle line passes between them;
    wide, thick: half-widths of its oval section along the way, [(share of the way, mm), ...], wide along the long directions of the marks. In the middle it is an even tube; over the last `fan` mm each fibre leaves the tube and runs in an easy curve to its own place on the mark.
    The end rings lie .8 mm inside the bone, the next ones up to `lip` mm above it, so that the seam is as smooth as the mark; nowhere does the cord lie deeper in its two bones than `most`."""
    ph = np.arange(k) * 2 * np.pi / k; co, si = (np.sign(z) * abs(z) ** (2 / p) for z in (np.cos(ph), np.sin(ph))); marks = []
    for S, c, M, x, y in (a, b): c = S.onto(A(*c)[None], 0.)[0]; q = c + np.array([(i, j, l) for i in (-3, 0, 3) for j in (-3, 0, 3) for l in (-3, 0, 3)]); N = unit(S(S.onto(q, .5))[1].mean(0)); M = unit(A(*M) - (A(*M) @ N) * N); marks.append((S, c, M, N, x, y))
    c0 = curve(np.vstack([marks[0][1], *[A(*q) for q in line], marks[1][1]]), 400); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c0, axis=0), axis=1))]; s = np.linspace(fan[0], L[-1] - fan[1], max(2, int(round((L[-1] - sum(fan)) / step)) + 1)); u = s / L[-1]
    c = np.stack([np.interp(s, L, c0[:, i]) for i in range(3)], 1); D = unit(np.stack([np.interp(s, L, np.gradient(c0[:, i])) for i in range(3)], 1)); way = marks[0][2] * (1 - ease(u, .1, .9))[:, None] + marks[1][2] * ease(u, .1, .9)[:, None]; W = unit(way - (way * D).sum(1, keepdims=True) * D); H = np.cross(D, W)
    X, Y = (np.interp(u, *np.array(q, float).T) for q in (wide, thick)); tube = c[:, None] + W[:, None] * (co * X[:, None])[..., None] + H[:, None] * (si * Y[:, None])[..., None]; parts_ = []
    for (S, q, M, N, x, y), T, d, h in ((marks[0], tube[0], D[0], H[0]), (marks[1], tube[-1], -D[-1], H[-1])):
        B_ = np.cross(N, M); ax = np.cross(d, N); turned = h * (d @ N) + np.cross(ax, h) + ax * (ax @ h) / (1 + d @ N); B_ = B_ * np.sign(B_ @ turned); r = M * (co * x)[:, None] + B_ * (si * y)[:, None]; foot = q + r; go = unit(d - (d @ N) * N); lean = .5 - .5 * (unit(r) @ go); h = lip * lean       # lean: 1 where the cord comes down on the bone from above, 0 under it
        r0, r1 = S.onto(foot, -.8), S.onto(foot - r * .03 * lean[:, None] + go * (.5 * (1 - lean))[:, None], 0.) ; r1 = S.onto(r1, 0.) + S(S.onto(r1, .5))[1] * h[:, None]; z = np.array([.14, .32, .54, .78])[:, None, None]; len_ = np.linalg.norm(T - r1, axis=1)[:, None]; t0 = (T - r1); t1 = d * len_
        R = (2 * z ** 3 - 3 * z ** 2 + 1) * r1 + (z ** 3 - 2 * z ** 2 + z) * t0 + (3 * z ** 2 - 2 * z ** 3) * T + (z ** 3 - z ** 2) * t1; parts_.append(np.concatenate([r0[None], r1[None], R]))
    P = np.concatenate([parts_[0], tube, parts_[1][::-1]])
    for S, *_ in marks: e, g = S(P[2:-2]); P[2:-2] += g * np.maximum(0, -most - e)[..., None]
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P.mean(1), axis=0), axis=1))]; apart = [far, far[-1] - far]
    for S, room in walls:                                                                                       # a bone that carries a mark may be touched near this mark only
        for _ in range(3): w = np.min([np.ones(len(P))] + [ease(apart[i], 9, 18) for i in (0, 1) if marks[i][0] is S], axis=0)[2:-2, None]; e, g = S(P[2:-2]); P[2:-2] += g * np.maximum(0, room * w - most * (1 - w) - e)[..., None]
    v, f = unfold(*loft(P)); return (v, f, c0, P) if full else (v, f)


def fill(outline, step, frame=None, relax=30):
    """Even triangles inside a closed line in space: points (the outline first), triangles, and where each point lies in the plane that fits the line. Inner points start on the smooth surface spanned by the line."""
    from scipy.spatial import Delaunay
    o = np.asarray(outline, float); c = o.mean(0); U = np.linalg.svd(o - c, full_matrices=False)[2] if frame is None else frame; q = (o - c) @ U[:2].T; n = len(q)
    if (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum() < 0: o, q = o[::-1], q[::-1]
    lo, hi = q.min(0), q.max(0); X, Y = np.meshgrid(np.arange(lo[0], hi[0] + step, step), np.arange(lo[1], hi[1] + step, step * .866)); X[1::2] += step / 2; g = np.stack([X.ravel(), Y.ravel()], 1)
    def within(p): a, b = q, np.roll(q, -1, 0); k = ((a[:, 1] > p[:, 1:]) != (b[:, 1] > p[:, 1:])) & (p[:, :1] < (b[:, 0] - a[:, 0]) * (p[:, 1:] - a[:, 1]) / np.where(b[:, 1] == a[:, 1], 1e-12, b[:, 1] - a[:, 1]) + a[:, 0]); return k.sum(1) % 2 == 1
    fine = np.vstack([q + (np.roll(q, -1, 0) - q) * w for w in (0, .25, .5, .75)]); g = g[within(g)]; g = g[cKDTree(fine).query(g)[0] > step * .55]; p = np.vstack([q, g])
    def tri(p): f = Delaunay(p).simplices; f = f[within(p[f].mean(1))]; a = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]) if False else (p[f[:, 1], 0] - p[f[:, 0], 0]) * (p[f[:, 2], 1] - p[f[:, 0], 1]) - (p[f[:, 1], 1] - p[f[:, 0], 1]) * (p[f[:, 2], 0] - p[f[:, 0], 0]); f = np.where((a < 0)[:, None], f[:, ::-1], f); return f[abs(a) > 1e-6]
    from scipy.sparse import coo_matrix
    def mean(f, x): e = np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]); i, j = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]; W = coo_matrix((np.ones(len(i)), (i, j)), (len(x),) * 2).tocsr(); W.data[:] = 1; return (W @ x) / np.maximum(np.asarray(W.sum(1)), 1)
    for _ in range(relax): f = tri(p); m = mean(f, p); p[n:] += .6 * (m[n:] - p[n:])
    f = tri(p); z = np.r_[(o - c) @ U[2], np.zeros(len(p) - n)]
    for _ in range(600): m = mean(f, z[:, None])[:, 0]; z[n:] = m[n:]
    V = c + p @ U[:2] + z[:, None] * U[2]; return V, f, p


# ---------------------------------------------------------------- checks


@nb.njit(cache=True)
def _seg_tri(p, q, a, b, c):
    """does the open segment pq pass through the inside of the triangle abc"""
    n = np.cross(b - a, c - a); d0 = ((p - a) * n).sum(); d1 = ((q - a) * n).sum()
    if d0 * d1 >= 0: return False
    x = p + (q - p) * (d0 / (d0 - d1)); s1 = (np.cross(b - a, x - a) * n).sum(); s2 = (np.cross(c - b, x - b) * n).sum(); s3 = (np.cross(a - c, x - c) * n).sum(); e = 1e-9 * (n * n).sum()
    return s1 > e and s2 > e and s3 > e


@nb.njit(cache=True)
def _crossings(T, F, same):
    """pairs of triangles that cut through each other (T sorted by smallest x); same: leave out pairs that share a point"""
    n = len(T); out = []; lo = np.empty((n, 3)); hi = np.empty((n, 3))
    for i in range(n):
        for k in range(3): lo[i, k] = min(T[i, 0, k], T[i, 1, k], T[i, 2, k]); hi[i, k] = max(T[i, 0, k], T[i, 1, k], T[i, 2, k])
    for i in range(n):
        for j in range(i + 1, n):
            if lo[j, 0] > hi[i, 0]: break
            if lo[j, 1] > hi[i, 1] or hi[j, 1] < lo[i, 1] or lo[j, 2] > hi[i, 2] or hi[j, 2] < lo[i, 2]: continue
            if same:
                s = False
                for a in range(3):
                    for b in range(3): s = s or F[i, a] == F[j, b]
                if s: continue
            for k in range(3):
                if _seg_tri(T[i, k], T[i, (k + 1) % 3], T[j, 0], T[j, 1], T[j, 2]) or _seg_tri(T[j, k], T[j, (k + 1) % 3], T[i, 0], T[i, 1], T[i, 2]): out.append((i, j)); break
    return out


def crossings(v, f):
    t = v[f]; o = np.argsort(t[:, :, 0].min(1)); return [(int(o[i]), int(o[j])) for i, j in _crossings(np.ascontiguousarray(t[o]), np.ascontiguousarray(f[o].astype(np.int64)), True)]


def audit(v, f):
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); _, c = np.unique(e, axis=0, return_counts=True); d = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]); _, dc = np.unique(d, axis=0, return_counts=True)
    t = v[f]; ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2; L = np.linalg.norm(t - np.roll(t, 1, 1), axis=2); q = 4 * 3 ** .5 * ar / (L ** 2).sum(1); lab = pieces(len(v), f)[f[:, 0]]
    vol = np.bincount(lab, np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2]))) / 6; used = np.unique(lab)
    return dict(points=len(v), triangles=len(f), pieces=len(used), closed=bool((c == 2).all()), one_way=bool((dc == 1).all()), outward=bool((vol[used] > 0).all()), volume_mm3=round(float(vol.sum()), 1), smallest_mm2=round(float(ar.min()), 4), worst_shape=round(float(q.min()), 3), thin_share=round(float((q < .2).mean()), 3), crossings=len(crossings(v, f)))


def ears(q):
    """triangles inside a closed line in the plane (k, 2), none of them outside it"""
    q = np.asarray(q, float); i = list(range(len(q))); x = lambda a, b, c: (q[b, 0] - q[a, 0]) * (q[c, 1] - q[a, 1]) - (q[b, 1] - q[a, 1]) * (q[c, 0] - q[a, 0]); out = []; way = sum(q[k - 1, 0] * q[k, 1] - q[k, 0] * q[k - 1, 1] for k in range(len(q))) > 0; i = i if way else i[::-1]
    while len(i) > 3:
        best = None
        for k in range(len(i)):
            a, b, c = i[k - 1], i[k], i[(k + 1) % len(i)]; z = x(a, b, c)
            if z <= 1e-9: continue
            r = np.array([j for j in i if j not in (a, b, c)]); inn = (x(a, b, r) >= 0) & (x(b, c, r) >= 0) & (x(c, a, r) >= 0) if len(r) else np.zeros(1, bool)
            if inn.any(): continue
            L = sum(((q[m] - q[n]) ** 2).sum() for m, n in ((a, b), (b, c), (c, a))); s = z / L
            if best is None or s > best[0]: best = s, k, (a, b, c)
        if best is None: k = min(range(len(i)), key=lambda k: abs(x(i[k - 1], i[k], i[(k + 1) % len(i)]))); best = 0, k, (i[k - 1], i[k], i[(k + 1) % len(i)])
        out.append(best[2]); i.pop(best[1])
    f = np.array(out + [tuple(i)]); return f if way else f[:, ::-1]


def saw(v, f, o, n):
    """cuts a closed shape with a plane, keeps the side to which n points, and closes the cut. Gives points, triangles and which points lie on the cut."""
    n = unit(n); s = (v - o) @ n; on = abs(s) < .3; v = v - np.where(on, s, 0)[:, None] * n; s = np.where(on, 0, s); keep = s >= 0; F = [f[keep[f].all(1)]]; V = [v]; new = {}; at = len(v)   # points that nearly lie on the plane are moved onto it
    def mid(a, b):
        if on[a] or on[b]: return a if on[a] else b
        nonlocal at; k = (min(a, b), max(a, b))
        if k not in new: V.append((v[a] + (v[b] - v[a]) * (s[a] / (s[a] - s[b])))[None]); new[k] = at; at += 1
        return new[k]
    for t in f[keep[f].any(1) & ~keep[f].all(1)]:
        while not (keep[t[0]] and not keep[t[2]]): t = np.roll(t, 1)                                         # first corner kept, last one not
        a, b, c = t
        if keep[b]: p, q = mid(b, c), mid(c, a); F.append(np.array([[a, b, p], [a, p, q]]))
        else: F.append(np.array([[a, mid(a, b), mid(c, a)]]))
    V, F = np.vstack(V), np.vstack(F); F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]; x = np.linalg.svd(np.eye(3) - np.outer(n, n))[0][:, :2]
    for L in rims(F): t = ears(V[L] @ x); t = L[t]; e = set(map(tuple, np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).tolist())); t = t if (int(t[0][1]), int(t[0][0])) in e or not any((int(a), int(b)) in e for q in t for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[0]))) else t[:, ::-1]; F = np.vstack([F, t])
    used = np.unique(F); w = np.full(len(V), -1); w[used] = np.arange(len(used)); return V[used], w[F], (used >= len(v)) | np.r_[on, np.zeros(len(V) - len(v), bool)][used]


def finer(v, f, where, most):
    """splits every edge longer than `most` among the points for which `where` is true; the surface itself stays as it is"""
    f = [tuple(t) for t in f.tolist()]; V = [tuple(p) for p in v.tolist()]; w = list(map(bool, where))
    while True:
        d = lambda a, b: sum((x - y) ** 2 for x, y in zip(V[a], V[b])); own = {}
        for i, t in enumerate(f):
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])): own.setdefault((min(a, b), max(a, b)), []).append(i)
        long = sorted(((d(a, b), a, b) for a, b in own if w[a] and w[b] and d(a, b) > most ** 2), reverse=True)
        if not long: return np.array(V), np.array(f)
        used, gone, new = set(), set(), []
        for _, a, b in long:
            T = own[(a, b)]
            if any(i in used for i in T): continue
            m = len(V); V.append(tuple((x + y) / 2 for x, y in zip(V[a], V[b]))); w.append(True); used.update(T); gone.update(T)
            for i in T: t = f[i]; new += [tuple(m if x == b else x for x in t), tuple(m if x == a else x for x in t)]
        f = [t for i, t in enumerate(f) if i not in gone] + new


def links(n, f):
    """for every point the mean of its neighbours: a matrix"""
    from scipy.sparse import coo_matrix, diags
    e = np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]); e = np.vstack([e, e[:, ::-1]]); W = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)).tocsr(); W.data[:] = 1; return diags(1 / np.maximum(np.asarray(W.sum(1)).ravel(), 1)) @ W


def unfold(v, f, turns=60):
    """evens out the few points round the places where a shape crosses itself, until it no longer does"""
    v = v.copy(); W = links(len(v), f)
    for _ in range(turns):
        c = crossings(v, f)
        if not c: break
        k = np.zeros(len(v), bool); k[f[np.unique(np.array(c))]] = True; near = np.asarray(W @ k.astype(float)) > 0; m = W @ v; v[near] += .3 * (m - v)[near]; v[k] += .3 * (m - v)[k]
    return v, f


def join(*ms):
    V, F, at = [], [], 0
    for v, f in ms: V.append(v); F.append(f + at); at += len(v)
    return np.vstack(V), np.vstack(F)


def section(v, f, o, n):
    """area, longest and shortest width of the cut of a closed shape with a plane"""
    s = cut(v, f, np.asarray(o, float), unit(n)); p = s.reshape(-1, 3); c = p.mean(0); n = unit(n); x = np.cross(s[:, 0] - c, s[:, 1] - c) @ n; q = np.linalg.svd(p - c, full_matrices=False)[2]; w = np.ptp((p - c) @ q[:2].T, axis=0); return abs(x.sum()) / 2, w[0], w[1]


def tapes(v, f, step=1.):
    """points spread evenly over a surface"""
    ar = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2; return G.scatter(v, f, ar, step)[0]
