# Four shut valves on the template's own rings, and their cords. Lengths in mm until a mesh is written.
from tl import *

class Frame:
    """a ring's own axes: a along the flow, e and f across it"""
    def __init__(s, c, ax):
        s.c = np.array(c, float); s.a = np.array(ax, float); s.a /= np.linalg.norm(s.a)
        s.e = np.cross(s.a, [0, 0, 1.0]); s.e /= np.linalg.norm(s.e); s.f = np.cross(s.a, s.e)
    def pt(s, r, ph, h):
        r, ph, h = np.broadcast_arrays(np.asarray(r, float), np.asarray(ph, float), np.asarray(h, float))
        return s.c + (r * np.cos(ph))[..., None] * s.e + (r * np.sin(ph))[..., None] * s.f + h[..., None] * s.a
    def flat(s, xy, h): xy = np.asarray(xy, float); return s.c + xy[..., [0]] * s.e + xy[..., [1]] * s.f + np.asarray(h, float)[..., None] * s.a
    def loc(s, p): q = np.asarray(p, float) - s.c; x, y = q @ s.e, q @ s.f; return np.hypot(x, y), np.arctan2(y, x), q @ s.a

def ring_from(v, fr, order=3, bins=36, rim=1.5):
    """smooth closed curve through the most upstream points of the valve's outer rim: angle -> radius, height"""
    r, ph, h = fr.loc(v); A = []; R = []; H = []
    for k in range(bins):
        m = np.abs((ph - (-math.pi + 2 * math.pi * (k + .5) / bins) + math.pi) % (2 * math.pi) - math.pi) < math.pi / bins * 1.5
        if not m.any(): continue
        o = r[m] > r[m].max() - rim; A.append(-math.pi + 2 * math.pi * (k + .5) / bins); R.append(r[m][o].max()); H.append(h[m][o].min())
    A = np.array(A); M = np.stack([np.ones_like(A)] + [f(j * A) for j in range(1, order + 1) for f in (np.cos, np.sin)], 1)
    cr = np.linalg.lstsq(M, np.array(R), rcond=None)[0]; ch = np.linalg.lstsq(M, np.array(H), rcond=None)[0]
    def ev(p):
        p = np.asarray(p, float); N = np.stack([np.ones_like(p)] + [f(j * p) for j in range(1, order + 1) for f in (np.cos, np.sin)], -1); return N @ cr, N @ ch
    return ev

def sheet(name, P, thick, mat=None):
    """a grid of points (ns, nt, 3) with a thickness at each -> a closed thin body with a rounded edge"""
    ns, nt = P.shape[:2]; n = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)); l = np.linalg.norm(n, axis=2)[..., None]; n = n / np.maximum(l, 1e-6)
    for i in (0, -1):                                                       # where the grid runs together in a corner the normal comes from the neighbours
        bad = l[i, :, 0] < 1e-4; n[i, bad] = n[1 if i == 0 else -2, bad]
    a = P + n * thick[..., None] / 2; b = P - n * thick[..., None] / 2; V = np.concatenate([a.reshape(-1, 3), b.reshape(-1, 3)]); F = []; o = ns * nt; ix = lambda i, j: i * nt + j
    for i in range(ns - 1):
        for j in range(nt - 1): F.append((ix(i, j), ix(i + 1, j), ix(i + 1, j + 1), ix(i, j + 1))); F.append((o + ix(i, j), o + ix(i, j + 1), o + ix(i + 1, j + 1), o + ix(i + 1, j)))
    for i in range(ns - 1):
        for j in (0, nt - 1): q = (ix(i, j), ix(i + 1, j), o + ix(i + 1, j), o + ix(i, j)); F.append(q if j else q[::-1])
    for j in range(nt - 1):
        for i in (0, ns - 1): q = (ix(i, j), ix(i, j + 1), o + ix(i, j + 1), o + ix(i, j)); F.append(q if not i else q[::-1])
    ob = newob(name, V * MM, F, mat); bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-5); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data); bm.free(); smooth(ob); return ob

def bez(A, B, C, D, t): t = t[None, :, None]; A, B, C, D = [x[:, None, :] for x in (A, B, C, D)]; return (1 - t) ** 3 * A + 3 * (1 - t) ** 2 * t * B + 3 * (1 - t) * t * t * C + t ** 3 * D
def step(x, a, b): u = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)

def pockets(name, fr, R, h0, hc, corners, mat, band=2.6, belly=2.4, dip=2.2, thick=0.7, nod=0.9, bend=(0.07, -0.05, 0.06), hub=(0.5, -0.3), ns=37, bulge=0.05):
    """three pockets hung in a round tube, filled from above: lowest points at height h0, corners at hc. The closing lines are shared, so neighbours meet."""
    hub = np.array(hub, float); own = 0.5 * thick; out = []; s = np.linspace(0, 1, ns); w = np.abs(2 * s - 1); tb = np.linspace(0, 1, 11); tl_ = np.linspace(0, 1, 5)[1:]
    def arm(j, u):
        c = np.array([math.cos(corners[j]), math.sin(corners[j])]) * R; d = c - hub; side = np.array([-d[1], d[0]]); return hub + u[:, None] * d + (bend[j] * np.sin(math.pi * u))[:, None] * side
    for k in range(3):
        a, b = corners[k], corners[k] + (corners[(k + 1) % 3] - corners[k]) % (2 * math.pi); mid = (a + b) / 2; to = np.array([math.cos(mid), math.sin(mid)]); half = s < .5
        ph = a + (b - a) * s; A = fr.pt(R * (1 + bulge * (1 - w ** 2)), ph, h0 + (hc - h0) * w ** 2.1)
        xy = np.where(half[:, None], arm(k, w), arm((k + 1) % 3, w)); turn = np.exp(-(w / .16) ** 2)[:, None]
        xy = xy + to * (own * 1.02 * (1 - w ** 8))[:, None] + to * 0.55 * turn                                                # each keeps half its thickness on its own side; the tip is rounded, not a point
        hk = hc - dip * (1 - w ** 1.5) - 0.18 * np.sin(5 * math.pi * s + k) * (1 - w ** 6)
        K = fr.flat(xy, hk); low = fr.flat(xy + to * 0.35 * (1 - w ** 4)[:, None], hk - band * (1 - w ** 3))
        gap = np.linalg.norm(A - low, axis=1); inw = low - A; inw -= np.outer(inw @ fr.a, fr.a)
        c1 = A + inw * 0.30 - np.outer(belly * (0.55 + 0.05 * gap) * (1 - w ** 2.5), fr.a); c2 = low - inw * 0.16 - np.outer((belly * 0.55 + 0.20 * gap) * (1 - w ** 2.5), fr.a)
        B = bez(A, c1, c2, low, tb); L = low[:, None] + (K - low)[:, None] * tl_[None, :, None]; P = np.concatenate([B, L], 1); t = np.r_[tb * 0.72, 0.72 + 0.28 * tl_]
        knot = np.exp(-((s[:, None] - .5) / .05) ** 2 - ((t[None] - .97) / .09) ** 2); edge = 0.16 * step(t, .86, 1)[None]
        T = thick * (1.10 - 0.32 * np.sin(np.pi * np.minimum(t / .72, 1))[None]) * np.ones((ns, 1)) + edge + nod * knot
        out.append(sheet("%s_%d" % (name, k), P, T, mat))
    return out

def leaflets(name, fr, ring, leaf, line, mat, depth=6.0, lip=6.5, thick=(1.4, 0.8), ns=49, notch=None, puff=0.5, seed=3):
    """leaf: [(angle from, angle to)]; line(k, s): the closing line in the ring's own plane. Soft lips: each leaf arches a little towards the atrium and turns down where it meets the next."""
    rng = np.random.default_rng(seed); out = []; edges = []; tb = np.linspace(0, 1, 12); tl_ = np.linspace(0, 1, 5)[1:]; s = np.linspace(0, 1, ns)
    for k, (a, b) in enumerate(leaf):
        b = a + (b - a) % (2 * math.pi); ph = a + (b - a) * s; r, h = ring(ph); A = fr.pt(r, ph, h); xy = line(k, s); ri, hi = ring(np.arctan2(xy[:, 1], xy[:, 0])); f = np.clip(1 - np.hypot(xy[:, 0], xy[:, 1]) / ri, 0, 1)
        m = np.minimum(1, np.minimum(s, 1 - s) * 8) ** 0.8; hk = hi + depth * np.sqrt(f); n2 = A - fr.flat(xy, hk); n2 -= np.outer(n2 @ fr.a, fr.a); wide = np.linalg.norm(n2, axis=1); n2 /= wide[:, None] + 1e-6
        K = fr.flat(xy, hk) + n2 * (thick[1] * 0.52); L = lip * (0.42 + 0.58 * m)
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]; waves = np.zeros(ns); x = 0.0; cut = np.zeros(ns)
        while x < length[-1]: g = rng.uniform(5.0, 8.0); waves += np.exp(-((length - x) / (0.24 * g)) ** 2) * rng.uniform(.6, 1.0); x += g      # shallow creases between the places where cords hold it
        if notch and k in notch: cut = sum(np.exp(-((s - q) / .020) ** 2) for q in notch[k]); L = L * (1 - 0.45 * cut)
        c1 = A - n2 * (0.36 * wide)[:, None] - np.outer(0.09 * wide * m, fr.a); c2 = K + n2 * (0.10 * wide)[:, None] - np.outer((0.34 * depth * np.sqrt(f) + 0.10 * wide) * m, fr.a)
        B = bez(A, c1, c2, K, tb); u = step(tb, .30, 1)[None]; B = B + ((puff * waves * m)[:, None] * u + (1.7 * cut * m)[:, None] * step(tb, .25, .95)[None])[..., None] * fr.a
        E = K + fr.a * L[:, None] + n2 * (0.9 * m)[:, None]; K2 = B[:, -1]; P = np.concatenate([B, K2[:, None] + (E - K2)[:, None] * tl_[None, :, None] + (n2 * 0.5 * m[:, None])[:, None] * np.sin(np.pi * tl_)[None, :, None]], 1); t = np.r_[tb * .7, .7 + .3 * tl_]
        T = (thick[0] + (thick[1] - thick[0]) * step(t, 0, .7))[None] * np.ones((ns, 1)) + 0.25 * (step(t, .55, .72) * (1 - step(t, .85, 1)))[None]
        out.append(sheet("%s_%d" % (name, k), P, T, mat)); edges.append(P[:, -1]); edges.append(P[:, 13])
    return out, edges

def tube(P, r, sides, V, F):
    P = np.asarray(P, float); tg = np.gradient(P, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; u = np.cross(tg[0], [0.3, 0.2, 1.0]); u /= np.linalg.norm(u); o = len(V)
    for i in range(len(P)):
        u = u - tg[i] * (u @ tg[i]); u /= np.linalg.norm(u); w = np.cross(tg[i], u)
        for k in range(sides): a = 2 * math.pi * k / sides; V.append(P[i] + r[i] * (math.cos(a) * u + math.sin(a) * w))
    for i in range(len(P) - 1):
        for k in range(sides): a = o + i * sides + k; b = o + i * sides + (k + 1) % sides; F.append((a, b, b + sides, a + sides))
    F.append(tuple(o + k for k in range(sides))[::-1]); F.append(tuple(o + (len(P) - 1) * sides + k for k in range(sides)))

def heads(p, into, small):
    """by rule: what the cords spring from. A left muscle ends in three small heads of uneven height, a right one in a single dome. Their middles, radii and the way out"""
    into = np.asarray(into, float) / np.linalg.norm(into); u = np.cross(into, [0.3, 0.2, 1.0]); u /= np.linalg.norm(u); w = np.cross(into, u)
    return [(p + 1.9 * into, 1.9)] if small else [(p + (1.8 + h) * into + a * (math.cos(t) * u + math.sin(t) * w), r) for h, t, a, r in ((0.0, 0.5, 2.3, 2.2), (2.2, 2.6, 2.7, 2.0), (1.1, 4.7, 2.5, 2.1))]

def cords(name, edges, tips, mat, step_=2.1, group=4, r0=0.50, r1=0.17, sides=5, seed=1, sag=1.0, small=False):
    """edges: lines the cords end on; tips: [(point, way into the muscle)]. Neighbouring cords leave a head as one trunk and part from it one after the other, each in one long taper; every end widens into the leaflet."""
    rng = np.random.default_rng(seed); V = []; F = []; G = []; ends = 0; un = lambda v: v / (np.linalg.norm(v) + 1e-9); ss = lambda x, a, b: (lambda u: u * u * (3 - 2 * u))(np.clip((x - a) / (b - a), 0, 1))
    for E in edges:
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(E, axis=0), axis=1))]; m = max(2, int(L[-1] / step_)); at = np.clip(np.linspace(step_ * .5, L[-1] - step_ * .5, m) + rng.uniform(-.3, .3, m) * step_, 0, L[-1]); Q = np.stack([np.interp(at, L, E[:, i]) for i in range(3)], 1)
        own = np.array([np.argmin([np.linalg.norm(q - p) for p, _ in tips]) for q in Q]); i = 0
        while i < m:
            j = i; k = group - rng.integers(0, 2)
            while j + 1 < m and own[j + 1] == own[i] and j - i < k - 1: j += 1
            G.append((own[i], Q[i:j + 1])); i = j + 1
    for o in range(len(tips)):
        p, into = tips[o]; H = heads(p, into, small); mine = [q for w, q in G if w == o]; C = np.array([q.mean(0) for q in mine]); mid = C.mean(0); flat = lambda v: v - (v @ into) * into; side = np.array([flat(c - mid) for c in C]); far = np.linalg.norm(side, axis=1).max() + 1e-6; hc = np.array([flat(h[0] - np.mean([x[0] for x in H], 0)) for h in H])
        for q, c, v in zip(mine, C, side):
            h, R = H[int(np.argmax(hc @ v / (np.linalg.norm(hc, axis=1) + 1e-6) + rng.normal(size=len(H)) * 1.5))]; t = np.radians(12 + 52 * np.linalg.norm(v) / far); n = un(-into * math.cos(t) + un(v) * math.sin(t) + rng.normal(size=3) * 0.12); root = h + R * n; d = np.linalg.norm(c - root); bow = rng.normal(size=3) * sag * d / 20
            pair = [np.mean(q[2 * (k // 2):2 * (k // 2) + 2], 0) for k in range(len(q))]; f1, f2 = rng.uniform(.28, .48), rng.uniform(.60, .78); loose = lambda s: rng.normal(size=3) * (1.1 if rng.random() < .3 else .3) * s - (0, 0, .4 * s); slack = [x for x in (loose(1), loose(1)) for _ in (0, 1)]          # a pair sags as one until it parts
            for k, e in enumerate(q):          # the first of a bundle carries the trunk, the others begin inside it
                t = np.r_[-.06, np.linspace(0, 1, 10)] if k == 0 else np.linspace((f1 if k % 2 == 0 else f2) - .10, 1, 7 if k % 2 == 0 else 5);
                a, b = (np.clip((t - x) / (1 - x), 0, 1) ** 1.25 for x in (f1, f2)); x = np.clip(t, 0, 1); P = root + (c - root) * x[:, None] + np.outer(4 * x * (1 - x), bow) + np.outer(a, pair[k] - c) + np.outer(b, e - pair[k]) + np.outer(4 * a * (1 - x), slack[k]) + np.outer(4 * b * (1 - x), loose(.6)); P += np.outer(np.minimum(t, 0) * d * .6, n)
                r = r1 + (r0 - r1) * (1 - ss(t, f1 - .1, .95)); r = r * (1 + .9 * np.exp(-(np.clip(t, 0, 1) / .05) ** 2)); r[-1] = r1 * 2.1; r[0] *= 1 if k == 0 else .7; tube(P, r, sides, V, F); ends += 1
    ob = newob(name, np.array(V) * MM, F, mat); smooth(ob); return ob, len(G), ends
