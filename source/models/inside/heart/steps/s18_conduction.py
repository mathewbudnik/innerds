"""The conducting system, 2 of 4: five structures laid on the walls of this heart by rule, at published courses and sizes. Writes conduction.npz (mm) and conduction.json.

Every cord half sinks into the wall it runs in, so that it can be seen once the wall is open; in life it lies under the thin lining (the sinoatrial node: under the outer skin of the heart).
Sizes, and where they come from (the ids are those of research/inside/heart.json):
  sinoatrial node          13.5 mm long (47 hearts, H76); 4.3 mm wide (one heart, micro-CT, H77); a crescent under the outer surface, at the mouth of the superior vena cava beside the auricle (H76, H71)
  atrioventricular node    5 mm across, 2 mm thick (mean of anatomical measurements, H79); under the lining of the right atrium, at the tip of the triangle between the mouth of the coronary sinus and the hinge of the septal leaflet
  atrioventricular bundle  3.7 mm wide and 1.4 mm thick where it goes through (H80); from the node to the crest of the septum beneath the aortic valve
  left bundle branch       9 mm long, 5 mm wide at its start and 9 mm at its end, then three fans (H75, H77)
  right bundle branch      a cord: a short way inside the septum, then under the lining, last across the cavity to the base of the anterior papillary muscle (H80, H74)
  subendocardial branches  from there to the papillary muscles and the apical part of both ventricles, on the inner surface, joined in a net (H77); drawn thicker than they are, their windings by rule
"""
import sys, json, numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree
here, W = sys.argv[1:3]; D = np.load(W + "/walls.npz"); rng = np.random.default_rng(7); unit = lambda a: a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
ACROSS = np.array([.8660254, .5, 0]); ALONG = np.array([.5, -.8660254, 0])          # right-left and back-front of the septum
at = lambda *q: np.array([u * ACROSS + a * ALONG + np.array([0, 0, z]) for u, a, z in q])


class Skin:
    """Some shapes as one surface to walk on: finer, welded, its normals smoothed; `owner` says which shape a point belongs to."""
    def __init__(self, names, keep=None):
        V, F, own, n = [], [], [], 0
        for k, name in enumerate(names): v, f = D[name + "|v"], D[name + "|f"]; V.append(v); F.append(f + n); own += [k] * len(v); n += len(v)
        V, F, own = np.concatenate(V), np.concatenate(F), np.array(own); key = np.concatenate([np.round(V, 2), own[:, None]], 1); _, i, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); V, own, F = V[i], own[i], inv.ravel()[F]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
        if keep is not None: ok = keep(V)[F].all(1); F = F[ok]
        for _ in range(2):          # every triangle into four
            e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1); e, j = np.unique(e, axis=0, return_inverse=True); j = j.ravel().reshape(3, -1) + len(V); V = np.concatenate([V, V[e].mean(1)]); own = np.concatenate([own, own[e[:, 0]]]); a, b, c = F.T; F = np.concatenate([np.stack(x, 1) for x in ((a, j[0], j[2]), (j[0], b, j[1]), (j[2], j[1], c), (j[0], j[1], j[2]))])
        used = np.unique(F); new = np.full(len(V), -1); new[used] = np.arange(len(used)); V, own, F = V[used], own[used], new[F]
        N = np.zeros_like(V); g = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        for k in range(3): np.add.at(N, F[:, k], g)
        self.e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0); N = unit(N); self.v, self.f, self.own, self.names, self.tree = V, F, own, names, cKDTree(V); _, near = self.tree.query(V, 24); self.n = unit(N[near].mean(1)); self.sharp = N
    def on(self, p, k=20):          # the smoothed surface near p, and its normal there
        d, i = self.tree.query(p, k); w = np.exp(-(d / (d[..., -1:] * .6 + 1e-9)) ** 2)[..., None]; w = w / w.sum(-2, keepdims=True); c, n = (self.v[i] * w).sum(-2), unit((self.n[i] * w).sum(-2)); return p - ((p - c) * n).sum(-1, keepdims=True) * n, n
    def seen(self, az, el, xy, reach=1.0):          # the points that lie nearest to an eye looking from there
        a, e = np.radians([az, el]); to = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); right = np.array([np.cos(a), np.sin(a), 0]); up = np.cross(to, right); X, Y, Z = self.v @ right, self.v @ up, self.v @ to
        return np.array([self.v[np.argmax(np.where(np.hypot(X - x, Y - y) < reach, Z, -1e9))] for x, y in xy])


def even(p, step):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, d[-1], max(2, int(round(d[-1] / step)) + 1)); return np.stack([np.interp(t, d, p[:, k]) for k in range(3)], 1)
def smooth(p, times=8, skin=None):          # both ends stay
    p = p.copy()
    for _ in range(times):
        p[1:-1] = p[1:-1] * .5 + (p[:-2] + p[2:]) * .25
        if skin is not None: p[1:-1] = skin.on(p[1:-1])[0]
    return p
def lay(way, skin, step=.7, times=25): return even(smooth(even(np.asarray(way), step), times, skin), step)
def frames(p): t = unit(np.gradient(p, axis=0)); return t
def rings(R):          # rings of points into a closed shape, both ends drawn together in a point
    n, m = R.shape[:2]; v = np.concatenate([R.reshape(-1, 3), R[0].mean(0)[None], R[-1].mean(0)[None]]); i = np.arange(n - 1)[:, None] * m; j = np.arange(m)[None]; k = (j + 1) % m; a, b, c, d = (i + j).ravel(), (i + k).ravel(), (i + m + k).ravel(), (i + m + j).ravel()
    j, k = np.arange(m), (np.arange(m) + 1) % m; f = np.concatenate([np.stack([a, d, c], 1), np.stack([a, c, b], 1), np.stack([np.full(m, n * m), j, k], 1), np.stack([np.full(m, n * m + 1), (n - 1) * m + k, (n - 1) * m + j], 1)]); t = v[f]
    if (np.cross(t[:, 0], t[:, 1]) * t[:, 2]).sum() < 0: f = f[:, ::-1]          # faces look outward
    return v, f
def bridge(p, skin, far=13, out=5):          # the first stretch of a way, drawn straight over an overhang of the wall instead of into it: the way, its normals, and how much of it is free of the wall (1 to 0)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; free = np.clip((far + out - d) / out, 0, 1); free = (free * free * (3 - 2 * free))[:, None]; q, n = skin.on(p); s = smooth(p, 60); k = np.exp(-((d[:, None] - d[None]) / 3) ** 2); n = unit(n * (1 - free) + unit(k @ n) * free)
    for _ in range(3):          # nowhere under the wall
        near = skin.tree.query_ball_point(s, 1.3); up = np.array([max(0, np.quantile((skin.v[i] - s[j]) @ n[j], .9)) if i else 0 for j, i in enumerate(near)]); up = (k ** 4 @ up) / (k ** 4).sum(1); up[0] = 0; s = smooth(s + up[:, None] * n, 4)
    return p * (1 - free) + s * free, n, free
def strap(p, half, high, skin, m=14, deep=.35, free=None):          # a flat band that hugs the wall: half its width and its height at every point of its way; free = (normals, how much) from bridge()
    deep = np.minimum(deep, half); q, n = skin.on(p); t = frames(p);
    if free is not None: q, n = q * (1 - free[1]) + p * free[1], unit(n * (1 - free[1]) + free[0] * free[1])
    side = unit(np.cross(n, t)); a = np.linspace(0, 2 * np.pi, m, endpoint=False); R = []
    for c, s in zip(np.cos(a), np.sin(a)): b, nb = skin.on(q + side * (half * c)[:, None], 40); b, nb = (b, nb) if free is None else (b * (1 - free[1]) + (q + side * (half * c)[:, None]) * free[1], unit(nb * (1 - free[1]) + n * free[1])); R.append(b + nb * ((high if s > 0 else -deep) * np.abs(s) ** .7)[:, None])
    return rings(np.stack(R, 1))
def tube(p, r, m=8, flat=None):          # a cord; flat = (how wide, how thick, normal) for an oval one
    t = frames(p); n = unit(np.cross(t, [.31, .52, .8])) if flat is None else unit(flat[2] - (flat[2] * t).sum(1, keepdims=True) * t)
    if flat is None:          # carried along without twisting
        for i in range(1, len(p)): n[i] = unit(n[i - 1] - n[i - 1] @ t[i] * t[i])
    b = np.cross(t, n); a = np.linspace(0, 2 * np.pi, m, endpoint=False); x, y = (r, r) if flat is None else flat[:2]; return rings(np.stack([p + b * (np.cos(k) * x)[:, None] + n * (np.sin(k) * y)[:, None] for k in a], 1))
ends = lambda n, a=.35, b=.35, k=4: np.minimum(1, np.minimum(a + (1 - a) * np.arange(n) / k, b + (1 - b) * np.arange(n)[::-1] / k))          # rounded off at both ends
length = lambda p: float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()); OUT, SAY = {}, {}
def put(part, *shapes):
    V, F, n = [], [], 0
    for v, f in shapes: V.append(v); F.append(f + n); n += len(v)
    OUT[part] = np.concatenate(V), np.concatenate(F)

# ---- the two nodes
back = Skin(["right-atrium-back"]); inner = Skin(["right-atrium-back_lining"])
p = lay(back.seen(-70, 15, [(19.6, 476), (15.5, 473.6), (11.5, 471.4), (7.6, 468.8), (5.4, 466)]), back, .6); p = p[np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] <= 13.5]; s = np.linspace(0, 1, len(p)); w = 2.15 * np.clip(s / .22, 0, 1) ** .5 * np.clip((1 - s) / .8, 0, 1) ** .55 + .15; put("sinoatrial-node", strap(p, w, .35 + .3 * w, back, 20)); SAY["sinoatrial-node"] = {"long": length(p), "wide": 2 * w.max()}
p = lay(inner.seen(-60, 10, [(25.6, 459.8), (25.8, 462), (26.2, 464.9)]), inner, .4); s = np.linspace(-1, 1, len(p)); w = 2.3 * np.sqrt(np.clip(1 - np.abs(s) ** 2.4, 0, 1)) + .15; put("atrioventricular-node", strap(p, w, .3 + .32 * w, inner, 20, 1.0)); SAY["atrioventricular-node"] = {"long": length(p), "wide": 2 * w.max(), "from": p[0].round(1).tolist(), "to": p[-1].round(1).tolist()}
# ---- the bundle: from the node through the wall to the crest of the septum
crest = Skin(["interventricular-septum", "interventricular-septum_lining"])
way = at((-9.6, 26.9, 474), (-10.4, 28.2, 477.4), (-11.4, 29.6, 480.6), (-11.7, 31, 483.6), (-11, 32.4, 485.4), (-10.6, 34.2, 485.4)); p = even(smooth(even(way, .5), 20), .5); q, n = crest.on(p, 60); s = np.linspace(0, 1, len(p)); p = p + (q + n * .25 - p) * np.clip((s - .15) / .25, 0, 1)[:, None]; p = smooth(p, 6); e = ends(len(p), .45, .5); wide = np.interp(s, [0, .25, .6, 1], [1.5, 1.85, 1.6, 1.25]); put("atrioventricular-bundle", tube(p, None, 16, (wide * e, .7 * e, n))); SAY["atrioventricular-bundle"] = {"long": length(p), "wide": 2 * wide.max(), "thick": 1.4}; BUNDLE = p
# ---- the left branch: three fans that start as one sheet; the right one: a cord
cavity = {"left": D["left-ventricle_lining|v"].mean(0), "right": D["right-ventricle_lining|v"].mean(0)}
half = {}          # the inner side of the septum toward each ventricle
base = Skin(["interventricular-septum_lining"]); lab = connected_components(csr_matrix((np.ones(len(base.e)), base.e.T), shape=(len(base.v),) * 2), directed=False)[1]
for side in cavity:
    wall = cKDTree(D[side + "-ventricle_lining|v"]); size = np.bincount(lab); score = [np.mean(wall.query(base.v[lab == k][::7])[0]) if size[k] > 500 else 99 for k in range(len(size))]; half[side] = int(np.argmin(score))
print("sides of the septum", half, np.sort(np.bincount(lab))[::-1][:4])
left = Skin(["interventricular-septum_lining"]); FAN = {"posterior": [(-34.9, 476), (-35.6, 471), (-36.8, 464), (-40.5, 456), (-46, 451)], "septal": [(-36.9, 476), (-38.4, 471), (-42.3, 463.8), (-48.5, 457.5), (-54.5, 453)], "anterior": [(-38.8, 476.6), (-41.2, 472.2), (-46.6, 468), (-53, 464.4), (-59, 460)]}
TOP = {"posterior": at((-9.6, 32.2, 485.8), (-7.4, 32.1, 484.6), (-5.4, 32.2, 481.6)), "septal": at((-9.8, 33.5, 486.2), (-7.0, 33.5, 485), (-4.6, 33.7, 481.6)), "anterior": at((-9.8, 34.7, 486.2), (-6.8, 35, 485.2), (-4.0, 35.4, 481.8))}
START = {"posterior": -9, "septal": -6, "anterior": -3}; shapes, ENDS = [], {}          # each fan begins inside the end of the bundle
for k, xy in FAN.items():
    low = left.seen(110, 0, xy); p, nf, free = bridge(lay(np.concatenate([BUNDLE[[START[k]]], TOP[k], low]), crest, .7, 18), crest); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; w = np.interp(d, [0, 4, 9, 14, 20, 28, d[-1]], [.9, 1.3, 1.85, 1.75, 1.3, .9, .5]); w[0] *= .5; h = np.interp(d, [0, 3, 12, d[-1]], [.3, .5, .45, .4]); shapes.append(strap(p, w, h, crest, 12, free=(nf, free))); ENDS[k] = p; SAY["left " + k] = {"long": length(p)}
put("left-bundle-branch", *shapes); p1 = even(smooth(even(np.concatenate([BUNDLE[[-3]], at((-10.7, 34, 485.2), (-11.6, 35.2, 484.4), (-12, 36.6, 482.6), (-11.8, 38, 480.2))]), .5), 10), .7); low = lay(np.concatenate([p1[-1:], left.on(at((-9.6, 39.5, 475.5), (-8.3, 42.5, 469.5), (-7, 47, 464), (-5.5, 54, 460.5), (-6.5, 62, 459), (-5, 69, 458), (-4.5, 73, 457)))[0]]), left, .7); q, n = left.on(low); low = low + n * np.interp(np.arange(len(low)), [0, 4], [-.2, .15])[:, None]
pap = D["papillary-muscles-right|v"]; rv = D["right-ventricle_lining|v"]; dist, _ = cKDTree(rv).query(pap); foot = pap[(dist < 1.2) & (pap[:, 2] > 440)]; big = foot.mean(0); print("foot of the anterior papillary muscle", big.round(1), len(foot)); muscle = Skin(["papillary-muscles-right"]); goal, gn = muscle.on(big[None]); FOOT = goal[0]
gap = np.linalg.norm(FOOT - low[-1]); s = np.linspace(0, 1, int(gap / .7) + 2)[1:, None]; _, n0 = left.on(low[-1:]); band = low[-1] * (1 - s) + FOOT * s + (4 * s * (1 - s)) * (n0 * 1.5 + np.array([0, 0, -1.2])); p = even(smooth(np.concatenate([p1[:-1], low, band]), 6), .7); r = np.interp(np.linspace(0, 1, len(p)), [0, .1, 1], [.75, .62, .5]) * ends(len(p)); put("right-bundle-branch", tube(p[::2], r[::2], 8)); ENDS["right"] = p; SAY["right"] = {"long": length(p), "across the cavity": length(band)}
# ---- the net under the lining: ways of least effort over the wall from the ends of the branches to points spread over it; ways already used are easier, so they gather into branches
WALL = {"left": ("-left", "", ""), "right": ("-right", "", "")}          # the piece of the net on the outer wall, on the septum and on the papillary muscles of each ventricle, in the order of `names` in net()
def net(side, roots, tip, top, high, gapmm, seed):
    rng = np.random.default_rng(seed); k = half[side]; names = [side + "-ventricle_lining", "interventricular-septum_lining", "papillary-muscles-" + side]; mine = cKDTree(base.v[lab == k]); S = Skin(names); keep = np.ones(len(S.v), bool); keep[S.own == 1] = mine.query(S.v[S.own == 1])[0] < .4
    off = np.zeros(len(keep), bool)
    for a, b in ((0, 1), (1, 0)): m, o = (S.own == a) & keep, np.flatnonzero(S.own == b); d, i = cKDTree(S.v[o]).query(S.v[m]); off[m] = (d < .7) | ((d < 3) & ((S.n[o[i]] * S.n[m]).sum(1) < -.4))          # not on the cut faces, where two shapes lie face to face
    keep &= ~off; lab2 = connected_components(csr_matrix((np.ones(keep[S.e].all(1).sum()), S.e[keep[S.e].all(1)].T), shape=(len(keep),) * 2), directed=False)[1]
    for a in (0, 1): m = (S.own == a) & keep; keep[m] = lab2[m] == np.bincount(lab2[m]).argmax()
    e = S.e[keep[S.e].all(1)]; extra = []
    for a, b, reach in ((0, 1, 3.2), (0, 2, .9), (1, 2, .9)):          # where two shapes touch one can step across
        ia, ib = np.flatnonzero((S.own == a) & keep), np.flatnonzero((S.own == b) & keep); d, j = cKDTree(S.v[ib]).query(S.v[ia]); ok = d < reach; extra.append(np.stack([ia[ok], ib[j[ok]]], 1))
    e = np.concatenate([e] + extra); long = np.linalg.norm(S.v[e[:, 0]] - S.v[e[:, 1]], axis=1) + .02; h = np.sin(S.v @ rng.normal(size=(3, 6)) * .55 + rng.random(6) * 6).mean(1); cost = long * (1 + 1.1 * np.clip(h[e].mean(1) + .35, 0, 1.2)) * rng.uniform(.85, 1.25, len(e)); n = len(S.v); edge = np.minimum(cKDTree(D[names[1] + "|v"]).query(S.v)[0], 99) * (S.own == 0) + cKDTree(D[names[0] + "|v"]).query(S.v)[0] * (S.own == 1) + 9 * (S.own == 2); cost *= 1 + 1.5 * np.clip(1 - edge[e].mean(1) / 3, 0, 1)          # over a cut, not along it
    deep = ((S.v - top) @ unit(tip - top)) / np.linalg.norm(tip - top); start = [int(cKDTree(np.where(keep[:, None], S.v, 1e6)).query(r)[1]) for r in roots]          # 0 at the valves, 1 at the tip
    want = keep & (rng.random(n) < np.clip((deep - .22) / .3, 0, 1)); want[S.own == 2] &= deep[S.own == 2] > .45; want &= (edge > 2.5) & (S.v[:, 2] < high); pool = rng.permutation(np.flatnonzero(want)); goals = []; seen = np.zeros(n, bool); tree = S.tree
    for i in pool:
        if not seen[i]: goals.append(i); seen[tree.query_ball_point(S.v[i], gapmm * (1.5 - .6 * np.clip(deep[i], 0, 1)))] = True
    row, col = np.r_[e[:, 0], np.full(len(start), n)], np.r_[e[:, 1], start]; val = np.r_[cost, np.full(len(start), .01)]; load = np.zeros(len(val)); index = {(min(a, b), max(a, b)): i for i, (a, b) in enumerate(zip(row, col))}; goals = [g for g in goals if g not in start]
    def walk(g, source, take):
        dist, pre = dijkstra(csr_matrix((val, (row, col)), shape=(n + 1,) * 2), directed=False, indices=source, return_predecessors=True)
        if not np.isfinite(dist[g]): return
        while g != source: b = pre[g]; i = index[min(g, b), max(g, b)]; val[i] = cost[i] * .22 if i < len(cost) else .01; load[i] += take; g = b
    for g in goals: walk(g, n, 1)
    pairs = [(a, b) for a, b in cKDTree(S.v[goals]).query_pairs(gapmm * 1.7)]; rng.shuffle(pairs)
    for a, b in pairs[:int(len(goals) * .45)]: walk(goals[a], goals[b], .3)          # and some ways between neighbors close it to a net
    used = np.flatnonzero(load[:len(cost)] > 0); nb = {}
    for i in used:
        for a, b in (e[i], e[i][::-1]): nb.setdefault(a, []).append((b, i))
    knots = {k for k, v in nb.items() if len(v) != 2} | set(start); ways, done = [], set()
    for k0 in knots:
        for b, i in nb.get(k0, []):
            if i in done: continue
            line, l = [k0], []; a = k0
            while True:
                done.add(i); line.append(b); l.append(load[i])
                if b in knots: break
                b2, i2 = next(x for x in nb[b] if x[1] != i); a, b, i = b, b2, i2
            ways.append((np.array(line), float(np.mean(l))))
    out = {k: [] for k in WALL[side]}; total = 0
    alone = [cKDTree(S.v[(S.own == q) & keep]) for q in range(3)]
    for line, l in ways:
        p = S.v[line]; own = S.own[line]
        if len(p) < 3 and length(p) < 1: continue
        p = even(p, 1.3)
        for _ in range(5): p[1:-1] = p[1:-1] * .5 + (p[:-2] + p[2:]) * .25
        own = np.argmin(np.stack([t.query(p)[0] for t in alone]), 0); own = np.array([np.bincount(own[max(0, i - 2):i + 3]).argmax() for i in range(len(own))]); r = .17 + .1 * min(l, 9) ** .5; q = np.empty_like(p); nn = np.empty_like(p)
        for o in range(3):
            m = own == o
            if m.any(): c, i = alone[o].query(p[m], 5); idx = np.flatnonzero((S.own == o) & keep)[i]; q[m] = S.v[idx].mean(1); nn[m] = unit(S.n[idx].mean(1))
        q = q + nn * .3 * r; q[1:-1] = q[1:-1] * .5 + (q[:-2] + q[2:]) * .25; total += length(q); cut = np.r_[0, np.flatnonzero(np.diff(own)) + 1, len(q)]
        for i, j in zip(cut[:-1], cut[1:]):
            piece = q[i:j]
            if i: piece = np.concatenate([(q[i - 1:i] + q[i:i + 1]) / 2, piece])          # pieces of two walls meet at the cut between them
            if j < len(q): piece = np.concatenate([piece, (q[j - 1:j] + q[j:j + 1]) / 2])
            if len(piece) > 1 and length(piece) > .4: out[WALL[side][own[i]]].append(tube(piece, np.full(len(piece), r), 5))
    print(side, len(goals), "goals", len(ways), "ways", round(total), "mm"); SAY["net " + side] = {"mm": total, "ways": len(ways)}; return out
APEX = D["left-ventricle_lining|v"][np.argmin(D["left-ventricle_lining|v"] @ unit(np.array([-.5, .75, .6])))]; print("apex", APEX.round(1))
A = net("left", [ENDS[k][-1] for k in FAN], APEX, np.array([24, -20, 478.]), 999, 4.5, 3); RT = rv[np.argmin(rv @ unit(np.array([-.5, .7, .5])))]; B = net("right", [ENDS["right"][-1], low[-1], low[int(len(low) * .72)]], RT, np.array([-6, -45, 480.]), 476, 5.0, 5)
for k in ("", "-left", "-right"): put("subendocardial-branches" + k, *A.get(k, []), *B.get(k, []))
np.savez(W + "/conduction.npz", **{p + "|" + k: a for p, s in OUT.items() for k, a in zip("vf", s)}); SAY["triangles"] = {p: len(f) for p, (v, f) in OUT.items()}; json.dump(SAY, open(W + "/conduction.json", "w"), indent=1); print(json.dumps(SAY))
