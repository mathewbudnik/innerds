# The fat of a lean heart: lobes along the grooves, over the sharp right edge and round the roots of the great vessels; most of both ventricles' front stays bare.
# At each of the seven places where S5 measured it in 200 hearts, its mean is set within one standard deviation of theirs, on the lean side.
import sys, time; sys.path.insert(0, sys.argv[1]); import numpy as np, numba as nb
from scipy.ndimage import gaussian_filter1d as g1, gaussian_filter as gf, distance_transform_edt as edt, map_coordinates as mc, zoom
out = sys.argv[2]; t0 = time.time(); G = np.load(out + "/grid.npz"); o, n, h = G["o"], tuple(G["n"]), float(G["h"]); F = {k: np.load(out + "/f_%s.npy" % k).astype(np.float32) for k in ("Dc", "Db", "gvb", "root", "atb", "Drvb", "Dlvb")}; C = np.load(out + "/courses.npz"); T = np.load(out + "/tree.npz")
half = lambda a: a[::2, ::2, ::2]; m = half(F["Dc"]).shape; H2 = 2 * h; ax = [o[i] + np.arange(m[i]) * H2 for i in range(3)]; X, Y, Z = ax[0][:, None, None], ax[1][None, :, None], ax[2][None, None, :]; Dc, Db, Drv, Dlv, gvb = (half(F[k]) for k in ("Dc", "Db", "Drvb", "Dlvb", "gvb"))
def noise(size, seed): a = gf(np.random.default_rng(seed).standard_normal(m).astype(np.float32), size / H2 / 2.2); return a / a.std()
def ridge(P, A, sig):
    """A mm high along the points P, falling off over sig mm"""
    M = np.ones(m, bool); q = np.round((P - o) / H2).astype(int); k = ((q >= 0) & (q < np.array(m))).all(1); q = q[k]; M[tuple(q.T)] = False; W = np.zeros(m, np.float32); W[tuple(q.T)] = np.broadcast_to(A, len(P))[k]; d, i = edt(M, return_indices=True); return (W[tuple(i)] * np.exp(-0.5 * (d * H2 / sig) ** 2)).astype(np.float32)
P = {str(k): C["P_" + str(k)] for k in C["names"]}; rng = np.random.default_rng(5); SHOW = {"a": .90, "v": .35}; OPEN = {}
for k, kd in zip(C["names"], C["kind"]):                                          # where the fat leaves a vessel open to view (1) and where it closes over it (below 0)
    k = str(k); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[k], axis=0), axis=1))]; kn = np.arange(0, s[-1] + 24, 12.0); y = np.interp(s, kn, rng.normal(size=len(kn))); OPEN[k] = np.clip((y + SHOW[kd] * 1.1) / 0.75, -.4, 1)
    e = np.flatnonzero(np.diff(np.r_[False, OPEN[k] > 0, False].astype(int)))          # no half measures: a stretch lies open for a good way, or the fat closes over it
    for a_, b_ in zip(e[::2], e[1::2]):
        if OPEN[k][a_:b_].max() < .75 or s[b_ - 1] - s[a_] < 9: OPEN[k][a_:b_] = -.4
    OPEN[k] = np.clip((OPEN[k] - .25) * 2.2, -.4, 1); OPEN[k] = g1(OPEN[k], 4.0 / (s[-1] / (len(s) - 1)), mode="nearest")          # the fat closes over it from both sides, so that it dives under in a point
    if k == "great-vein": OPEN[k] = np.clip(np.max([np.minimum(s - a_, b_ - s) / 11 for a_, b_ in ((-11, 75), (77, 121), (123, 999))], 0), -.4, 1)          # set by hand: beside the artery in front from its thin beginning on, then from the left round the back in one piece, so that one sees where the posterior vein joins and how the vein goes on as the coronary sinus
along = lambda q, tab: np.interp(np.linspace(0, 1, len(q)), *zip(*tab)); R = []
for k, tab, sig in (("left-anterior-descending", [(0, 4.6), (.3, 3.9), (.7, 3.1), (.9, 2.0), (1, .5)], 4.4), ("circumflex", [(0, 4.2), (.7, 3.6), (1, 1.2)], 5.4), ("great-vein", [(0, .4), (.35, 2.6), (.5, 3.4), (1, 3.4)], 5.0), ("right-coronary", [(0, 4.4), (.2, 5.0), (.6, 4.6), (.85, 3.8), (1, 1.6)], 6.2), ("right-marginal", [(0, 4.6), (.6, 3.8), (1, 2.4)], 6.5), ("posterior-interventricular", [(0, 3.0), (.7, 2.0), (1, .6)], 4.4), ("middle-vein", [(0, 2.6), (.7, 1.6), (1, .4)], 4.0), ("diagonal", [(0, 2.8), (.6, 1.8), (1, .5)], 2.9), ("left-marginal", [(0, 2.8), (.6, 1.8), (1, .5)], 2.9), ("small-vein", [(0, 3.0), (.6, 2.4), (1, .8)], 5.0), ("posterior-vein", [(0, 2.2), (.6, 1.0), (1, .3)], 3.2), ("anterior-vein-1", [(0, .8), (1, 1.6)], 2.6), ("anterior-vein-2", [(0, .8), (1, 1.6)], 2.6), ("anterior-vein-3", [(0, 1.6), (1, .3)], 2.6)): R.append(ridge(P[k], along(P[k], tab) + 1.5 * np.clip(0.35 - OPEN[k], 0, .6) * np.minimum(C["r_" + k], 2.2), sig))
for k in "av": q = T["r" + k] > 0.21; R.append(ridge(T["P" + k][q], np.clip((T["r" + k][q] - .18) * 3.2, 0, 1.3), 2.2))
R.append((2.6 * np.exp(-0.5 * (np.maximum(half(F["root"]) - 1.0, 0) / 5.0) ** 2) * (Z > 492)).astype(np.float32))                                        # a collar round the roots of the aorta and the trunk
groove = np.maximum.reduce(R); groove = groove + 0.35 * (sum(R) - groove).clip(0, 3); print("ridges %.0fs" % (time.time() - t0), flush=True)
sst = lambda x, a, b: (lambda u: u * u * (3 - 2 * u))(np.clip((x - a) / (b - a), 0, 1)); g = np.gradient(gf(Db, 1.5)); nl = np.sqrt(sum(a * a for a in g)) + 1e-9; nx, ny, nz = (a / nl for a in g); r_ = sst(Dlv - Drv, -3, 3); hi = sst(Z, 480, 496)
WT = {"RV front": r_ * sst(-ny, .35, .8) * (1 - hi), "RV side": r_ * sst(-nx, .35, .75) * (1 - hi), "RV underside": r_ * sst(-nz, .45, .85), "RV outflow": r_ * hi, "LV front": (1 - r_) * sst(-ny, .35, .8), "LV side": (1 - r_) * sst(nx, .5, .85), "LV underside": (1 - r_) * sst(-nz, .45, .85)}; tot = sum(WT.values()) + 1e-3; WT = {k: gf((w / tot).astype(np.float32), 1.6) for k, w in WT.items()}
ext = np.abs(Db) < H2 * .75; rv = ext & (np.abs(Drv) < 1.4) & (Dlv > 4); lv = ext & (np.abs(Dlv) < 1.4) & (Drv > 4); MASK = {"RV front": rv & (ny < -.7) & (Z < 485), "RV side": rv & (nx < -.6) & (Z < 485), "RV underside": rv & (nz < -.7), "RV outflow": rv & (Z > 490) & (ny < -.5), "LV front": lv & (ny < -.6) & (nx < .6), "LV side": lv & (nx > .75), "LV underside": lv & (nz < -.7)}
S5 = {"RV front": (1.2, 1.3), "RV side": (2.8, 2.2), "RV underside": (.2, .6), "RV outflow": (.9, 1.2), "LV front": (.7, 1.3), "LV side": (.3, .8), "LV underside": (.1, .6)}; AIM = {"RV front": .52, "RV side": 1.9, "RV underside": .34, "RV outflow": .45, "LV front": .32, "LV side": .14, "LV underside": .08}
patch = 0.40 * noise(17, 3) + 0.40 * noise(7, 4) + 0.20 * noise(3.6, 5); keep = np.clip((np.minimum(Drv, Dlv) - 6.5) / 4, 0, 1) * 5
def height(a):
    H = groove + patch * np.clip(0.55 + 0.25 * groove, 0, 1.1); H = H + sum(w * a[k] for k, w in WT.items()); H = np.where(H > 0, 7.5 * (1 - np.exp(-H / 7.5)), H); return H - keep - 5 * sst(Z, 504, 512)          # it thins out before it climbs the walls of the great vessels
lev = {k: -1.2 for k in S5}; Dd = np.maximum(-Dc, 0)
for it in range(40):
    H = height(lev); th = np.clip(H + Dd, 0, 14); mean = {k: float(th[M].mean()) for k, M in MASK.items()}
    for k in lev: lev[k] = float(np.clip(lev[k] + 0.7 * (AIM[k] - mean[k]) / max(0.15, float((th[MASK[k]] > .05).mean())), -5, 3))
H = gf(height(lev), 0.8); print("steered %.0fs" % (time.time() - t0), {k: round(v, 2) for k, v in mean.items()}, "levels", {k: round(v, 2) for k, v in lev.items()}, flush=True)
@nb.njit(parallel=True, cache=True)
def lobes(o, n, h, band, size, seed):
    """rounded cells: 1 in the middle, 0 in the crease; only where band is true"""
    r = np.zeros(n, np.float32)
    for i in nb.prange(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                if not band[i, j, k]: continue
                p0, p1, p2 = (o[0] + i * h) / size, (o[1] + j * h) / size, (o[2] + k * h) / size; c0, c1, c2 = int(np.floor(p0)), int(np.floor(p1)), int(np.floor(p2)); a = 9.0; b = 9.0
                for x in range(c0 - 1, c0 + 2):
                    for y in range(c1 - 1, c1 + 2):
                        for z in range(c2 - 1, c2 + 2):
                            q = np.uint32(x * 73856093) ^ np.uint32(y * 19349663) ^ np.uint32(z * 83492791) ^ np.uint32(seed * 2654435)
                            q = np.uint32((q ^ (q >> np.uint32(15))) * np.uint32(2246822519)); u = (q & np.uint32(1023)) / 1023.0; v = ((q >> np.uint32(10)) & np.uint32(1023)) / 1023.0; w = ((q >> np.uint32(20)) & np.uint32(1023)) / 1023.0
                            d = np.sqrt((x + .1 + .8 * u - p0) ** 2 + (y + .1 + .8 * v - p1) ** 2 + (z + .1 + .8 * w - p2) ** 2)
                            if d < a: b = a; a = d
                            elif d < b: b = d
                r[i, j, k] = min(1.0, (b - a) * 1.9)
    return r
full = lambda a: zoom(a, [n[i] / a.shape[i] for i in range(3)], order=1, grid_mode=False, mode="nearest") if False else mc(a, np.meshgrid(*[np.arange(n[i]) / 2 for i in range(3)], indexing="ij", sparse=False), order=1, mode="nearest").astype(np.float32)
Hf = full(H); Dc = F["Dc"]; band = np.abs(Dc - np.clip(Hf, 0, 9)) < 4; L1 = gf(lobes(o, n, h, band, 9.6, 1), .9); L2 = gf(lobes(o, n, h, band, 4.8, 2), .7); L = np.sqrt(L1) * .72 + np.sqrt(L2) * .28; print("lobes %.0fs" % (time.time() - t0), flush=True)
deep = np.clip(Hf + 0.4, 0, 2.8); Hl = Hf + deep * (0.66 * L - 0.42) - (0.35 + 0.95 * np.exp(-(np.maximum(Hf, 0) / 0.9) ** 2)) * (1 - L)                                                       # creases run deeper where the fat is thick; at the edge only the middles of the lobes are left
from scipy.ndimage import label
q, c = label((np.abs(Dc) < h) & (Hf > 0.1)); a = np.bincount(q.ravel()) * h * h / 2; a[0] = 1e9; lone = edt(~(a < 170)[q]) * h if (a < 170).any() else np.full(n, 99.0); print("loose patches of fat left out:", int((a < 170).sum()), flush=True); Hf = Hf - 4 * np.exp(-(lone / 3.0) ** 2); Hl = Hl - 4 * np.exp(-(lone / 3.0) ** 2)
f = np.maximum(Dc - Hl, -(F["Db"] + 0.9)); f = np.maximum(f, -(F["gvb"] + 0.5)); m_ = F["atb"] < 4; F["atb"] = np.where(m_, gf(4 - edt(m_) * h, 1.6), F["atb"]).astype(np.float32); f = np.maximum(f, -(F["atb"] + 0.7)); f = gf(f, 0.85)          # the notches between the lobes of the auricles are passed over, so that they leave no steps in the fat
# furrows: most of each artery lies open between two banks of fat; in places the fat closes over it
gr = [gf(a, 1.0) for a in np.gradient(gf(Dc, 1.2))]
@nb.njit(cache=True)
def furrow(f, o, h, P, R, N, W):
    n = f.shape
    for q in range(len(P)):
        p, r, nn, w = P[q], R[q], N[q], W[q]; rad = r * 2.2 + 5.0; lo = [max(0, int((p[a] - rad - o[a]) / h)) for a in range(3)]; hi = [min(n[a], int((p[a] + rad - o[a]) / h) + 2) for a in range(3)]
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                for k in range(lo[2], hi[2]):
                    x, y, z = o[0] + i * h - p[0], o[1] + j * h - p[1], o[2] + k * h - p[2]; al = x * nn[0] + y * nn[1] + z * nn[2]; d = np.sqrt(x * x + y * y + z * z); lat = np.sqrt(max(d * d - al * al, 0.0))
                    c = min(d - r * 0.78, max(lat - w * (r * 0.86 + 0.42 * max(al, 0.0)) + (1 - w) * 1.2, 0.15 * r - al))
                    if -c > f[i, j, k]: f[i, j, k] = -c
@nb.njit(cache=True)
def coat(f, o, h, P, R):
    n = f.shape
    for q in range(len(P)):
        p, r = P[q], R[q]
        if r <= 0: continue
        lo = [max(0, int((p[a] - r - 1.5 - o[a]) / h)) for a in range(3)]; hi = [min(n[a], int((p[a] + r + 1.5 - o[a]) / h) + 2) for a in range(3)]
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                for k in range(lo[2], hi[2]):
                    d = np.sqrt((o[0] + i * h - p[0]) ** 2 + (o[1] + j * h - p[1]) ** 2 + (o[2] + k * h - p[2]) ** 2) - r
                    if d < f[i, j, k]: f[i, j, k] = d
SHUT = []
for k, kd in sorted(zip(C["names"], C["kind"]), key=lambda x: str(x[1])):
    k = str(k); q = P[k]; r = C["r_" + k]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; t = np.arange(0, s[-1], .5); Q = np.stack([np.interp(t, s, q[:, i]) for i in range(3)], 1); rr = np.interp(t, s, r); idx = (Q - o) / h; N = np.stack([mc(a, idx.T, order=1) for a in gr], 1); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
    w = np.interp(t, s, OPEN[k]) * np.clip(rr / 1.0, .5, 1); c = sst(mc(Hf, idx.T, order=1) - mc(Dc, idx.T, order=1) - rr, -1.2, -0.4) * (k in ("great-vein", "left-anterior-descending", "circumflex", "right-coronary", "small-vein", "middle-vein", "posterior-interventricular"))
    for u in (np.clip((1 - w) / .5, 0, 1) * c, np.clip(-w / .3, 0, 1) * c): SHUT.append((Q, np.where(u > .05, rr - 0.5 + 1.05 * u, 0)))
    coat(f, o, h, *SHUT.pop(-2)); furrow(f, o, h, Q, rr, N, w)
for Q, rr in SHUT: coat(f, o, h, Q, rr)                                             # where a vessel is hidden it keeps a coat of fat, also beside an open neighbor: no flecks of blue
U = np.minimum(f, np.load(out + "/f_Dv.npy").astype(np.float32)); dep = edt(U < 0) * h; op = gf(np.minimum(edt(~(dep > 1.25)) * h - 1.25, 4).astype(np.float32), 1.0); f = np.maximum(f, np.minimum(op - 0.25, Dc - 0.5))          # nothing thinner than 2.5 mm stands up from the grooves: no blades of fat between a vessel and the atrium, no horns
f = gf(f, .55); np.save(out + "/f_fat.npy", f.astype(np.float16)); np.save(out + "/f_H.npy", Hl.astype(np.float16)); np.save(out + "/f_L.npy", L.astype(np.float16)); print("fat volume %.1f cm3, %.0fs" % ((f < 0).sum() * h ** 3 / 1000, time.time() - t0))
