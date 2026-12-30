# The fine branches over the ventricles: arteries first, then veins, which keep off the larger arteries.
import sys, time; sys.path.insert(0, sys.argv[1]); from tree import *
out = sys.argv[2]; S = np.load(out + "/skin.npz"); C = np.load(out + "/courses.npz"); v, f = S["v"].astype(float), S["f"]; ok = S["up"] > 2.0; t0 = time.time(); res = {}
def mains(kind): return [(str(n), C["P_" + str(n)], C["r_" + str(n)]) for n, k in zip(C["names"], C["kind"]) if k == kind and "bridge" not in str(n)]
A = grow(v, f, ok, mains("a"), (15, 8, 4.6), seed=5, rough=1.3, ahead=8); pa, ra, _ = dense(A); d, i = cKDTree(pa[ra > .2]).query(v); shy = 1 + 1.6 * np.exp(-(d / 1.0) ** 2)
V = grow(v, f, ok, mains("v"), (17, 9, 5.4), seed=9, rough=1.3, shy=shy, ahead=8)
TS = cKDTree(v)
def tails(kind):
    """the last stretch of each vessel, laid flat on the muscle: painted under the tube, so that it runs over into its fine branches without a gap"""
    A, R = [], []
    for n, k, e in zip(C["names"], C["kind"], C["rule"]):
        if k != kind or e <= 0: continue
        P, r = C["P_" + str(n)], C["r_" + str(n)]; P, r = (P[:e], r[:e]) if str(n) in ("great-vein", "anterior-vein-1", "anterior-vein-2") else (P[e:], r[e:]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; x = np.arange(0, s[-1], 0.2); Q = np.stack([np.interp(x, s, P[:, i]) for i in range(3)], 1); i = TS.query(Q)[1]; A.append(Q - S["n"][i] * ((Q - v[i]) * S["n"][i]).sum(1)[:, None]); R.append(np.interp(x, s, r) * 0.9)
    return np.concatenate(A), np.concatenate(R)
for k, B in (("a", A), ("v", V)):
    P, r, b = dense(B); q = tails(k); names = [m[0] for m in mains(k)]; wall = S["wall"][[int(np.median(x["ids"][len(x["ids"]) // 2])) for x in B]]
    res.update({"P" + k: np.concatenate([P, q[0]]).astype(np.float32), "r" + k: np.concatenate([r, q[1]]).astype(np.float32), "b" + k: b.astype(np.int32), "root" + k: np.array([names[x["root"]] for x in B])[: len(B)], "flow" + k: np.array([x["flow"] for x in B])}); ln = np.array([np.linalg.norm(np.diff(x["P"], axis=0), axis=1).sum() for x in B]); w = np.array([2 * x["r"][0] for x in B])
    print("tree", k, len(B), "branches, %.0f mm in all; widest %.2f mm; wider than 0.6 mm at the start: %d, %.0f mm;" % (ln.sum(), w.max(), (w > .6).sum(), ln[w > .6].sum()), "by vessel", {n: int(sum(x["root"] == i for x in B)) for i, n in enumerate(names)}, "%.0fs" % (time.time() - t0))
np.savez(out + "/tree.npz", **res)
