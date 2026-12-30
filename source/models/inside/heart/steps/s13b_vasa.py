# Fine vessels on the atria and in the coats of the great vessels, by the same rule as the coronary tree: they start where each part meets the heart and thin out over it. Writes vasa.npz.
import sys, pickle; sys.path.insert(0, sys.argv[1]); from tree import *
out = sys.argv[2]; D = pickle.load(open(out + "/dense.pkl", "rb")); C = dict(np.load(out + "/courses.npz")); C["P_small-vein"] = np.load(out + "/small.npz")["P"]; rng = np.random.default_rng(3); res = {}
def skin(n):
    """the outside of a part, thinned to about 0.6 mm between points"""
    fn, f, v, z = D[n]; keep = (z[f] < .5).all(1); f = f[keep]; q = np.round(v * 1000 / 0.55).astype(int); _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); w = np.stack([np.bincount(inv, v[:, k] * 1000) for k in range(3)], 1) / np.bincount(inv)[:, None]; g = inv[f]; g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]; return w, g
def vessels(key, names, start, gaps, seeds, r0, most, every):
    """start: the names of the coronary vessels the fine ones come from, or a level in mm they rise from"""
    V, F, k = [], [], 0
    for n in names: v, f = skin(n); V.append(v); F.append(f + k); k += len(v)
    v, f = np.concatenate(V), np.concatenate(F); used = np.zeros(len(v), bool); used[f.ravel()] = True
    for kind in "av":
        if isinstance(start, dict): P = np.concatenate([C["P_" + n] for n in start[kind]]); d, i = cKDTree(P).query(v[used]); idx = np.flatnonzero(used)[d < 5.5]
        else: idx = np.flatnonzero(used & (np.abs(v @ np.array(start[0]) - start[1]) < 0.8))
        pick = idx[scatter(v[idx], np.ones(len(idx), bool), every, rng)]; main = [("m%d" % i, v[[x]], np.array([.3])) for i, x in enumerate(pick)]
        if not main: continue
        B = grow(v, f, used, main, gaps, seed=seeds + (kind == "v"), rough=1.6, r0=r0, most=most, keep=1.0); P, r, _ = dense(B, 0.25); res.setdefault("%s_P%s" % (key, kind), []).append(P); res.setdefault("%s_r%s" % (key, kind), []).append(r); print("vasa", key, kind, names, len(main), "starts", len(B), "branches")
RA, LA = {"a": ["right-coronary"], "v": ["small-vein", "right-coronary"]}, {"a": ["circumflex", "left-main"], "v": ["great-vein"]}          # the pieces of an atrium carry the skin of the whole one
vessels("atria", ["right-atrium-front"], RA, (13, 7), 11, .085, .34, 9); vessels("atria", ["left-atrium"], LA, (13, 7), 21, .085, .34, 9)
vessels("red", ["aorta"], ((0, 0, 1), 514.5), (9, 5), 31, .055, .2, 7); vessels("blue", ["pulmonary-arteries"], ((-.13, .59, .80), 379.0), (9, 5), 41, .055, .2, 7); vessels("blue", ["superior-vena-cava"], ((0, 0, 1), 516), (9, 5), 51, .055, .2, 7)
np.savez(out + "/vasa.npz", **{k: np.concatenate(v).astype(np.float32) for k, v in res.items()})
