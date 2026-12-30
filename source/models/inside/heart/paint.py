#!/usr/bin/env python3
"""The heart's pictures, painted in space: every texel knows where it lies, which way it faces and what tissue it is, so no seam shows and no pattern repeats.

    paint.py <work folder> [scale]      scale 0.5 paints at half size; writes skin/lining/vessels .webp files and near.npz into the work folder

Colors: muscle and fat were measured in a photograph of a living heart during an operation (Alexperf, "Corazon Humano preparado para canular", Wikimedia Commons, CC BY 3.0);
the red and blue of the vessels are the code of anatomy books, as on the body map. Fine branches come from s08_tree.py and are drawn by rule."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + "/steps")
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates
from PIL import Image
from raster import raster, tree, shade, rays, fbm, threads, cells, spread

W = sys.argv[1]; SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0; T0 = time.time()
def tick(s): print("%6.1fs  %s" % (time.time() - T0, s), flush=True)
L = np.load(W + "/layout.npz"); NAMES = [str(n) for n in L["names"]]; SSET, POS, NOR, UV, ZONE, OBJ, VERT = (L[k] for k in ("sset", "pos", "nor", "uv", "zone", "obj", "vert")); PART = [n.replace("_lining", "") for n in NAMES]
SETS = ("skin", "lining", "vessels"); WALLS = ("left-ventricle", "right-ventricle", "interventricular-septum"); ATRIA_ = ("right-atrium-front", "right-atrium-back", "oval-fossa", "left-atrium", "left-auricle")
hx = lambda s: np.array([int(s[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)
def mix(a, b, t): t = np.asarray(t, np.float32); return a + (b - a) * (t[..., None] if t.ndim else t)
def blend(a, b, k): return tuple(x + (y - x) * (k[:, None] if x.ndim == 2 else k) for x, y in zip(a, b))          # color, height and roughness of one tissue running over into those of another
def ss(x, a, b): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)

# ---- fields of the shapes, read at points in mm
G = np.load(W + "/grid.npz"); GO, GH = G["o"], float(G["h"]); _F = {}
def field(n, p):
    if n not in _F: _F[n] = np.load(W + "/f_%s.npy" % n).astype(np.float32)
    return map_coordinates(_F[n], ((p - GO) / GH).T, order=1, mode="nearest")
def slope(n, p, e=0.8): return unit(np.stack([field(n, p + np.eye(3)[k] * e) - field(n, p - np.eye(3)[k] * e) for k in range(3)], 1)).astype(np.float32)
C = dict(np.load(W + "/courses.npz")); C["P_small-vein"] = np.load(W + "/small.npz")["P"]; TR = np.load(W + "/tree.npz"); CN = [str(n) for n in C["names"]]; MAIN = np.concatenate([C["P_" + n] for n in CN]); MR = np.concatenate([C["r_" + n] for n in CN]); MT = np.concatenate([unit(np.gradient(C["P_" + n], axis=0)) for n in CN]); MV = np.concatenate([[C["kind"][i] == "v"] * len(C["P_" + n]) for i, n in enumerate(CN)]); KM = cKDTree(MAIN); KIND = [(k, cKDTree(MAIN[k])) for k in (np.flatnonzero(MV == b) for b in (False, True))]
KA, KV = cKDTree(TR["Pa"]), cKDTree(TR["Pv"]); OV = np.load(W + "/cuts.npz")["oval"]
M0, AX, E1, E2 = (np.array(x) for x in ((26.1, -14.5, 474.6), (.493, -.754, -.433), (-.816, -.574, .071), (-.303, .318, -.898))); AX = AX / np.linalg.norm(AX)
VP = np.zeros((int(L["nv"]), 3)); VP[VERT.ravel()] = POS.reshape(-1, 3); _B = {}
def border(part, p):
    """how far it is to the edge where the outside of a part ends and its cut face begins"""
    if part not in _B:
        t = VERT[np.isin(OBJ, [i for i, q in enumerate(PART) if q == part]) & (ZONE == 0)]; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); e, c = np.unique(e, axis=0, return_counts=True); e = e[c == 1]; a, b = VP[e[:, 0]], VP[e[:, 1]]; _B[part] = cKDTree(np.concatenate([a + (b - a) * k for k in np.linspace(0, 1, 9)])) if len(e) else None
    return np.full(len(p), 99.0) if _B[part] is None else _B[part].query(p, distance_upper_bound=6.0, workers=-1)[0]
def dust(m, per=7.0):
    """points strewn evenly over some faces, `per` to a square millimeter, for ways to a surface"""
    t = POS[m].astype(float); A = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2; k = np.repeat(np.arange(len(t)), np.ceil(A * per).astype(int)); u, v = np.random.default_rng(3).random((2, len(k), 1)); s = np.sqrt(u); return cKDTree(np.concatenate([(1 - s) * t[k, 0] + s * (1 - v) * t[k, 1] + s * v * t[k, 2], t.reshape(-1, 3)]))
KW = cKDTree(POS[np.isin(OBJ, [i for i, q in enumerate(PART) if q in WALLS])].mean(1)); KL = dust(np.isin(OBJ, [i for i, q in enumerate(PART) if q.endswith("-valve")]))
def near_of(parts, zone): t = POS[np.isin(OBJ, [i for i, q in enumerate(PART) if parts(q)]) & (ZONE == zone)].astype(float); w = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (.34, .33, .33)]); return cKDTree(np.einsum("kv,nvc->nkc", w, t).reshape(-1, 3))
KO, KR, KC, KS = near_of(lambda q: q in ATRIA_, 0), near_of(lambda q: q in WALLS, 0), near_of(lambda q: q.endswith("-cords"), 0), dust(np.isin(OBJ, [i for i, q in enumerate(PART) if q == "papillary-muscles-left"]) & (ZONE == 2))          # outside of the atria, of the ventricles, the cords, the cut feet of the left papillary muscles
def ring_of(P, rgb, amount=.7): e = KL.query(P, distance_upper_bound=3.0, workers=-1)[0]; return mix(rgb, hx("#cf9c84"), amount * np.where(np.isfinite(e), ss(e, 2.2, 0.5), 0))
def fibres(p, n, deg=-41.0, R=38.0):
    """direction of the muscle fibers on the outside: a left-handed helix round the left ventricle's long axis, 41 degrees at its equator (measured)"""
    q = p - M0; h = q @ AX; q = q - h[:, None] * AX; rho = np.linalg.norm(q, axis=1)[:, None]; d = np.cross(AX, q) + R * np.tan(np.radians(deg)) * AX * np.where(rho > 0, 1, 1); d = d - (d * n).sum(1)[:, None] * n; return unit(d).astype(np.float32)

# ---- light: what the parts take from one another while they lie together, and the shade of each part's own folds
def shading():
    f = W + "/shade.npz"
    if os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(W + "/layout.npz"): return np.load(f)
    T, order, lo, hi, cut, first = tree(POS); ob = OBJ[order]; n = len(NAMES); base = {p: i for i, p in enumerate(dict.fromkeys(PART))}; pid = np.array([base[p] for p in PART]); same = pid[:, None] == pid[None]; res = {}
    WALL = {"left-ventricle", "right-ventricle", "interventricular-septum"}; coat = lambda p: "artery" in p or "cardiac-vein" in p or p == "coronary-sinus"; joined = [WALL, {"aorta", "arch-branches", "aortic-root", "aortic-sinuses"}, {"pulmonary-arteries", "pulmonary-root"}, {"left-atrium", "left-auricle"}, {"right-atrium-front", "right-atrium-back", "oval-fossa"}, {p for p in PART if coat(p)}]
    other = ~same
    for i, a in enumerate(PART):
        for j, b in enumerate(PART):
            if any(a in g and b in g for g in joined) or (a in WALL and (b == "surface-fat" or coat(b))) or (a == "surface-fat" and (b in WALL or coat(b))) or b.endswith("cords"): other[i, j] = False          # parts whose skins run on into each other draw no line between them; the vessels' own shade on the muscle is painted
    vp = np.zeros((int(L["nv"]), 3)); vn = np.zeros_like(vp); vo = np.zeros(len(vp), np.int64); vp[VERT.ravel()] = POS.reshape(-1, 3); np.add.at(vn, VERT.ravel(), NOR.reshape(-1, 3) * np.array([1, 1e-3, 1e-6])[np.repeat(ZONE, 3)][:, None]); vo[VERT.ravel()] = np.repeat(OBJ, 3); s = shade(T, ob, lo, hi, cut, first, vp, unit(vn).astype(float), vo, other, rays(48), 15.0, 0.15); res["near"] = np.clip(1 - 0.82 * s ** 1.1, 0.06, 1); t = VERT[np.isin(OBJ, [i for i, q in enumerate(PART) if q == "left-atrium"])]; i, j = np.r_[t[:, 0], t[:, 1], t[:, 2]], np.r_[t[:, 1], t[:, 2], t[:, 0]]; m = np.bincount(i, minlength=len(vp))
    for _ in range(3): res["near"] = np.where(m > 0, 0.5 * res["near"] + 0.5 * np.bincount(i, res["near"][j], len(vp)) / np.maximum(m, 1), res["near"])          # its triangles are long where it meets the fat: evened out, their shade shows no spikes
    skin = same.copy()
    for g in ({"right-atrium-back", "oval-fossa"}, {"left-atrium", "left-auricle"}, {"aorta", "arch-branches"}): q = np.array([p in g for p in PART]); skin |= q[:, None] & q[None]          # these never leave each other, so their skins shade each other too, and no line shows at their joint; the cut faces that touch in it do not
    for k, name in enumerate(SETS):
        m = SSET[OBJ] == k; S = int(L["px"][k] // 2); tri, b = raster(UV[m], S); on = tri >= 0; t = np.flatnonzero(m)[tri[on]]; w = b[on][:, :, None]; p = (POS[t] * w).sum(1).astype(float); nn = unit((NOR[t] * w).sum(1)).astype(float); a = np.ones((S, S), np.float32); a[on] = 1 - shade(T, ob, lo, hi, cut, first, p, nn, OBJ[t] + n * (ZONE[t] == 2), np.r_[skin, same], rays(40), 26.0, 0.05); res["ao_" + name] = spread(a, on)
    np.savez(f, **res); return res
SH = shading(); tick("shade")

# ---- tissues: each takes points, normals, texel size in mm and gives color, height in mm, roughness
def branches(P, rgb, h, px, dive=1.0, soft=None):
    """the fine coronary tree, raised a little, some stretches under the muscle's skin; a contact shade beside the wider ones"""
    fade = np.clip(0.86 + 0.42 * fbm(P, 9.0, 31, 2), 0.35, 1) * dive
    for K, R, seed, lo_, hi_ in ((KV, TR["rv"], 61, hx("#26407f"), hx("#5b80bf")), (KA, TR["ra"], 62, hx("#a9241c"), hx("#e8604a"))):
        d, i = K.query(P, distance_upper_bound=2.5, workers=-1); ok = np.isfinite(d); d = np.where(ok, d, 9.0).astype(np.float32); r = np.where(ok, R[np.minimum(i, len(R) - 1)], 0.1).astype(np.float32) * (1 + 0.10 * fbm(P, 3.0, seed, 2)); cov = np.clip((r - d) / px + 0.5, 0, 1) * fade; dome = np.sqrt(np.clip(1 - (d / (r * 1.1 + 0.3 * px)) ** 2, 0, 1)); big = ss(r, 0.16, 0.5)
        rgb = rgb * (1 - (0.30 * big * np.exp(-(np.maximum(d - r, 0) / (0.35 + 0.5 * r)) ** 2) * fade)[:, None]); rgb = mix(rgb, mix(lo_, hi_, 0.25 + 0.75 * dome ** 2), cov * (0.82 + 0.18 * big)); h = h + cov * dome * r * 0.5
    return rgb, h
def muscle(P, N, px, bed=True):
    d = fibres(P, N); t1, t2 = threads(P, d, 0.75, 9.0, 11), threads(P, d, 2.6, 26.0, 12); slow = fbm(P, 17.0, 13, 3); patch = fbm(P, 6.0, 14, 3); tone = np.clip(0.5 + 0.20 * slow + 0.10 * patch + 0.17 * t1 + 0.14 * t2, 0, 1); rgb = mix(mix(hx("#6e1a11"), hx("#992f22"), ss(tone, 0, .55)), hx("#bd4c37"), ss(tone, .5, 1.05)); rgb = mix(rgb, hx("#c4806c"), 0.16 * ss(t1 + 0.5 * patch, 0.6, 1.5)); rgb = mix(rgb, hx("#a86a5c"), 0.12 * ss(fbm(P, 11.0, 15, 3), 0.05, 0.9)); h = 0.045 * t1 + 0.07 * t2
    if bed: dm, i = KM.query(P, distance_upper_bound=7.0, workers=-1); ok = np.isfinite(dm); e = np.where(ok, dm - MR[np.minimum(i, len(MR) - 1)], 9.0).astype(np.float32); big = np.where(ok, ss(MR[np.minimum(i, len(MR) - 1)], .35, 1.2), 0); rgb = rgb * (1 - 0.14 * big * np.exp(-(np.maximum(e, 0) / 1.1) ** 2))[:, None]          # a soft shade beside the large vessels; their beds are plain muscle
    rgb, h = branches(P, rgb, h, px); rgb = ring_of(P, rgb, .85) if bed else rgb; return rgb.astype(np.float32), h, 0.50 + 0.06 * patch - 0.04 * t1
def lobules(Q):
    """fat's own pattern, the same at every depth: small lobes inside larger ones, 0 in the creases to 1 in the middles"""
    c1, c2, c3 = cells(Q, 9.6, 1), cells(Q, 4.8, 2), cells(Q, 2.1, 3); return np.sqrt(c1[:, 0]), np.sqrt(c2[:, 0]), np.sqrt(c3[:, 0]), c1[:, 2], c2[:, 2], c3[:, 2]
def yellow(P, N, l1, l2, l3, n1, n2, n3):
    """pale gold, deeper and browner in the creases, with a few hair vessels"""
    tone = 0.40 * l1 + 0.38 * l2 + 0.22 * l3; slow = fbm(P, 15.0, 21, 3); y = mix(mix(hx("#b3743a"), hx("#e2b566"), ss(tone, 0.08, 0.55)), hx("#f4e1ab"), ss(tone, 0.56, 1.0)); y = y * (1 + 0.06 * slow + 0.10 * (n2 - .5) + 0.07 * (n3 - .5) + 0.06 * (n1 - .5))[:, None] * mix(np.ones(3, np.float32), np.array([1.02, .955, .86], np.float32), ss(slow + 0.6 * (n1 - .5), 0, .9))
    hair = np.abs(threads(P, unit(np.cross(N, np.array([.3, .5, .8]))).astype(np.float32), 1.1, 5.0, 23)); return mix(y, hx("#b0442c"), 0.34 * ss(hair, 0.06, 0.0) * ss(fbm(P, 8.0, 24, 2), -.1, .5))
def fat(P, N, px):
    t = np.maximum(field("Dv", P), 0); g = slope("Dv", P); Q = P - g * t[:, None]; L_ = lobules(P - g * (t * ss(np.abs((N * g).sum(1)), 0.1, 0.6))[:, None]); l1, l2, l3 = L_[:3]; y = yellow(P, N, *L_); hy = 0.55 * l1 + 0.40 * l2 + 0.12 * l3; m, hm, rm = muscle(Q, g, px, False); mid = 0.5 * l2 + 0.5 * l3          # on the steep side of a bank the lobes are those of the place itself: one pattern for every depth would run down it as steps
    q = fbm(Q, 5.0, 25, 3); a = ss(t + 0.35 * (mid - 0.6) + 0.12 * q, 0.10, 1.0) * ss(t, 0.02, 0.30) * ss(border("surface-fat", P), 0.0, 0.9); y = mix(y, hx("#f0d9bb"), 0.45 * np.exp(-t / 0.55)); rgb, h = mix(m, y, a), hm * (1 - a) + (hy - 0.6) * a          # where the sheet runs out the muscle shows through it, and at its edge nothing is left of the fat
    dm, i = KM.query(P, distance_upper_bound=6.0, workers=-1); j = np.flatnonzero(np.isfinite(dm)); i = i[j]; e = field("cor", P[j]); k = ss(e + 0.18 * q[j] + 0.25 * (0.6 - mid[j]), 0.75, 0.05); D = unit(MT[i] - (MT[i] * N[j]).sum(1)[:, None] * N[j]).astype(np.float32)          # it runs out onto the vessels in the same way
    for v in (False, True): u = np.flatnonzero((MV[i] == v) & (k > 0)); (rgb.__setitem__(j[u], mix(rgb[j[u]], pipe(P[j[u]], N[j[u]], D[u], v, 81 if v else 71)[0], k[u].astype(np.float32))) if len(u) else None)
    return rgb, h, 0.46 + 0.06 * (1 - l2)
def pipe(P, N, D, blue, seed):
    """the wall of a vessel: fibers along and around it, soft changes of tone, paler threads of loose tissue on it"""
    A = unit(np.cross(N, D)).astype(np.float32); al, ar = threads(P, D, 0.55, 6.0, seed), threads(P, A, 0.42, 3.4, seed + 1); al2 = threads(P, D, 1.8, 16.0, seed + 2); slow = fbm(P, 9.0, seed + 3, 3); tone = 0.5 + 0.17 * slow + 0.12 * al + 0.10 * ar + 0.13 * al2; lo, mid, hi, film = (hx(c) for c in (("#223f78", "#3c66a6", "#6a90c6", "#b7c6df") if blue else ("#7c1b1a", "#b8362f", "#d9604f", "#eabbA6"))); rgb = mix(mix(lo, mid, ss(tone, -0.1, .5)), hi, ss(tone, .5, 1.15)); rgb = mix(rgb, film, 0.30 * ss(al + 0.7 * slow, 0.7, 1.7) + 0.16 * ss(ar + 0.6 * slow, 0.8, 1.7)); return rgb, 0.05 * al + 0.04 * ar + 0.05 * al2, 0.42 + 0.05 * slow
def rim(P, N, blue, seed):
    """where a vessel is cut: thick and pale, with fine rings"""
    g = threads(P, unit(np.cross(N, np.array([.2, .4, .9]))).astype(np.float32), 0.35, 2.0, seed); return mix(hx("#c4cfe2" if blue else "#e8b9a4"), hx("#e8edf5" if blue else "#f6dccb"), 0.5 + 0.3 * g), 0.02 * g, np.full(len(P), 0.42)
def coronary(P, N, px, blue, zone):
    t = field("Dv", P); i = KIND[bool(blue)][0][KIND[bool(blue)][1].query(P, workers=-1)[1]]; D = MT[i]; D = unit(D - (D * N).sum(1)[:, None] * N).astype(np.float32); rgb, h, ro = pipe(P, N, D, blue, 81 if blue else 71); rgb = mix(rgb, hx("#8a2a20"), 0.30 * ss(t + 0.10 * fbm(P, 2.0, 45, 2), 0.90, 0.05)); h = 1.7 * h
    for z, q in ((2, rim(P, N, blue, 9)), (1, (np.tile(hx("#1c2d55" if blue else "#5a1210"), (len(P), 1)), 0 * h, ro))): m = zone == z; rgb[m], h[m] = q[0][m], q[1][m]
    return rgb, h, ro
def bundles(N, part):
    """the way the muscle bundles of an atrium run"""
    return unit(np.cross(N, unit(np.array((.8, .1, -.55))) if part in ("left-atrium", "left-auricle") else np.array((-.072, -.254, .965)))).astype(np.float32)
def atrium(P, N, part, px):
    """thin muscle over a wide space: the bundles inside show through as darker bands"""
    slow, patch = fbm(P, 15.0, 51, 3), fbm(P, 4.5, 52, 3); u = np.array((-.072, -.254, .965)); D = bundles(N, part); a = (1.1 * fbm(P, 13.0, 56, 2))[:, None]; D = unit(D * np.cos(a) + np.cross(N, D) * np.sin(a)).astype(np.float32); t1, t2 = threads(P, D, 0.7, 6.0, 53), threads(P, D, 2.2, 11.0, 54); ear = part == "left-auricle"
    if part == "right-atrium-front": w = (P - np.array((-29.0, -19.4, 502.3))) @ u; X, Y, Z = P.T * 0.001; w = w + 1.1 * np.sin(X * 260 + Z * 90) + 0.8 * np.sin(Y * 330 - X * 170 + 2) + 0.5 * np.sin(Z * 520 + Y * 210); ph = w / 4.3; band = np.abs(2 * (ph - np.floor(ph)) - 1); k = ss((P - np.array((-30, -35.5, 508))) @ np.array((-.25, -.965, -.06)), 0.5, 8.0); t2 = t2 * (1 - 0.4 * k) + (.35 - 0.9 * ss(band, .35, .9)) * k; ear = ss(P[:, 2], 480, 500) * ss(P[:, 0], -22, -8)
    tone = np.clip(0.53 + 0.17 * slow + 0.09 * patch + 0.09 * t1 + 0.10 * t2, 0, 1); rgb = mix(mix(hx("#8f3c30"), hx("#b65f4b"), ss(tone, 0, .55)), hx("#d88d73"), ss(tone, .5, 1.05)); rgb = mix(rgb, hx("#a9524c"), 0.35 * np.asarray(ear, np.float32) * (0.6 + 0.4 * patch)); rgb = mix(rgb, hx("#dcb0a0"), 0.42 * ss(fbm(P, 11.0, 55, 3) + 0.15 * t1, -0.1, 0.9)); h = 0.03 * t1 + 0.06 * t2; rgb, h = small_vessels(P, rgb, h, px, "atria"); return rgb, h, 0.50 + 0.05 * patch
def small_vessels(P, rgb, h, px, key):
    """fine vessels on the atria and on the walls of the great vessels, grown over their surfaces by the same rule as the coronary tree"""
    f = W + "/vasa.npz"
    if not os.path.exists(f): return rgb, h
    Z = np.load(f)
    for k, lo_, hi_ in (("v", "#3a4a80", "#6b80b4"), ("a", "#a5302a", "#d85c4a")):
        if key + "_P" + k not in Z: continue
        K = cKDTree(Z[key + "_P" + k]); R = Z[key + "_r" + k]; d, i = K.query(P, distance_upper_bound=2.0, workers=-1); ok = np.isfinite(d); d = np.where(ok, d, 9.0); r = np.where(ok, R[np.minimum(i, len(R) - 1)], .1); cov = np.clip((r - d) / px + .5, 0, 1) * np.clip(.75 + .5 * fbm(P, 7.0, 91, 2), .25, 1); dome = np.sqrt(np.clip(1 - (d / (r * 1.1 + .3 * px)) ** 2, 0, 1)); rgb = mix(rgb, mix(hx(lo_), hx(hi_), dome ** 2), (0.72 * cov).astype(np.float32)); h = h + cov * dome * r * .6
    return rgb, h
def lining(P, N, part, px, ao):
    """the smooth inner skin: thin over the ridges of the ventricles, thicker and paler in the atria and on the way out"""
    slow, patch = fbm(P, 12.0, 101, 3), fbm(P, 3.6, 102, 3); vent = part in ("left-ventricle", "right-ventricle", "interventricular-septum") or part.startswith("papillary"); a = AX if vent else np.array((-.07, -.25, .96)); D = unit(a - (N @ a)[:, None] * N).astype(np.float32); t1, t2 = threads(P, D, 0.6, 6.0, 103), threads(P, D, 1.7, 14.0, 104); high = ss(ao, 0.45, 0.95)
    if vent: tone = 0.40 + 0.30 * high + 0.14 * slow + 0.17 * t2 + 0.11 * t1; rgb = mix(mix(hx("#631a16"), hx("#96362c"), ss(tone, .1, .55)), hx("#c0705c"), ss(tone, .5, 1.05)); out_ = np.exp(-(np.linalg.norm(P - np.array((12.0, -33.0, 494.0)), axis=1) / 17) ** 2) + np.exp(-(np.linalg.norm(P - np.array((14.0, -46.0, 500.0)), axis=1) / 13) ** 2); rgb = mix(rgb, hx("#d9a693"), np.clip(0.50 * out_ + 0.16 * ss(patch + slow, .2, 1.2), 0, .6).astype(np.float32))
    else: tone = 0.42 + 0.26 * high + 0.16 * slow + 0.10 * t2 + 0.07 * t1; rgb = mix(mix(hx("#8a4036"), hx("#bd7360"), ss(tone, .1, .6)), hx("#e0ad98"), ss(tone, .55, 1.05)); rgb = mix(rgb, hx("#e6c7b6"), 0.30 * ss(fbm(P, 9.0, 105, 3), 0.0, 1.0))
    rgb = ring_of(P, rgb, .30)
    if not vent: q = P - OV[0]; e = (np.sqrt((q @ OV[2] / 7.0) ** 2 + (q @ OV[3] / 7.5) ** 2) - 1) * 7.25; k = np.abs(q @ OV[1]) < 11; rgb = mix(rgb, hx("#dba88f"), (0.40 * k * ss(e + 0.8 * slow, 0.0, -4.5)).astype(np.float32))          # the oval fossa: so thin that the light comes through a little, without a border
    h = (0.07 * t1 + 0.20 * t2) if vent else (0.05 * t1 + 0.09 * t2)
    if vent and not part.startswith("papillary"):          # the net of ridges (s07): dark between them, and each ridge a bundle of finer strands that part and join, by rule; not on the cut wall beside it
        u = np.stack([(P - M0) @ E1, (P - M0) @ E2, (P - M0) @ AX], 1); k = np.where(field("Clv", P) < field("Crv", P), ss(u[:, 2], 18, 42) * (1 - ss(u[:, 0], 4, 14) * ss(u[:, 2], 54, 34)), ss(u[:, 2], 26, 46) * ss((np.array((17.5, -42.8, 508.3)) - P) @ np.array((-.13, .59, .80)), 20, 36)); rise = -np.minimum(field("Clv", P), field("Crv", P)); k = k * ss(rise, -0.5, 0.1); t = 0.7 * fbm(P, 9.0, 172, 2); c = ss(np.abs(threads(P, (D * np.cos(t)[:, None] + np.cross(N, D) * np.sin(t)[:, None]).astype(np.float32), 2.6, 15.0, 171)), 0.02, 0.50)
        rgb = rgb * (1 - k * (0.40 * ss(rise, 1.4, 0.1) + 0.24 * (1 - c)))[:, None]; h = h + 0.50 * k * c * ss(rise, 0.1, 1.2)
    return rgb.astype(np.float32), h, 0.44 + 0.05 * patch
def papillary(P, N, part, px, zone, ao):
    """a muscle of the inside; sinewy at its tip, where the cords spring from it; its cut feet look like the rest of it"""
    rgb, h, ro = lining(P, N, part, px, ao); e = KC.query(P, distance_upper_bound=7.0, workers=-1)[0]; e = np.where(np.isfinite(e), e, 9); D = unit(AX - (N @ AX)[:, None] * N).astype(np.float32); g, g2 = threads(P, D, 0.5, 7.0, 161), threads(P, D, 1.5, 16.0, 162); rgb = rgb * (1 + 0.16 * g2)[:, None]; h = h + 0.26 * g2 + 0.06 * g; a = ss(e + 0.9 * g + 0.6 * g2, 3.4, 0.4); rgb = mix(rgb, mix(hx("#cfa38c"), hx("#ead6bf"), 0.5 + 0.4 * g), 0.75 * a)
    return rgb, h, ro
def cut_muscle(P, N, part):
    """cut wall: fibers seen end on and side on, their direction turning from skin to lining; a pale line at either edge"""
    dep = np.maximum(-field("Dv", P), 0); D = fibres(P, N, -41.0).astype(np.float32); D2 = fibres(P, N, 60.0); k = ss(dep, 1.0, 11.0)[:, None]; D = unit(D * (1 - k) + D2 * k).astype(np.float32); g1, g2, g3 = threads(P, D, 0.5, 3.6, 111), threads(P, D, 1.5, 9.0, 112), fbm(P, 0.9, 113, 2); tone = np.clip(0.45 + 0.20 * g1 + 0.20 * g2 + 0.10 * g3 + 0.10 * fbm(P, 9.0, 114, 2), 0, 1); rgb = mix(mix(hx("#5a1613"), hx("#8a2b23"), ss(tone, 0, .55)), hx("#b8584a"), ss(tone, .5, 1.05)); rgb = mix(rgb, hx("#d8a48f"), 0.35 * ss(g2 + g1, 1.0, 2.2)); return mix(rgb, hx("#992f22"), np.exp(-(border(part, P) / 0.8) ** 4).astype(np.float32)), 0.07 * g1 + 0.10 * g2, 0.46 + 0.04 * g3
def cut_atrium(P, N, part): g1, g2 = threads(P, unit(np.cross(N, np.array([.3, .4, .85]))).astype(np.float32), 0.45, 3.0, 121), fbm(P, 2.5, 122, 3); tone = np.clip(.5 + .22 * g1 + .2 * g2, 0, 1); return mix(mix(mix(hx("#93402f"), hx("#bf6a55"), ss(tone, 0, .6)), hx("#dda28b"), ss(tone, .55, 1)), hx("#b35c4a"), np.exp(-(border(part, P) / 0.6) ** 4).astype(np.float32)), 0.04 * g1, 0.38 + 0.03 * g2
def leaflet(P, N, part, px):
    """thin and half clear, pale cream; threads run in from the ring, the ring's edge is still pink"""
    c, ax, R = {"mitral-valve": ((23.5, -16.1, 474.4), (.493, -.754, -.433), 17.5), "tricuspid-valve": ((-3.5, -47.9, 459.4), (.73, -.67, -.11), 20.0), "aortic-valve": ((9.3, -27.7, 497.5), (-.56, -.07, .83), 9.7), "pulmonary-valve": ((17.5, -42.8, 508.3), (-.13, .59, .80), 12.3)}[part]; ax = unit(np.array(ax)); q = P - np.array(c); q = q - (q @ ax)[:, None] * ax; rho = np.linalg.norm(q, axis=1); D = q / (rho[:, None] + 1e-6); D = unit(D - (D * N).sum(1)[:, None] * N).astype(np.float32); arterial = part in ("aortic-valve", "pulmonary-valve"); D2 = unit(np.cross(N, D)).astype(np.float32)
    t1, t2 = threads(P, D2 if arterial else D, 0.45, 5.0, 131), threads(P, D, 1.3, 9.0, 132); slow = fbm(P, 6.0, 133, 3); tone = np.clip(.55 + .16 * slow + .13 * t1 + .14 * t2, 0, 1); rgb = mix(mix(hx("#c79f86"), hx("#e6cfb2"), ss(tone, 0, .55)), hx("#f7ecd9"), ss(tone, .5, 1.0)); e = KW.query(P, distance_upper_bound=4.0, workers=-1)[0]; e = np.where(np.isfinite(e), e, 9); rgb = mix(rgb, hx("#b56a58"), 0.75 * ss(e + 0.5 * slow, 3.0, 0.6)); return rgb.astype(np.float32), 0.03 * t1 + 0.04 * t2, 0.34 + 0.04 * slow
KIN = [("aorta", "arch-branches", "aortic-root", "aortic-sinuses"), ("pulmonary-arteries", "pulmonary-root")]; AXES = {}
def axis_of(part):
    """the direction each stretch of a tube runs in: the one its walls' normals avoid; pieces of one vessel share theirs, so that no line shows between them"""
    kin = next((k for k in KIN if part in k), (part,))
    if kin in AXES: return AXES[kin]
    m = np.flatnonzero(np.isin(OBJ, [i for i, p in enumerate(PART) if p in kin]) & (ZONE == 0)); c = POS[m].mean(1); e1, e2 = POS[m][:, 1] - POS[m][:, 0], POS[m][:, 2] - POS[m][:, 0]; n = np.cross(e1, e2); a = np.linalg.norm(n, axis=1); n = n / (a[:, None] + 1e-9); K = cKDTree(c); pick = np.arange(0, len(m), max(1, len(m) // 900)); A = np.zeros((len(pick), 3))
    for j, i in enumerate(pick): q = K.query_ball_point(c[i], 8.5); w, v = np.linalg.eigh((n[q] * a[q][:, None]).T @ n[q]); A[j] = v[:, 0]
    AXES[kin] = (cKDTree(c[pick]), A); return AXES[kin]
def great(P, N, obj, part, zone, px, ao):
    blue = part in ("superior-vena-cava", "inferior-vena-cava", "pulmonary-arteries", "pulmonary-root"); K, A = axis_of(part); d, i = K.query(P, k=5, workers=-1); ref = A[i[:, 0]]; w = 1 / (d + 1.0); s = np.sign((A[i] * ref[:, None]).sum(2)); D = (A[i] * (s * w)[:, :, None]).sum(1); D = unit(D - (D * N).sum(1)[:, None] * N).astype(np.float32); rgb, h, ro = pipe(P, N, D, blue, 95 if blue else 85); rgb, h = small_vessels(P, rgb, h, px, "blue" if blue else "red")
    on = np.flatnonzero(zone == 0); K_, to = (KO, "left-atrium") if "veins" in part else (KR, None) if part == "pulmonary-root" else (None, None)
    if K_ is not None and len(on):
        e = K_.query(P[on], distance_upper_bound=4.0, workers=-1)[0]; j = on[e < 3.5]; e = e[e < 3.5]
        if len(j): new = atrium(P[j], N[j], to, px) if to else muscle(P[j], N[j], px, False); k = 0.85 * ss(e + 0.20 * fbm(P[j], 5.0, 143, 2), 1.5, 0.05); rgb[j], h[j], ro[j] = blend((rgb[j], h[j], ro[j]), new, k)
    m = zone == 1; q = 0.5 + 0.3 * fbm(P, 7.0, 141, 3) + 0.1 * threads(P, D, 0.8, 8.0, 142); ins = mix(hx("#1f3866" if blue else "#6e1c1a"), hx("#4a70aa" if blue else "#b85446"), np.clip(q, 0, 1)); rgb[m] = ins[m]; h[m] *= 0.5
    if part == "aortic-sinuses": e = np.min([np.linalg.norm(P - (C["P_" + n][0] + k * unit(C["P_" + n][0] - C["P_" + n][2])), axis=1) / C["r_" + n][0] for n in ("left-main", "right-coronary") for k in (-3.6, -2.4, -1.2, 0.0, 1.2, 2.4)], 0); rgb = mix(rgb, hx("#d98a78"), (0.6 * np.exp(-((e - 1.12) / 0.10) ** 2)).astype(np.float32)); rgb = mix(rgb, hx("#2a0a0a"), ss(e, 1.02, 0.72).astype(np.float32))          # seen from inside, and from outside once the aorta is off
    m = np.flatnonzero(zone == 2)
    if len(m): r = rim(P[m], N[m], blue, 9); k = ss(border(part, P[m]), .25, .55); rgb[m] = mix(rgb[m], r[0], k); h[m] = r[1]; ro[m] = r[2]
    return rgb, h, ro

# ---- the three pictures
def picture(k):
    name = SETS[k]; S = int(L["px"][k] * SCALE); m = SSET[OBJ] == k; tri, b = raster(UV[m], S); on = tri >= 0; t = np.flatnonzero(m)[tri[on]]; w = b[on][:, :, None]; P = (POS[t] * w).sum(1).astype(np.float64); N = unit((NOR[t] * w).sum(1)).astype(np.float32); O, Z = OBJ[t], ZONE[t]; q = UV[m] * S; e = POS[m]; u, v = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; a2 = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2; a3 = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1).sum() / 2; ppm = float(np.sqrt(a2 / a3)); px = 1 / ppm
    ao = np.asarray(Image.fromarray(SH["ao_" + name]).resize((S, S), Image.BICUBIC))[on].copy()
    for o in np.unique(O):                                                        # no shade along the thin edge of the fat, nor in the hairline between two parts that touch
        j = np.flatnonzero(O == o); p = PART[o]
        if p.endswith("-cords"): ao[j] = 1
        if p == "surface-fat": ao[j] = 1 - (1 - ao[j]) * ss(field("Dv", P[j]), 0.2, 1.6)
        elif p in WALLS or p in ATRIA_: ao[j] = 1 - (1 - ao[j]) * np.where(Z[j] == 1, 1, ss(border(p, P[j]), 0.4, 2.2))
    rgb = np.zeros((len(P), 3), np.float32); h = np.zeros(len(P), np.float32); ro = np.full(len(P), .4, np.float32); wet = np.ones(len(P), np.float32)
    for j in (c for o in np.unique(O) for i in (np.flatnonzero(O == o),) for c in np.array_split(i, len(i) // 200000 + 1)):          # in pieces, to spare memory
        o = O[j[0]]; p = PART[o]
        def put(j, r): rgb[j], h[j], ro[j] = r
        if p in ("left-ventricle", "right-ventricle", "interventricular-septum"):
            q = j[Z[j] == 0]
            if len(q): put(q, muscle(P[q], N[q], px))
            q = j[Z[j] > 0]
            if len(q): a, b_ = lining(P[q], N[q], p, px, ao[q]), cut_muscle(P[q], N[q], p); deep = np.minimum(field("Clv", P[q]), field("Crv", P[q])); k = ss(deep + 0.25 * fbm(P[q], 2.5, 151, 2), 0.9, 1.7); n1, n2 = fbm(P[q], 2.6, 153, 3), fbm(P[q], 0.8, 154, 2); d = KS.query(P[q], distance_upper_bound=5.0, workers=-1)[0]; f_ = ss(np.where(np.isfinite(d), d, 9) + 0.9 * n1 + 0.4 * n2, 1.9, 0.2); b_ = (mix(b_[0], hx("#7a241c"), 0.65 * f_), b_[1] + 0.22 * n2 * f_, b_[2] + 0.10 * f_); put(q, blend(a, b_, np.maximum(k, 0.85 * f_))); wet[q] = 1 - 0.6 * f_          # where a foot stood: torn, rough muscle that runs out into the lining
        elif "atrium" in p or p in ("left-auricle", "oval-fossa"):
            q = j[Z[j] == 0]
            if len(q): put(q, atrium(P[q], N[q], p, px))
            q = j[Z[j] > 0]
            if len(q): a, b_ = lining(P[q], N[q], p, px, ao[q]), cut_atrium(P[q], N[q], p); k = ss(border(p, P[q]) + 0.2 * fbm(P[q], 2.0, 152, 2), 2.6, 1.6) * (Z[q] == 2); put(q, blend(a, b_, k))
        elif p == "surface-fat": put(j, fat(P[j], N[j], px))
        elif p.startswith("papillary"): put(j, papillary(P[j], N[j], p, px, Z[j], ao[j]))
        elif p.endswith("-valve"): put(j, leaflet(P[j], N[j], p, px))
        elif p.endswith("-cords"): put(j, (np.tile(hx("#efe2cb"), (len(j), 1)), 0 * h[j], ro[j]))
        elif name == "vessels": put(j, great(P[j], N[j], o, p, Z[j], px, ao[j]))
        elif p == "small-cardiac-veins": q = coronary(P[j], N[j], px, True, Z[j]); put(j, (mix(q[0], atrium(P[j], N[j], "right-atrium-front", px)[0], ss(cKDTree(np.load(W + "/veinends.npy")).query(P[j])[0], 8, 6) * ss(KO.query(P[j])[0], 1.7, 0.5)), *q[1:]))          # the front veins take on the color of the atrium where they enter its wall
        else: put(j, coronary(P[j], N[j], px, "vein" in p or p == "coronary-sinus", Z[j]))
    rgb = np.clip(rgb * (1 - (1 - ao)[:, None] * np.array([.22, .40, .42], np.float32)), 0, 1); full = lambda v, fill=0: (lambda im: spread((im.__setitem__(on, v), im)[1], on))(np.full((S, S) + v.shape[1:], fill, np.float32)); H = full(h); gx = np.zeros_like(H); gy = np.zeros_like(H); gx[:, 1:-1] = (H[:, 2:] - H[:, :-2]) * .5 * ppm; gy[1:-1] = (H[:-2] - H[2:]) * .5 * ppm
    nm = np.stack([-gx, -gy, np.ones_like(H)], 2); nm /= np.linalg.norm(nm, axis=2)[..., None]; nm = spread(nm, on); col, orm = full(rgb), np.stack([full(ao * wet), np.clip(full(ro), .2, .9), np.zeros((S, S), np.float32)], 2)
    im = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)); im(col).save(W + "/%s_color.png" % name); im(nm * .5 + .5).save(W + "/%s_normal.png" % name); im(orm).resize((S // 2, S // 2), Image.LANCZOS).save(W + "/%s_orm.png" % name); tick("%s: %d px, %.2f px per mm, %d texels" % (name, S, ppm, on.sum()))
if __name__ == "__main__":
    P = np.zeros((int(L["nv"]), 3)); N = np.zeros_like(P); P[VERT.ravel()] = POS.reshape(-1, 3); np.add.at(N, VERT.ravel(), NOR.reshape(-1, 3)); N = unit(N); F = np.zeros_like(P)
    for i, p in enumerate(PART):
        v = np.unique(VERT[OBJ == i])
        if p in ("left-ventricle", "right-ventricle", "interventricular-septum"): F[v] = fibres(P[v], N[v])
        elif "atrium" in p or p in ("left-auricle", "oval-fossa"): F[v] = bundles(N[v], p)
    np.savez(W + "/near.npz", near=SH["near"], fibre=F)
    for k in range(3): picture(k)
