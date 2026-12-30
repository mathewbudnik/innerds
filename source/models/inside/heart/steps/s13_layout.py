# Zones, normals and the picture layout: three pictures (skin 2048, lining 1536, vessels 1536). Writes layout.blend and, for the painter, layout.npz.
import sys; sys.path.insert(0, sys.argv[sys.argv.index("--") + 1]); from tl import *; from charts import charts, fair, pack, quality, _adj, _arr; import pickle
here, out = args()[:2]; bpy.ops.wm.open_mainfile(filepath=out + "/parts_a.blend"); O = bpy.data.objects; T0 = time.time(); D = pickle.load(open(out + "/dense.pkl", "rb"))
def tick(s):
    global T0; print("TIME %-34s %.1fs" % (s, time.time() - T0), flush=True); T0 = time.time()
WALL = ["left-ventricle", "right-ventricle", "interventricular-septum"]; CH = WALL + ["right-atrium-front", "right-atrium-back", "oval-fossa", "left-atrium", "left-auricle"]
VES = ["aorta", "arch-branches", "aortic-root", "aortic-sinuses", "pulmonary-root", "pulmonary-arteries", "superior-vena-cava", "inferior-vena-cava", "pulmonary-veins-left", "pulmonary-veins-right"]; LEAF = ["mitral-valve", "tricuspid-valve", "aortic-valve", "pulmonary-valve"]; CORD = ["mitral-cords", "tricuspid-cords"]; PAP = ["papillary-muscles-left", "papillary-muscles-right"]
COR = [o.name for o in O if o.type == "MESH" and o.name not in CH + VES + LEAF + CORD + PAP + ["surface-fat"]]
G = np.load(out + "/grid.npz"); go, gh = G["o"], float(G["h"]); Dv = np.load(out + "/f_Dv.npy").astype(np.float32); gr = np.gradient(Dv)
def at(a, p):
    q = np.clip((p - go) / gh, 0, np.array(a.shape) - 1.001); i = q.astype(int); f = q - i; r = 0
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1): r = r + a[i[:, 0] + x, i[:, 1] + y, i[:, 2] + z] * np.where(x, f[:, 0], 1 - f[:, 0]) * np.where(y, f[:, 1], 1 - f[:, 1]) * np.where(z, f[:, 2], 1 - f[:, 2])
    return r
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def tidy(z, f, v, k):                                                             # the border between two zones takes the shorter way round every triangle, so that it shows no teeth
    i, j, e = _adj(f); l = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1); own = 0.04 * (np.bincount(i, l, len(f)) + np.bincount(j, l, len(f))); rng = np.random.default_rng(3)
    for _ in range(k):
        s = np.stack([np.bincount(i, l * (z[j] == q), len(f)) + np.bincount(j, l * (z[i] == q), len(f)) + own * (z == q) for q in range(3)]); z = np.where(rng.random(len(f)) < 0.5, s.argmax(0), z)
    return z
def rim(o, v, f, lock):                                                           # the sharp edge of a cut wall is stepped in the dense shape: its points slide into an even line, by 0.8 mm at most
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); u = n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12); i, j, e = _adj(f); e = e[(u[i] * u[j]).sum(1) < 0.35]
    c = np.bincount(e.ravel(), minlength=len(v)); w = v.copy()
    for _ in range(2): e = e[(c[e] > 1).all(1)]; c = np.bincount(e.ravel(), minlength=len(v))          # chains only, no stray sharp edges
    q = (c == 2) & ~lock; mid = lambda x: np.stack([np.bincount(e[:, 0], x[e[:, 1], k], len(v)) + np.bincount(e[:, 1], x[e[:, 0], k], len(v)) for k in range(3)], 1)[q] / 2
    if not q.any(): return v
    for k in range(20): w[q] += (0.5 if k % 2 == 0 else -0.52) * (mid(w) - w[q])
    d = w - v; w = v + d * np.minimum(1, 0.8 / (np.linalg.norm(d, axis=1)[:, None] + 1e-9))
    for _ in range(6): m = np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]]); bad = (m * n).sum(1) < 0.15 * (n * n).sum(1); w[np.unique(f[bad])] = v[np.unique(f[bad])]
    print("  %s: %d points of its sharp edge slide by up to %.2f mm, zigzag %.2f -> %.2f mm" % (o.name, q.sum(), np.linalg.norm(w - v, axis=1).max(), np.linalg.norm(2 * (mid(v) - v[q]), axis=1).mean(), np.linalg.norm(2 * (mid(w) - w[q]), axis=1).mean())); setco(o, w * MM); return w
def even(o, v, f, z, b, lock):                                                    # the points along the border between two zones slide on the dense shape into an even line
    i, j, e = _adj(f); e = e[z[i] != z[j]]; c = np.bincount(e.ravel(), minlength=len(v)); q = (c == 2) & ~lock; w = v.copy(); t = f[q[f].any(1)]; n0 = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); turn = lambda x: (lambda s: np.linalg.norm(s[q] - 2 * x[q], axis=1).mean())(np.stack([np.bincount(e[:, 0], x[e[:, 1], k], len(v)) + np.bincount(e[:, 1], x[e[:, 0], k], len(v)) for k in range(3)], 1))
    if not q.any(): return v
    for k in range(24):
        s = np.stack([np.bincount(e[:, 0], w[e[:, 1], x], len(v)) + np.bincount(e[:, 1], w[e[:, 0], x], len(v)) for x in range(3)], 1); w[q] += (0.5 if k % 2 == 0 else -0.52) * (s[q] / 2 - w[q])
        if k % 6 == 5: w[q] = np.array([b.find_nearest(Vector(p * MM))[0] for p in w[q]]) * 1000
    p0 = w.copy()                                                                 # the dense shape's own sharp edges are stepped: at last the line leaves it, by half a millimeter at most
    for k in range(20): s = np.stack([np.bincount(e[:, 0], w[e[:, 1], x], len(v)) + np.bincount(e[:, 1], w[e[:, 0], x], len(v)) for x in range(3)], 1); w[q] += (0.5 if k % 2 == 0 else -0.52) * (s[q] / 2 - w[q])
    d = w - p0; w = p0 + d * np.minimum(1, 0.55 / (np.linalg.norm(d, axis=1)[:, None] + 1e-9))
    for _ in range(6): n1 = np.cross(w[t[:, 1]] - w[t[:, 0]], w[t[:, 2]] - w[t[:, 0]]); bad = (n1 * n0).sum(1) < 0.25 * (n0 * n0).sum(1); w[np.unique(t[bad])] = v[np.unique(t[bad])]
    print("  %s: %d border points slide by up to %.2f mm, their zigzag %.2f -> %.2f mm" % (o.name, q.sum(), np.linalg.norm(w - v, axis=1).max(), turn(v), turn(w))); setco(o, w * MM); return w
def outward(o):
    """every closed piece shows its face to the outside"""
    bm = bmesh.new(); bm.from_mesh(o.data); seen = set(); n = 0
    for f0 in bm.faces:
        if f0 in seen: continue
        st, grp = [f0], []; seen.add(f0)
        while st:
            x = st.pop(); grp.append(x)
            for e in x.edges:
                for y in e.link_faces:
                    if y not in seen: seen.add(y); st.append(y)
        c = sum((a.calc_center_median() for a in grp), Vector()) / len(grp)          # measured from the middle of the piece, so that it holds for open ones too
        if sum((a.verts[0].co - c).cross(a.verts[1].co - c).dot(a.verts[2].co - c) for a in grp) < 0: bmesh.ops.reverse_faces(bm, faces=grp); n += 1
    bm.to_mesh(o.data); bm.free(); return n
CN = {}; VT = [bvh(O[n]) for n in ("mitral-valve", "tricuspid-valve")]; AT = [bvh(O[n]) for n in ("right-atrium-front", "right-atrium-back", "left-atrium")]; two = np.concatenate([np.round(co(O[n]) * 1e5).astype(np.int64) for n in CH]); two = np.unique(two, axis=0, return_inverse=True, return_counts=True); two = dict(zip(CH, np.split(two[2][two[1].ravel()] > 1, np.cumsum([len(O[n].data.vertices) for n in CH])[:-1])))          # points that two parts share stay where they are
for o in [x for x in O if x.type == "MESH"]:
    n = o.name; cutv = np.zeros(0, int)
    if any(len(q.vertices) != 3 for q in o.data.polygons): bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free()
    if n in LEAF + CORD + PAP: k_ = outward(o); print("  %s: %d pieces turned face out" % (n, k_)) if k_ else None
    v, f, N, A, C = _arr(o); m = len(f)
    if n in D:
        fn, ff, fv, fz = D[n]; from mathutils.kdtree import KDTree
        b = BVHTree.FromPolygons(fv.tolist(), ff.tolist()); hit = [b.find_nearest(Vector(c * MM)) for c in C]; k = np.array([h[2] for h in hit]); zz = fz[ff[k]]; z = np.where(zz.max(1) > 1.5, 2, np.where(zz.max(1) != zz.min(1), 2 if n in VES else 1, zz.max(1))).astype(int)
        if n in VES: tv = KDTree(len(fv)); [tv.insert(q, i) for i, q in enumerate(fv)]; tv.balance(); zv = np.array([fz[tv.find(Vector(q * MM))[1]] for q in v])[f]; z = np.where(zv.max(1) != zv.min(1), 2, zv.max(1)).astype(int)          # a face from the outer to the inner edge is the cut
        if n in CH: z = np.round(np.median(fz[ff[k]], axis=1)).astype(int); z = tidy(z, f, v, 14); v = even(o, v, f, z, b, two[n]); v = rim(o, v, f, two[n]); v, f, N, A, C = _arr(o)
        if n in ("superior-vena-cava", "inferior-vena-cava", "pulmonary-veins-left", "pulmonary-veins-right"): k_ = np.flatnonzero(z == 2); z[[i for i in k_ if min(t.find_nearest(Vector(C[i] * MM))[3] for t in AT) < 0.002]] = 1          # where a vein opens into its atrium its rim is no cut
        if n in ("aorta", "arch-branches"): z[(np.abs(v[f][:, :, 2] - 571.2) < 0.02).all(1)] = 2
        if "cutf" in o.data.attributes: q = np.empty(m, np.int32); o.data.attributes["cutf"].data.foreach_get("value", q); z[q > 0] = 2; cutv = np.unique(f[q > 0])
        if n in ("aorta", "arch-branches"): cutv = np.union1d(cutv, np.flatnonzero(np.abs(v[:, 2] - 571.2) < 0.02))
    elif n in COR: z = np.empty(m, np.int32); o.data.attributes["fz"].data.foreach_get("value", z)
    elif n in ("aortic-root", "aortic-sinuses"): q = np.empty(len(v), np.float32); o.data.attributes["zone"].data.foreach_get("value", q); q = q[f]; z = np.where(q.max(1) != q.min(1), 2, q.max(1)).astype(int); q = np.empty(m, np.int32); o.data.attributes["cutf"].data.foreach_get("value", q); z[q > 0] = 2
    elif n in PAP: q = np.empty(len(v), np.float32); o.data.attributes["zone"].data.foreach_get("value", q); z = tidy(np.where((q[f] > 1.5).sum(1) >= 2, 2, 1), f, v, 14)
    else: z = np.full(m, 0)
    # one normal for each point and zone; from the dense shape where there is one
    key = f.ravel() * 3 + np.repeat(np.ones_like(z) if n in PAP else z, 3); uq, inv = np.unique(key, return_inverse=True); p = v[f]; e1 = unit(np.roll(p, -1, 1) - p); e2 = unit(np.roll(p, 1, 1) - p); ang = np.arccos(np.clip((e1 * e2).sum(2), -1, 1)).ravel(); base = np.zeros((len(uq), 3)); np.add.at(base, inv, np.repeat(N, 3, 0) * ang[:, None]); base = unit(base)
    if n in D:
        many = np.bincount(np.unique(key) // 3, minlength=len(v)) > 1; corner = p.reshape(-1, 3); edge = many[f.ravel()]; first = np.unique(inv, return_index=True)[1]; q = np.zeros((len(uq), 3)); smp = np.where((edge & ~np.isin(f.ravel(), cutv))[:, None], 0.72 * corner + 0.28 * np.repeat(C, 3, 0), corner); do = np.zeros(len(corner), bool); do[first] = True; do |= edge
        def dn(x): h = b.find_nearest(Vector(x * MM)); t = ff[h[2]]; w = np.array(h[0]); a_, b_, c_ = fv[t]; v0, v1, v2 = b_ - a_, c_ - a_, w - a_; d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1; de = d00 * d11 - d01 * d01 + 1e-30; y = (d11 * d20 - d01 * d21) / de; w_ = (d00 * d21 - d01 * d20) / de; return fn[t[0]] * (1 - y - w_) + fn[t[1]] * y + fn[t[2]] * w_
        ix = np.flatnonzero(do); s = np.array([dn(smp[i]) for i in ix]); np.add.at(q, inv[ix], s); q = unit(q); good = ((q * base).sum(1) > 0.35) & ((uq % 3 != 2) | (n in WALL))
        base = np.where(good[:, None], q, base)
    if n in WALL: P_ = v[uq // 3]; m_ = (uq % 3 == 0) & (np.abs(at(Dv, P_)) < 0.9); g_ = unit(np.stack([at(a, P_[m_]) for a in gr], 1)); k_ = np.array([min(t.find_nearest(Vector(q * MM))[3] for t in VT) for q in P_[m_]]) * 1000; k_ = np.clip((5.0 - k_) / 2.5, 0, 1)[:, None]; base[m_] = unit(g_ * (1 - k_) + base[m_] * k_)          # the three parts share one skin: no edge shows where they meet; beside the valves, where the wall forms their seat, its own light counts
    if n in WALL:          # where lining and cut face run over into each other without an edge they share their light
        for i in np.flatnonzero(uq[1:] // 3 == uq[:-1] // 3):
            if uq[i] % 3 and base[i] @ base[i + 1] > 0.7: base[i] = base[i + 1] = unit(base[i] + base[i + 1])
    if n == "surface-fat":          # toward its thin edge the fat takes on the light of the muscle under it, so that no outline shows
        P_ = v[uq // 3]; t = at(Dv, P_); g_ = unit(np.stack([at(a, P_) for a in gr], 1)); u = np.clip((t - 0.15) / 1.1, 0, 1)[:, None]; u = u * u * (3 - 2 * u); base = unit(base * u + g_ * (1 - u) + 1e-6)
        Cr = np.load(out + "/f_cor.npy").astype(np.float32); t = at(Cr, P_); g_ = unit(np.stack([at(a, P_) for a in np.gradient(Cr)], 1)); u = np.clip((t + 0.05) / 0.9, 0, 1)[:, None]; u = u * u * (3 - 2 * u); base = unit(base * u + g_ * (1 - u) + 1e-6)          # and of the vessels it runs out onto
    CN[n] = [p.reshape(-1, 3), np.repeat(z, 3), base[inv]]; a = o.data.attributes.get("fz") or o.data.attributes.new("fz", "INT", "FACE"); a.data.foreach_set("value", z.astype(np.int32)); print("  %-34s %6d triangles, zones %s" % (n, m, np.bincount(z, minlength=3)))
q = np.concatenate([np.c_[np.round(p / 0.004), z] for p, z, _ in CN.values()]).astype(np.int64); own = np.repeat(np.arange(len(CN)), [len(x[1]) for x in CN.values()]); q -= q.min(0); q = (q[:, 0] * (q[:, 1].max() + 1) + q[:, 1]) * (q[:, 2].max() + 1) * 3 + q[:, 2] * 3 + q[:, 3]; _, k = np.unique(q, return_inverse=True); al = np.concatenate([x[2] for x in CN.values()]); lo, hi = np.full(k.max() + 1, 999), np.zeros(k.max() + 1, int); np.minimum.at(lo, k, own); np.maximum.at(hi, k, own); s = np.zeros((k.max() + 1, 3)); np.add.at(s, k, al); two = ((lo != hi)[k]) & (q % 3 < 2); al[two] = unit(s[k])[two]; print("  %d corners lie on a cut that two parts share: there both take the same light" % two.sum())
P_ = np.concatenate([x[0] for x in CN.values()]); names_ = list(CN); j = np.flatnonzero((np.isin(own, [names_.index("right-atrium-front"), names_.index("right-atrium-back")]) & (np.concatenate([x[1] for x in CN.values()]) == 0)).reshape(-1, 3).all(1)); j = (j[:, None] * 3 + np.arange(3)).ravel(); _, first, g_ = np.unique(k[j], return_index=True, return_inverse=True); ng, pg = al[j][first], P_[j][first]; e = np.unique(np.sort(np.concatenate([g_.reshape(-1, 3)[:, c] for c in ((0, 1), (1, 2), (2, 0))]), 1), axis=0)          # beside the cut of the right atrium lie slivers: the light is evened out over them, so that no line shows in the shine
c_, n_ = np.load(out + "/cuts.npz")["crest"]; e = e[(ng[e[:, 0]] * ng[e[:, 1]]).sum(1) > .85]; w = np.exp(-(np.linalg.norm(pg[e[:, 0]] - pg[e[:, 1]], axis=1) / 1.1) ** 2)[:, None]; f_ = np.clip(1.5 - np.abs((pg - c_) @ (n_ / np.linalg.norm(n_))) / 3, 0, 1)[:, None]; old = ng.copy()
for _ in range(12): s, t_ = ng.copy(), np.ones((len(ng), 1)); np.add.at(s, e[:, 0], w * ng[e[:, 1]]); np.add.at(s, e[:, 1], w * ng[e[:, 0]]); np.add.at(t_, e[:, 0], w); np.add.at(t_, e[:, 1], w); ng = unit(ng * (1 - f_) + s / t_ * f_)
al[j] = ng[g_]; print("  the light beside the cut of the right atrium turns by up to %.1f degrees" % np.degrees(np.arccos(np.clip((old * ng).sum(1), -1, 1))).max()); i = 0
for n, (p, z, _) in CN.items(): a = O[n].data.attributes.new("cn", "FLOAT_VECTOR", "CORNER"); a.data.foreach_set("vector", al[i:i + len(z)].astype(np.float32).ravel()); i += len(z)
tick("zones and normals")
sets = {"skin": [], "lining": [], "vessels": []}
for n in CH + ["surface-fat"] + COR + VES + PAP + LEAF + CORD:
    o = O[n]
    if n in COR: sets["skin"].append(o); continue
    if n in CORD: sets["lining"].append(o); (o.data.uv_layers.get("bake") or o.data.uv_layers.new(name="bake")); continue
    z = np.empty(len(o.data.polygons), np.int32); o.data.attributes["fz"].data.foreach_get("value", z); zone = (z > 0).astype(int) if n in CH else (z if n in VES else None); L = charts(o, dev=62, zone=zone, most=110 if n == "surface-fat" else 40, small=0.002 if n == "surface-fat" else 0.02); fair(o, L)
    if n in CH:
        b = dup(o, n + "_lining")
        for ob, keep in ((o, 0), (b, 1)):
            bm = bmesh.new(); bm.from_mesh(ob.data); bm.faces.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[x for x in bm.faces if zone[x.index] != keep], context="FACES"); bm.to_mesh(ob.data); bm.free()
        sets["skin"].append(o); sets["lining"].append(b)
    else: sets["skin" if n == "surface-fat" else "vessels" if n in VES else "lining"].append(o)
tick("charts")
PX = {"skin": 2048, "lining": 1536, "vessels": 1536}
def uvs(o, f=None):
    l = o.data.uv_layers["bake"]; a = np.empty(len(l.uv) * 2, np.float32); l.uv.foreach_get("vector", a); a = a.reshape(-1, 2)
    if f: a = f(a).astype(np.float32); l.uv.foreach_set("vector", a.ravel())
    return a
for k, mg in (("skin", 0.0026), ("lining", 0.005), ("vessels", 0.005)):
    obs = [o for o in sets[k] if o.name not in CORD]; pack(obs, mg); q = quality(obs, PX[k]); print("SET", k, PX[k], "%d objects, area %.0f mm2" % (len(obs), sum(sum(p.area for p in o.data.polygons) for o in obs) * 1e6), {x: round(float(y), 3) for x, y in q.items()}, flush=True)
for o in sets["lining"]:                                                          # the cords are too thin for a picture of their own: they share a strip along the edge
    if o.name not in CORD: uvs(o, lambda a: a * np.array([1.0, 0.972]))
for n in CORD: o = O[n]; v = co(o); li = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get("vertex_index", li); w = v[li]; w = (w - v.min(0)) / (v.max(0) - v.min(0)); uvs(o, lambda a: np.stack([0.01 + 0.46 * w[:, 0] + (0.5 if n[0] == "t" else 0), 0.980 + 0.014 * w[:, 2]], 1))
R = {k: [] for k in ("pos", "nor", "uv", "zone", "obj", "vert")}; names, sset, off = [], [], 0
for s, k in enumerate(("skin", "lining", "vessels")):
    for o in sets[k]:
        v, f, N, A, C = _arr(o); cn = np.empty(len(f) * 9, np.float32); o.data.attributes["cn"].data.foreach_get("vector", cn); z = np.empty(len(f), np.int32); o.data.attributes["fz"].data.foreach_get("value", z)
        R["pos"].append(v[f].astype(np.float32)); R["nor"].append(cn.reshape(-1, 3, 3)); R["uv"].append(uvs(o).reshape(-1, 3, 2)); R["zone"].append(z); R["obj"].append(np.full(len(f), len(names))); R["vert"].append(f + off); off += len(v); names.append(o.name); sset.append(s)
np.savez(out + "/layout.npz", names=np.array(names), sset=np.array(sset), px=np.array([PX[k] for k in ("skin", "lining", "vessels")]), nv=off, **{k: np.concatenate(v) for k, v in R.items()}); bpy.ops.wm.save_as_mainfile(filepath=out + "/layout.blend"); tick("saved"); print("TOTAL %d triangles, %d objects, coronary parts %s" % (sum(len(x) for x in R["zone"]), len(names), COR))
