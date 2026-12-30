# All 33 parts in one file: thinned out, with their zones (outside, lining, cut), normals of the dense shapes, and one picture layout of their own.
import sys; sys.path.insert(0, sys.argv[sys.argv.index("--") + 1]); from tl import *; from vox import *; from charts import charts, unwrap, pack, quality, _adj; import json
here, out = args()[:2]; bpy.ops.wm.read_factory_settings(use_empty=True); O = bpy.data.objects; T0 = time.time()
def tick(s):
    global T0; print("TIME %-34s %.1fs" % (s, time.time() - T0), flush=True); T0 = time.time()
def take(f, want):
    with bpy.data.libraries.load(out + "/" + f) as (a, b): b.objects = [n for n in a.objects if want(n)]
    for o in b.objects: bpy.context.scene.collection.objects.link(o)
    return list(b.objects)
take("walls.blend", lambda n: n in ("LV_wall", "RV_wall", "septum")); take("veins.blend", lambda n: True); take("aorta.blend", lambda n: n == "aorta"); take("clear.blend", lambda n: n[-2:] in ("_0", "_1", "_2") or n.endswith("-cords") or n.startswith("papillary_muscle_of")); bpy.context.view_layer.update()
def join_(names, name):
    for x in bpy.context.view_layer.objects: x.select_set(False)
    obs = [O[n] for n in names]; [x.select_set(True) for x in obs]; bpy.context.view_layer.objects.active = obs[0]
    if len(obs) > 1: bpy.ops.object.join()
    obs[0].name = name; return obs[0]
G = np.load(out + "/grid.npz"); go, gh = G["o"], float(G["h"]); F = {}
def field(n):
    if n not in F: F[n] = np.load(out + "/f_%s.npy" % n).astype(np.float32)
    return F[n]
def at(n, p):                                                                     # a field of s07, read at points in mm
    a = field(n); q = np.clip((p - go) / gh, 0, np.array(a.shape) - 1.001); i = q.astype(int); f = q - i; r = 0
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1): r = r + a[i[:, 0] + x, i[:, 1] + y, i[:, 2] + z] * np.where(x, f[:, 0], 1 - f[:, 0]) * np.where(y, f[:, 1], 1 - f[:, 1]) * np.where(z, f[:, 2], 1 - f[:, 2])
    return r
def faces_(o): n = len(o.data.polygons); f = np.empty(n * 3, np.int64); o.data.polygons.foreach_get("vertices", f); return f.reshape(-1, 3)
def attr(o, n): a = np.empty(len(o.data.vertices), np.float32); o.data.attributes[n].data.foreach_get("value", a); return a
def put(o, n, x): a = o.data.attributes.get(n); (a and o.data.attributes.remove(a)); o.data.attributes.new(n, "FLOAT", "POINT").data.foreach_set("value", np.asarray(x, np.float32))
def relax(o, it, w):                                                              # smoothing that keeps the volume; w: how much, point by point
    v = co(o); e = np.empty(len(o.data.edges) * 2, np.int64); o.data.edges.foreach_get("vertices", e); e = e.reshape(-1, 2); n = len(v); i = np.r_[e[:, 0], e[:, 1]]; j = np.r_[e[:, 1], e[:, 0]]; d = np.bincount(i, minlength=n)[:, None]
    for k in range(it * 2): m = np.stack([np.bincount(i, v[j, c], n) for c in range(3)], 1) / d; v = v + (0.5 if k % 2 == 0 else -0.52) * w[:, None] * (m - v)
    setco(o, v)
DENSE = {}
def thin(o, target, src=None):
    """keep the dense shape for its normals and zones, then thin the mesh out"""
    d = dup(src or o, "dense_" + o.name); me = d.data; n = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("normal", n); DENSE[o.name] = (bvh(d), n.reshape(-1, 3), faces_(d), co(d), attr(d, "zone")); bpy.data.objects.remove(d, do_unlink=True); a = o.data.attributes.get("zone"); o.data.attributes.remove(a)
    if len(o.data.polygons) > target: apply(o, "DECIMATE", ratio=target / len(o.data.polygons))
    apply(o, "TRIANGULATE") if any(len(p.vertices) > 3 for p in o.data.polygons) else None
    smooth(o)
RIMS = {}
def part(o, fn, a, b, flat=None):
    """cut a thinned shape in two where fn (mm) is zero, a where it is negative; both pieces keep the very same points along the cut, so that no line shows while they lie together. flat: the cut's normal, if it is a plane"""
    bm = bmesh.new(); bm.from_mesh(o.data); L = bm.verts.layers.float.new("s"); s = fn(co(o) * 1000); s[np.abs(s) < 0.05] = 0
    for v, x in zip(bm.verts, s): v[L] = x
    for e in list(bm.edges):
        x, y = e.verts[0][L], e.verts[1][L]
        if x * y < 0: bmesh.utils.edge_split(e, e.verts[0], x / (x - y))[1][L] = 0
    for f in list(bm.faces):
        z = [v for v in f.verts if v[L] == 0]
        if len(f.verts) > 3 and len(z) == 2: bmesh.utils.face_split(f, *z)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3]); side = {f: sum(v[L] for v in f.verts) > 0 for f in bm.faces}; seen, crumbs = set(), []
    for f0 in bm.faces:                                                           # a crumb cut off from its piece goes to the other one
        if f0 in seen: continue
        st, grp = [f0], []; seen.add(f0)
        while st:
            x = st.pop(); grp.append(x)
            for e in x.edges:
                for y in e.link_faces:
                    if y not in seen and side[y] == side[f0]: seen.add(y); st.append(y)
        if len(grp) < 0.005 * len(bm.faces): crumbs += grp
    for x in crumbs: side[x] = not side[x]
    keep = [side[f] for f in bm.faces]; cl = bm.faces.layers.int.get("cutf") or bm.faces.layers.int.new("cutf")
    for n, k in ((a, False), (b, True)):
        if n is None: continue
        c = bm.copy(); c.faces.ensure_lookup_table(); cl = c.faces.layers.int["cutf"]; bmesh.ops.delete(c, geom=[c.faces[i] for i, q in enumerate(keep) if q != k], context="FACES"); L_ = loops_of(c); RIMS[n] = [np.array([tuple(v.co) for v in {v for e in g for v in e.verts}]) * 1000 for g in L_]; old = set(c.faces)
        if flat is not None: bmesh.ops.triangle_fill(c, use_beauty=True, edges=[e for g in L_ for e in g], normal=Vector(flat))
        else: bmesh.ops.triangulate(c, faces=bmesh.ops.bridge_loops(c, edges=[e for g in L_ for e in g])["faces"])
        for f in c.faces:
            if f not in old: f[cl] = 1
        bmesh.ops.recalc_face_normals(c, faces=c.faces); d = dup(o, n); c.to_mesh(d.data); c.free(); smooth(d); q = stats(d); print("  %s: %d edges round the cut in %d loops" % (n, sum(map(len, L_)), len(L_)))
    bm.free()
def loops_of(bm):
    left = {e for e in bm.edges if e.is_boundary}; L = []
    while left:
        st = [left.pop()]; g = [st[0]]
        while st:
            x = st.pop()
            for q in x.verts:
                for y in q.link_edges:
                    if y in left: left.remove(y); st.append(y); g.append(y)
        L.append(g)
    return L
# ---- the shut valves; their rims sit in an even ring of the walls, and nothing of a wall stands through a leaflet
from valves import Frame, heads
for v, k in (("mitral-valve", 2), ("tricuspid-valve", 3), ("aortic-valve", 3), ("pulmonary-valve", 3)): join_([v + "_%d" % i for i in range(k)], v)
def ss(x, a, b): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
def first(trees, p, d, far):                                                      # way along d to the first of several shapes, mm
    h_ = [t.ray_cast(Vector((p * MM).tolist()), Vector(d.tolist()), far * MM) for t in trees]; return min([x[3] * 1000 for x in h_ if x[0] is not None], default=np.inf)
tt = np.linspace(-np.pi, np.pi, 72, endpoint=False); SEAT = []
for n, c_, a_, ws in (("mitral-valve", (23.5, -16.1, 474.4), (.493, -.754, -.433), ("left-ventricle", "interventricular-septum")), ("tricuspid-valve", (-3.5, -47.9, 459.4), (.73, -.67, -.11), ("right-ventricle", "interventricular-septum"))):          # the axis points into the ventricle
    fr = Frame(c_, a_); o = O[n]; r_, t_, h_ = fr.loc(co(o) * 1000); even = lambda y: .25 * np.roll(y, 1) + .5 * y + .25 * np.roll(y, -1); round_ = lambda y: (lambda t: np.interp(t, np.r_[tt, np.pi], np.r_[y, y[0]])); edge = round_(even(np.array([r_[np.abs((t_ - a + np.pi) % (2 * np.pi) - np.pi) < .12].max() for a in tt])))
    setco(o, fr.pt(r_, t_, h_ + 0.7 * ss(edge(t_) - r_, 1.4, 0)) * MM); smooth(o)          # the leaflets' rim dips into the muscle
    top = lambda t, r, tr=bvh(o), fr=fr: np.array([first([tr], p, fr.a, 40) - 15 for p in fr.pt(r, t, np.full(len(t), -15.0))])          # height of the leaflets, seen from the atrium
    y = top(tt, edge(tt) - 0.35); k = np.isfinite(y); y = np.interp(tt, tt[k], y[k], period=2 * np.pi); y = np.median([np.roll(y, s) for s in (-2, -1, 0, 1, 2)], 0); SEAT.append((n, ws, fr, edge, round_(even(y)), top))
def seat(o, wall):
    for n, ws, fr, edge, rim, top in SEAT:
        if wall not in ws: continue
        v = co(o) * 1000; nv = np.empty(len(v) * 3); o.data.vertices.foreach_get("normal", nv); up_ = -(nv.reshape(-1, 3) @ fr.a); r_, t_, h_ = fr.loc(v); j = np.flatnonzero((r_ < edge(t_) + 4.0) & (np.abs(h_) < 9)); x = r_[j] - edge(t_[j]); l_ = rim(t_[j]); k = x < -0.35; y = top(t_[j][k], r_[j][k]); l_[k] = np.where(np.isfinite(y), y, l_[k])
        d = h_[j] - l_ - 0.5 + 1.11 * np.maximum(x + 0.9, 0); up = d * ss(d, 3.0, 1.5) * ss(x, -1.4, -.7) * ss(x, 1.6, .5) * ss(up_[j], .2, .6)          # below zero: above the line that the wall may reach here
        w = np.zeros(len(v)); w[j] = np.where(d < 0, -d * (d > -5), -up); setco(o, (v + fr.a * w[:, None]) * MM); print("  %s: the %s gives way at %d points (worst %.1f mm), comes up to the rim at %d" % (n, wall, (w > .1).sum(), w.max(), (w < -.1).sum()))
def crown(o):                                                                     # the muscle sleeve round the pulmonary trunk ends in one even line, without a horn
    fr = Frame((17.5, -42.8, 508.3), (-.13, .59, .80)); v = co(o) * 1000; r_, t_, h_ = fr.loc(v); j = np.flatnonzero((r_ > 10) & (r_ < 17) & (h_ > -4) & (h_ < 9)); da = np.abs((t_[j][None] - tt[:, None] + np.pi) % (2 * np.pi) - np.pi); y = np.array([h_[j][q < .07].max(initial=-4) for q in da]); k = np.exp(-0.5 * (np.arange(-12, 13) / 4) ** 2); sm = lambda y: np.convolve(np.r_[y[-12:], y, y[:12]], k / k.sum(), 'valid'); lim = np.minimum(y, sm(y)); lim = np.minimum(y, sm(lim) + .3)
    a, b = (np.interp(t_[j], np.r_[tt, np.pi], np.r_[q, q[0]]) for q in (y, lim)); x = h_[j] - b + 2.5; w = np.zeros(len(v)); w[j] = np.where(x > 0, x * (2.5 / (2.5 + np.maximum(a - b, 0)) - 1), 0) * ss(r_[j], 17, 15.5); setco(o, (v + fr.a * w[:, None]) * MM); print('  the sleeve round the trunk is drawn down by up to %.1f mm at %d points' % (-w.min(), (w < -.1).sum()))
# ---- walls of the ventricles
C = dict(np.load(out + "/courses.npz")); C["P_small-vein"] = np.load(out + "/small.npz")["P"]; CP = np.concatenate([C["P_" + str(n)] for n in C["names"]]); CR = np.concatenate([C["r_" + str(n)] for n in C["names"]])
def near_vessel(p):
    r = np.full(len(p), 99.0)
    for i in range(0, len(p), 4000): d = np.linalg.norm(p[i:i + 4000, None] - CP[None], axis=2) - CR[None]; r[i:i + 4000] = d.min(1)
    return r
OL = {k: x for k, x in np.load(out + "/outlet.npz").items()}          # the way out of the right ventricle, opened in s06: its face is lining
def lip(o, near):                                                                 # free edges as thin as a razor come ragged off the grid: they are evened out along their length
    v = co(o); N = np.empty(len(v) * 3); o.data.vertices.foreach_get("normal", N); N = N.reshape(-1, 3); b = bvh(o); w = np.zeros(len(v)); k = np.flatnonzero(near); h = [b.ray_cast(Vector(v[i] - N[i] * 2e-5), Vector(-N[i]), 0.003) for i in k]; w[k] = ss(np.array([9.0 if q[0] is None else q[3] * 1000 for q in h]), 2.0, 1.2); n = (w > .5).sum()
    e = np.empty(len(o.data.edges) * 2, np.int64); o.data.edges.foreach_get("vertices", e); e = e.reshape(-1, 2)
    for _ in range(4): np.maximum.at(w, e[:, 0], 0.85 * w[e[:, 1]]); np.maximum.at(w, e[:, 1], 0.85 * w[e[:, 0]])
    relax(o, 90, 0.95 * w); print("  %s: thin edges evened at %d points, by up to %.1f mm" % (o.name, n, 1000 * np.linalg.norm(co(o) - v, axis=1).max()))
def by_ring(o, wall):                                                             # the upper edge of a wall, along the ring of its valve
    v = co(o) * 1000; m = np.linalg.norm(v - (26.6, -50, 497.5), axis=1) < (14 if wall == "interventricular-septum" else 0)
    for n, ws, fr, edge, rim, top in SEAT:
        if wall in ws: r_, t_, h_ = fr.loc(v); m |= (r_ < edge(t_) + 6) & (r_ > edge(t_) - 5) & (np.abs(h_) < 10)
    return m
def level(o, z, b, e):                                                            # the edge of a cut comes stepped off the grid: near the coronary vessels it is smoothed into an even line, but mostly sideways, so that no groove shows along the seam while the heart is whole
    v = co(o); N = np.empty(len(v) * 3); o.data.vertices.foreach_get("normal", N); N = N.reshape(-1, 3) * ((z == 0) & (b == 0))[:, None]; i = np.r_[e[:, 0], e[:, 1]]; j = np.r_[e[:, 1], e[:, 0]]
    for _ in range(14): N = N + np.stack([np.bincount(i, N[j, c], len(v)) for c in range(3)], 1); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9
    q = np.flatnonzero(b > 0); h = np.zeros(len(v)); h[q] = ss(near_vessel(v[q] * 1000), 11, 8.5); relax(o, 260, 0.95 * np.minimum(1, 1.7 * b) * h); d = co(o) - v; d -= 0.65 * N * (d * N).sum(1)[:, None]; setco(o, v + d); print("  %s: the edge of the cut is leveled at %d points, by up to %.1f mm" % (o.name, (h * b > .1).sum(), 1000 * np.linalg.norm(d, axis=1).max()))
for n, name, cav, tg in (("LV_wall", "left-ventricle", ("Clv",), 15000), ("RV_wall", "right-ventricle", ("Crv",), 16500), ("septum", "interventricular-septum", ("Clv", "Crv"), 17000)):
    o = O[n]; o.name = name; apply(o, "TRIANGULATE"); v = co(o) * 1000; dv = at("Dv", v); c = np.min([at(k, v) for k in cav], 0); z = np.where(dv > -0.7, 0, np.where(c < 0.7, 1, 2)); q = np.clip(np.round((v * MM - OL["o"]) / OL["h"]).astype(int), 0, np.array(OL["v"].shape) - 1); z[(z == 2) & (OL["v"][tuple(q.T)] < 0.0007)] = 1; m = (z == 2) & (dv > -2.8); q = np.flatnonzero(m); z[q[near_vessel(v[q]) < 0.45]] = 0
    e = np.empty(len(o.data.edges) * 2, np.int64); o.data.edges.foreach_get("vertices", e); e = e.reshape(-1, 2); b = np.zeros(len(v)); k = z[e[:, 0]] != z[e[:, 1]]; b[e[k].ravel()] = 1
    for _ in range(4): np.maximum.at(b, e[:, 0], 0.8 * b[e[:, 1]]); np.maximum.at(b, e[:, 1], 0.8 * b[e[:, 0]])
    seat(o, name); relax(o, 45, np.where(z == 0, 1.0, 0.0) * (1 - b) + 0.0); relax(o, 7, np.where(z == 0, 0.4, 0.8)); level(o, z, b, e); seat(o, name); lip(o, by_ring(o, name)); relax(o, 2, 0.4 * (1 - b)); (crown(o) if name == "interventricular-septum" else None); relax(o, 12, 0.7 * ss(np.linalg.norm(co(o) * 1000 - (9, -8, 463), axis=1), 7, 3.5)); put(o, "zone", z); smooth(o); thin(o, tg); print("  %-26s %d triangles; outside %.0f%%, lining %.0f%%, cut %.0f%%" % (name, len(o.data.polygons), *(100 * (z == k).mean() for k in range(3))))
tick("walls")
# ---- atria and great vessels
K_ = np.load(out + "/cuts.npz"); flat_ = lambda p, n: (lambda v, p=np.array(p, float), n=np.array(n, float) / np.linalg.norm(n): (v - p) @ n); neck = flat_(*K_["neck"]); oc, of, o1, o2 = K_["oval"]
def oval(v): q = v - oc; return np.maximum((np.hypot(q @ o1 / 9.4, q @ o2 / 10.1) - 1) * 9.7, np.abs(q @ of - 2) - 9)
for n, tg in (("ra-whole", 18300), ("la-whole", 10800), ("aorta", 8600), ("trunk-whole", 6500)): thin(O[n], tg)
CV_ = np.load(out + "/caval.npz"); v = co(O["ra-whole"]) * 1000
for p, n in (CV_["svc"], CV_["ivc"]): d = (v - p) @ n; m = (np.abs(d) < 0.5) & (np.linalg.norm(v - p - d[:, None] * n, axis=1) < 16); v[m] -= d[m][:, None] * n; print("  %d points of a caval mouth laid flat" % m.sum())
setco(O["ra-whole"], v * MM); smooth(O["ra-whole"])
# the thin tip of the roof in front of the upper vena cava goes with the front piece: on the back one it would stand up like a horn
part(O["ra-whole"], lambda v: flat_(*K_["crest"])(v) + 3.3 * np.clip((v[:, 2] - 506.5) / 3.5, 0, 1) * np.clip((v[:, 0] + 22) / 5, 0, 1), "ra-back", "right-atrium-front", K_["crest"][1]); part(O["ra-back"], oval, "oval-fossa", "right-atrium-back"); part(O["la-whole"], lambda v: np.minimum(neck(v), v[:, 0] - 16), "left-atrium", "left-auricle", K_["neck"][1])
rn = np.array((-.13, .59, .80)); rn /= np.linalg.norm(rn); part(O["trunk-whole"], flat_(np.array((17.5, -42.8, 508.3)) + 6.5 * rn, rn), "pulmonary-root", "pulmonary-arteries", rn)
O["aorta"].name = "aorta-whole"; ZA = 512.2; part(O["aorta-whole"], lambda v: np.minimum(ZA - v[:, 2], -8 - v[:, 1]), "aorta", None, (0, 0, 1))
for a, b in (("ra-whole", ("right-atrium-front", "right-atrium-back", "oval-fossa")), ("la-whole", ("left-atrium", "left-auricle")), ("trunk-whole", ("pulmonary-root", "pulmonary-arteries")), ("aorta-whole", ("aorta",))): DENSE.update({n: DENSE["aorta" if a == "aorta-whole" else a] for n in b})
for n in ("ra-whole", "ra-back", "la-whole", "trunk-whole", "aorta-whole"): bpy.data.objects.remove(O[n], do_unlink=True)
for n in ("ra-whole", "la-whole", "trunk-whole"): del DENSE[n]
for n, tg in (("superior-vena-cava", 1500), ("inferior-vena-cava", 1100), ("pulmonary-veins-left", 1500), ("pulmonary-veins-right", 1500)): thin(O[n], tg)
tick("atria and vessels")
# the three branches of the arch are a part of their own: parted by a level plane just above the arch, both rims the same
ao = O["aorta"]; br = dup(ao, "arch-branches"); DENSE["arch-branches"] = DENSE["aorta"]
for o, up in ((ao, False), (br, True)):
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-7, plane_co=(0, 0, 0.5712), plane_no=(0, 0, -1.0 if up else 1.0), clear_outer=True); L = loops_of(bm); cen = [np.mean([v.co for e in g for v in e.verts], 0) for g in L]; done = set()
    for a in range(len(L)):
        if a in done: continue
        b = min((k for k in range(len(L)) if k != a and k not in done), key=lambda k: np.linalg.norm(cen[k] - cen[a])); done |= {a, b}; bmesh.ops.bridge_loops(bm, edges=L[a] + L[b])
    bmesh.ops.triangulate(bm, faces=bm.faces); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); print("  %s: %d rims joined, %d triangles, open edges %d" % (o.name, len(L) // 2, len(o.data.polygons), stats(o)["open"]))
def trim(o, p, n):                                                                # a cut end of a great vessel gets a flat, whole rim: thinned out, the ends came out ragged
    p, n = np.array(p, float), np.array(n, float) / np.linalg.norm(n); bm = bmesh.new(); bm.from_mesh(o.data); cl = bm.faces.layers.int.get("cutf") or bm.faces.layers.int.new("cutf"); g = [q for q in bm.faces if np.linalg.norm(np.array(q.calc_center_median()) * 1000 - p) < 22]; g = list({v for q in g for v in q.verts}) + list({e for q in g for e in q.edges}) + g
    bmesh.ops.bisect_plane(bm, geom=g, dist=1e-7, plane_co=p * MM, plane_no=n, clear_outer=True); L = [q for q in loops_of(bm) if max(abs((np.array(v.co) * 1000 - p) @ n) for e in q for v in e.verts) < 0.01]; new = bmesh.ops.bridge_loops(bm, edges=[e for q in L for e in q])["faces"]
    for q in new: q[cl] = 1
    bmesh.ops.triangulate(bm, faces=[q for q in bm.faces if len(q.verts) > 3]); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); print("  %s: flat rim at (%.0f %.0f %.0f) from %d loops, open edges %d" % (o.name, *p, len(L), stats(o)["open"]))
q = np.load(out + "/axes.npz")["rpa"]; q, n = q[-6], (q[-1] - q[-6]) / np.linalg.norm(q[-1] - q[-6]); trim(O["pulmonary-arteries"], q - 1.4 * n, n); n = np.array((0.76, 0.64, -0.13)); n /= np.linalg.norm(n); trim(O["pulmonary-arteries"], np.array((37, 6, 531.5)) - 1.4 * n, n)
q = co(ao) * 1000; q = q[q[:, 1] > 0]; k = q[:, 2] < q[:, 2].min() + 1.4; trim(ao, (*q[k, :2].mean(0), q[:, 2].min() + 1.4), (0, 0, -1))
# ---- valves and papillary muscles; the wall of the aortic root with its three sinuses, by rule round the cusps
pm = "papillary_muscle_of_heart_"
def solid_(o): bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5); bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0); bmesh.ops.triangulate(bm, faces=bm.faces); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free()
gm = Grid(np.array((0, -92, 416)) * MM, np.array((84, -14, 500)) * MM, 0.4 * MM); TIP = np.load(out + "/tips.npz"); XM = [gm.o[i] * 1000 + np.arange(gm.n[i]) * gm.h * 1000 for i in range(3)]
def head(a, k):                                                                 # by rule: the heads from which the cords spring (valves.py), each a rounded finger that runs down into its muscle
    p, u = TIP[k][:3], TIP[k][3:]
    for c, R in heads(p, u, k not in ("anterolateral", "posteromedial")):
        q = [XM[0][:, None, None] - c[0], XM[1][None, :, None] - c[1], XM[2][None, None, :] - c[2]]; h = np.clip(q[0] * u[0] + q[1] * u[1] + q[2] * u[2], 0, 8 if R > 1.9 else 4.5); a = smin(a, ((np.sqrt(sum((q[i] - h * u[i]) ** 2 for i in range(3))) - R) * MM).astype(np.float32), 0.0010)
    return a
lw = sdf(gm, *mesh_arrays(O["left-ventricle"]), band=30); m0, ax_ = np.array((26.1, -14.5, 474.6)), np.array((.493, -.754, -.433)); smin = lambda a, b, k: (lambda h: b * (1 - h) + a * h - k * h * (1 - h))(np.clip(.5 + .5 * (b - a) / k, 0, 1))
ls_ = sdf(gm, *mesh_arrays(O["interventricular-septum"]), band=30); in_ = lambda a, p: a[tuple(np.clip(np.round((np.asarray(p) * MM - gm.o) / gm.h).astype(int), 0, np.array(gm.n) - 1).T)] * 1000
def strand(P, r):                                                                 # a round strand of changing width: its distance on the grid
    d = np.full(gm.n, 9.0, np.float32)
    for p, q in zip(P, r): lo = np.maximum(((p * MM - gm.o) / gm.h - (q + 9) / 0.4).astype(int), 0); hi = np.minimum(((p * MM - gm.o) / gm.h + (q + 9) / 0.4).astype(int) + 2, gm.n); k = tuple(slice(*x) for x in zip(lo, hi)); d[k] = np.minimum(d[k], np.sqrt((XM[0][k[0]][:, None, None] - p[0]) ** 2 + (XM[1][k[1]][None, :, None] - p[1]) ** 2 + (XM[2][k[2]][None, None, :] - p[2]) ** 2) - q)
    return d * np.float32(MM)
bez = lambda a, b, c, d, t: (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * t ** 2 * (1 - t) * c + t ** 3 * d; un = lambda v: v / np.linalg.norm(v)
def grad_(W, p): return un(np.array([in_(W, p + d) - in_(W, p - d) for d in np.eye(3) * 1.2]))
def feet(body, W, c, way, S):
    """by rule: how a muscle of the inside grows out of the wall W at c: its bundles leave it one after the other, bend and run on along the wall, thinner and thinner, until they sink into it. S: start, direction there, radius there; where it lands before the wall point c (along the muscle's own way, to the side), the angle at which it runs on, how far"""
    n0 = grad_(W, c); f = un(way - (way @ n0) * n0); s0 = np.cross(n0, f)
    for a, d, ra, go_, si, ang, len_ in S:
        g = np.radians(ang); t = np.cos(g) * f + np.sin(g) * s0; p = c + go_ * f + si * s0; rl = .85 * ra; Q = []
        for _ in range(4): p = p + (.8 * rl - in_(W, p)) * grad_(W, p)
        for s in np.arange(0, len_, .5):
            n = grad_(W, p); w = .22 * np.cos(s * .9 + 9 * ang); t = un(t - (t @ n) * n + .12 * w * np.cross(n, t)); p = p + .5 * t; r = np.interp(s / len_, [0, .5, 1], [rl, .62 * rl, .35]); h = r * np.interp(s / len_, [0, .7, 1], [.8, .6, -.4]); p = p + (h - in_(W, p)) * grad_(W, p); Q.append((p, r))
        q0, t0 = Q[0][0], un(Q[3][0] - Q[0][0]); m = np.linalg.norm(q0 - a); x = np.linspace(0, 1, 50)[:, None]; P = np.vstack([bez(a, a + .5 * m * d, q0 - .45 * m * t0, q0, x), [q for q, _ in Q[1:]]]); r = np.r_[np.interp(x[:, 0], [0, 1], [ra, rl]), [r for _, r in Q[1:]]]
        body = smin(body, strand(P, r), 0.0014)
    return body
EA, EB = np.array((-.816, -.574, .071)), np.array((-.303, .318, -.898))          # round the axis: 0 degrees the wall between the ventricles, 90 the underside, 180 the side wall, -77 the front groove
WL = np.minimum(lw, ls_); BL = np.minimum(WL, blur(WL, 2.5))
for n, ang, sg, lg in ((pm + "anterolateral", -176, 1, 1), (pm + "posteromedial", 90, -1, .7)):          # by rule: the atlas's two muscles are blocks that float in the chamber. Each is drawn anew from the atlas's own tip, where its cords spring: a spindle of three strands that ends in roots, 30 and some mm long in all, as measured (30.9 +- 7.2 and 30.0 +- 8.8, H47). The front one grows from the side wall, 100 degrees round from the front groove (Rajiah 2019: between the front and the back half of the side wall), the back one from the underside
    k = n[26:]; tip, u = TIP[k][:3], TIP[k][3:]; rad = np.cos(np.radians(ang)) * EA + np.sin(np.radians(ang)) * EB; x0 = (tip - m0) @ ax_; hits = [next((m0 + x * ax_ + r * rad for r in np.arange(3, 45, .4) if in_(lw, m0 + x * ax_ + r * rad) < 0), None) for x in np.arange(x0 + 6, x0 + 34, .5)]
    b = min((q for q in hits if q is not None), key=lambda q: abs(np.linalg.norm(q - tip) - 26)); way = un(b - tip); e = un(.45 * way + .55 * rad); x = np.linspace(0, 1, 46)[:, None]; P = bez(tip, tip + 10 * u, b - 10 * e, b, x); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = s_ / s_[45]; T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; E1 = [un(np.cross(T[0], rad))]
    for i in range(1, len(P)): E1.append(un(E1[-1] - (E1[-1] @ T[i]) * T[i]))
    E1 = np.array(E1); E2 = np.cross(T, E1); R = np.interp(q, [0, .12, .35, .55, .8, 1], [3.1, 3.9, 4.7, 4.7, 3.0, 2.2]); lob = ss(q, .08, .40); body = None; m = q < .80
    for j_, ph in enumerate((.4, 2.5, 4.6)):
        g_ = ph + .9 * q; r_ = R * (.68 - .06 * lob) * (1, .92, 1.06)[j_]; c = P + (R * (.36 + .10 * lob))[:, None] * (np.cos(g_)[:, None] * E1 + np.sin(g_)[:, None] * E2); d = strand(c[m], r_[m]); body = d if body is None else smin(body, d, 0.0014)
    n0 = grad_(BL, b); s0 = np.cross(n0, un(way - (way @ n0) * n0)); S = []
    for q0, sd, rs, go_, si, a, L_ in ((.44, -.8, 1.7, -5, -4.4, -17, 8), (.58, .75, 1.7, -1, 3.5, 17, 8), (.70, -.35, 1.5, 4, -1.7, -14, 7), (.62, .05, 2.5, 1, .2, 3, 13)):
        i = np.searchsorted(q, q0); S.append((P[i] + R[i] * (.55 * sg * sd * un(s0 - (s0 @ T[i]) * T[i]) - .30 * un(n0 - (n0 @ T[i]) * T[i])), T[i], rs, go_, sg * si, sg * a, lg * L_))
    r = np.maximum(blur(np.maximum(head(feet(body, BL, b, way, S), k), -(WL - 0.0005)), 1.0), -(WL - 0.0003)); new = to_mesh(gm, r, n + "+"); keep_biggest(new); bpy.data.objects.remove(O[n], do_unlink=True); new.name = n; w = co(new) * 1000; print("  %s: %.0f mm from its tip to the wall, %.0f to the end of its feet, %.0f degrees askew to the ventricle, cut face %.0f%% of its points" % (k, np.linalg.norm(b - tip), np.linalg.norm(w - tip, axis=1).max(), np.degrees(np.arccos(way @ ax_)), 100 * (in_(WL, w) < 0.6).mean()))
rw = sdf(gm, *mesh_arrays(O["right-ventricle"]), band=30); WR = np.minimum(rw, ls_); BR = np.minimum(WR, blur(WR, 2.5)); W3 = np.concatenate([co(O["right-ventricle"]), co(O["interventricular-septum"])]) * 1000
for n in ("anterior", "medial", "posterior"):                                    # the atlas's own three; where the thinned wall has drawn back from a foot, it is led on to the nearest wall
    o = O[pm + n]; solid_(o); a_ = sdf(gm, *mesh_arrays(o), band=30); tip, u = TIP[n][:3], TIP[n][3:]; v = co(o) * 1000; t = (v - tip) @ u; m = t > t.max() - 4; b = v[m].mean(0); w = max(1.8, np.median(np.linalg.norm(v[m] - b - np.outer((v[m] - b) @ u, u), axis=1))); d = W3 - b; l = np.linalg.norm(d, axis=1); c = W3[np.argmin(l * (1.6 - .6 * (d @ u) / (l + 1e-6)))]; g_ = np.linalg.norm(c - b)
    lt = t.max(); down = sum((X - tip[i]) * u[i] for i, X in enumerate((XM[0][:, None, None], XM[1][None, :, None], XM[2][None, None, :]))); a_ = a_ + (ss(down, .4 * lt, lt) * 1.4 * w * MM).astype(np.float32); n0 = grad_(BR, c); s0 = np.cross(n0, un(u - (u @ n0) * n0)); big = w > 3.5; S = []
    for q0, sd, rs, go_, si, a, L_ in (((.42, -.8, 1.7, -6, -4.6, -17, 8), (.55, .75, 1.7, -2, 3.7, 17, 8), (.68, -.35, 1.5, 3, -1.8, -14, 7), (.58, .05, 2.5, 0, .2, 3, 14)) if big else ((.45, -.7, .9, -1.5, -1.7, -18, 5), (.60, .6, .9, 0, 1.3, 16, 5), (.58, 0, 1.3, 1, 0, 0, 8))):
        m = abs(t - q0 * lt) < 1.5; S.append((v[m].mean(0) + w * (.55 * sd * un(s0 - (s0 @ u) * u) - .3 * un(n0 - (n0 @ u) * u)), u, rs, go_, si, a, L_))
    r = np.maximum(blur(np.maximum(head(feet(a_, BR, c, un(c - tip), S), n), -(WR - 0.0005)), 1.0), -(WR - 0.0003)); new = to_mesh(gm, r, "h+"); keep_biggest(new); bpy.data.objects.remove(o, do_unlink=True); new.name = pm + n; print("  %s: radius %.1f, %.1f mm long, its foot is led %.1f mm on to the wall at %s" % (n, w, lt, g_, c.round(0)))
join_([pm + "anterolateral", pm + "posteromedial"], "papillary-muscles-left"); join_([pm + "anterior", pm + "medial", pm + "posterior"], "papillary-muscles-right")
for n, tg, w in (("papillary-muscles-left", 4200, "left-ventricle"), ("papillary-muscles-right", 2600, "right-ventricle")):
    o = O[n]; apply(o, "SMOOTH", factor=0.5, iterations=6); apply(o, "TRIANGULATE"); apply(o, "DECIMATE", ratio=min(1, tg / len(o.data.polygons))); smooth(o); b = bvh(O[w]); put(o, "zone", [2.0 if b.find_nearest(Vector(p))[3] < 0.0010 else 1.0 for p in co(o)])
for n, tg in (("mitral-valve", 4400), ("tricuspid-valve", 4800), ("aortic-valve", 3000), ("pulmonary-valve", 3000)): o = O[n]; apply(o, "TRIANGULATE"); print("  %s: %d triangles before thinning" % (n, len(o.data.polygons))); apply(o, "DECIMATE", ratio=min(1, tg / len(o.data.polygons))); n_ = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get("normal", n_); setco(o, co(o) + n_.reshape(-1, 3) * 0.00010); smooth(o)          # a hair thicker, so that the two faces of a leaflet stay apart
av = Frame((9.3, -27.7, 497.5), (-.56, -.07, .83)); fa = av.loc(np.array((17.5, -42.8, 508.3)))[1]; nh = 15; R_ = max(RIMS["aorta"], key=lambda q: np.ptp(q[:, 0])); th = av.loc(R_)[1]; R_ = R_[np.argsort(th)]; th = np.sort(th); nt = len(th); V = []
swell = lambda t, h: 2.4 * np.sin(np.pi * np.clip((h + 6) / 18, 0, 1)) ** 1.2 * (0.5 - 0.5 * np.cos(3 * (t - fa)))          # by rule: the three bulges of its wall above the cusps, which Gray (1918, p. 534) names and the atlas leaves out; s11 keeps them free
for side in (0, 1):
    top = np.full(nt, 15.0)
    for _ in range(12): p = av.pt(np.full(nt, 9.2), th, top); top = top + (ZA - p[:, 2]) / av.a[2]
    p = av.pt(np.full(nt, 9.2), th, top); cz = av.pt(np.zeros(1), np.zeros(1), np.array([(ZA - 497.5) / av.a[2]]))[0]; dr = p - cz; dr[:, 2] = 0; dr /= np.linalg.norm(dr, axis=1)[:, None]; T_ = DENSE["aorta"][0]; rim = np.zeros((nt, 3))
    for i in range(nt):                                                              # the rim takes the outline of the aorta that stands on it
        x = Vector(((cz + (0, 0, .1)) * MM).tolist()); d = Vector(dr[i].tolist()); a = T_.ray_cast(x, d, 0.03); rim[i] = R_[i] if side == 0 else cz + dr[i] * ((a[0] - x).length * 1000 + 0.05)
    for i in range(nh): u = i / (nh - 1); h = -6.6 + (top + 6.6) * u; r = 9.75 - 0.85 * np.clip((h - 6) / 6, 0, 1) + swell(th, h) + (0 if side else 1.15); V.append(av.pt(r, th, h)); w_ = np.clip((u - .3) / .7, 0, 1); w_ = w_ * w_ * (3 - 2 * w_); LAST = av.pt(9.75 - 0.85 + (0 if side else 1.15), th, top); V[-1] = V[-1] + (rim - LAST) * w_
def spread(a, wide, soft):                                                      # over angle (runs round) and height: a little wider than needed, and smooth
    for _ in range(wide): b = np.pad(a, ((1, 1), (0, 0)), "edge"); b = np.maximum(np.maximum(b[1:-1], b[2:]), b[:-2]); a = np.maximum(np.maximum(b, np.roll(b, 1, 1)), np.roll(b, -1, 1))
    for _ in range(soft): b = np.pad(a, ((1, 1), (0, 0)), "edge"); b = b[1:-1] * .5 + .25 * (b[2:] + b[:-2]); a = b * .5 + .25 * (np.roll(b, 1, 1) + np.roll(b, -1, 1))
    return a
PU = [bvh(O["pulmonary-root"]), bvh(O["pulmonary-arteries"])]; a_ = np.linspace(0, 2 * np.pi, 72, endpoint=False); q_ = np.vstack([Frame((17.5, -42.8, 508.3), (-.13, .59, .80)).pt(np.full(72, 12.2), a_, np.full(72, x)) for x in (-14., -2.)]) * MM; PU.append(BVHTree.FromPolygons(q_.tolist(), [[k, (k + 1) % 72, 72 + (k + 1) % 72, 72 + k] for k in range(72)]))          # below the trunk it leaves room for the muscle of s06
need = np.zeros((nh, nt)); RD = []; TH = av.loc(np.array(V[nh:]).reshape(-1, 3))
for i in range(nh):
    c_ = av.pt(np.zeros(nt), th, TH[2].reshape(nh, nt)[i]); d_ = V[nh + i] - c_; r_ = np.linalg.norm(d_, axis=1); d_ = d_ / r_[:, None]; RD.append(d_)
    for k in range(nt): need[i, k] = max(0, r_[k] + 0.25 - first(PU, c_[k], d_[k], r_[k] + 0.25))
print("  the root of the aorta gives way to the trunk by up to %.1f mm, between %.0f and %.0f degrees from it" % (need.max(), *np.degrees((lambda a: (a.min(), a.max()))((((th - fa + np.pi) % (2 * np.pi)) - np.pi)[need.max(0) > .05]))))
PU.pop(); need = spread(need, 1, 3); need[-1] = 0; need[-2] *= .5; top_ = TH[2].reshape(nh, nt)[-1]
for i in range(nh): V[i] = V[i] - RD[i] * need[i][:, None]; V[nh + i] = V[nh + i] - RD[i] * need[i][:, None]
def bay(t, h): k = np.abs((t[:, None] - th[None] + np.pi) % (2 * np.pi) - np.pi).argmin(1); x = np.clip((h + 6.6) / (top_[k] + 6.6), 0, 1) * (nh - 1); i = np.minimum(x.astype(int), nh - 2); return need[i, k] * (1 - x + i) + need[i + 1, k] * (x - i)
o = O["aortic-valve"]; r_, t_, h_ = av.loc(co(o) * 1000); setco(o, av.pt(r_ - bay(t_, h_) * ss(r_ / 9.6, .35, 1) + swell(t_, h_) * ss(r_ / 9.6, .8, 1), t_, h_) * MM); smooth(o)
V = np.concatenate(V); q = lambda s, i, k: s * nh * nt + i * nt + k % nt; Q = []
for i in range(nh - 1):
    for k in range(nt): Q.append((q(0, i, k), q(0, i, k + 1), q(0, i + 1, k + 1), q(0, i + 1, k))); Q.append((q(1, i, k + 1), q(1, i, k), q(1, i + 1, k), q(1, i + 1, k + 1)))
for k in range(nt): Q.append((q(0, 0, k + 1), q(0, 0, k), q(1, 0, k), q(1, 0, k + 1))); Q.append((q(0, nh - 1, k), q(0, nh - 1, k + 1), q(1, nh - 1, k + 1), q(1, nh - 1, k)))
root = newob("aortic-root", V * MM, Q); put(root, "zone", np.r_[np.zeros(nh * nt), np.ones(nh * nt)]); apply(root, "TRIANGULATE"); smooth(root); stats(root)
pv = Frame((17.5, -42.8, 508.3), (-.13, .59, .80)); PU += [bvh(root), bvh(O["interventricular-septum"])]; hh = np.arange(-9.5, 6.1, .5); D_ = np.array([[first(PU, pv.pt(0., a, x), pv.pt(1., a, x) - pv.pt(0., a, x), 12.4) for a in tt] for x in hh]); R0 = np.array([np.median(x[np.isfinite(x)]) if np.isfinite(x).mean() > .5 else 12.4 for x in D_]); give = spread(np.maximum(0, R0[:, None] - 0.1 - np.minimum(D_, 99)), 0, 3); print("  the cusps of the pulmonary valve draw in by up to %.1f mm beside the aorta" % give.max())
o = O["pulmonary-valve"]; r_, t_, h_ = pv.loc(co(o) * 1000); k = np.round((t_ + np.pi) / (2 * np.pi) * 72).astype(int) % 72; x = np.clip((h_ + 9.5) / .5, 0, len(hh) - 1.001); i = x.astype(int); setco(o, pv.pt(r_ - (give[i, k] * (1 - x + i) + give[i + 1, k] * (x - i)) * ss(r_ / 12.2, .35, 1), t_, h_) * MM); smooth(o)
for n in ("interventricular-septum", "left-ventricle"):
    o = O[n]; v = co(o) * 1000; r_, t_, h_ = av.loc(v); lim = 10.35 + swell(t_, h_) - bay(t_, h_) - 1.1 * np.maximum(0, -5.6 - h_); m = (h_ > -7.5) & (h_ < 16) & (r_ < lim) & (r_ > 4); w = np.where(m, lim - r_, 0); setco(o, av.pt(r_ + w, t_, h_) * MM); smooth(o); print("  %d points of the %s moved out of the root of the aorta, worst %.1f mm" % ((w > .05).sum(), n, w.max()))
RT = bvh(root); x = np.linspace(-np.pi, np.pi, 721)[:-1]; w = np.abs(2 * (((x - fa) / (2 * np.pi / 3)) % 1) - 1); y = -5.5 + 11 * w ** 2.1 + 2.8; k = np.exp(-0.5 * (np.arange(-24, 25) / 8) ** 2); y = np.convolve(np.r_[y[-24:], y, y[:24]], k / k.sum(), "valid"); crown_ = lambda v: (lambda q: q[2] - np.interp(q[1], np.r_[x, np.pi], np.r_[y, y[0]]))(av.loc(v))          # the cuff that stays with the valve is cut 2.8 mm above the line where the cusps are attached, like a crown: from above and from the side the cusps lie open. The bulging wall over it goes with the aorta
O["aortic-root"].name = "root-whole"; part(O["root-whole"], crown_, "aortic-root", "aortic-sinuses"); bpy.data.objects.remove(O["root-whole"], do_unlink=True)
tick("valves and root")
# ---- coronary vessels: round or slightly flat tubes on their courses, seam underneath, hollow where they are cut
g = Grid(go * MM, (go + 1) * MM, gh * MM); g.o, g.n = go * MM, field("Dc").shape; gx = [a.astype(np.float32) for a in np.gradient(blur(field("Dc"), 1.5))]; F["nx"], F["ny"], F["nz"] = gx
STRIP, OPEN = {}, {}
def tubes(name, items):
    """items: (points, radii, sides, height, width, hollow at start, hollow at end, stretch of the course in mm, plane that cuts the end off askew)"""
    V, FA, UV, ZO = [], [], [], []; isl = 0; wall = 0.55
    for P, r, sides, hgt, wid, ha, hb, span, askew in items:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; tg = np.gradient(P, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; cur = np.linalg.norm(np.gradient(tg, axis=0), axis=1) / np.maximum(np.gradient(s), 1e-3); st = np.clip(0.42 / np.maximum(cur, 0.05), 0.9, 2.3) * np.clip(r.max() / 1.6, .7, 1.1) * np.clip(0.4 + s / 7, 0.4, 1); c = np.r_[0, np.cumsum(np.diff(s) / st[1:])]; m = max(3, int(c[-1]) + 1); t = np.interp(np.linspace(0, c[-1], m), c, s); hg, wd = (np.interp(t, s, np.broadcast_to(x, len(s))) for x in (hgt, wid))
        I = lambda a: np.stack([np.interp(t, s, a[:, k]) for k in range(3)], 1); P2, T2 = I(P), I(tg); T2 /= np.linalg.norm(T2, axis=1)[:, None]; r2 = np.interp(t, s, r); U = np.stack([at(k, P2) for k in ("nx", "ny", "nz")], 1); U -= (U * T2).sum(1)[:, None] * T2; U /= np.linalg.norm(U, axis=1)[:, None] + 1e-9
        for _ in range(4): U[1:-1] = U[1:-1] * .5 + .25 * (U[2:] + U[:-2]); U -= (U * T2).sum(1)[:, None] * T2; U /= np.linalg.norm(U, axis=1)[:, None]
        for i, k in [(i, i - 1) for i in range(m // 2 + 1, m)] + [(i, i + 1) for i in range(m // 2 - 1, -1, -1)]: a = U[k] - (U[k] @ T2[i]) * T2[i]; a /= np.linalg.norm(a); b = np.cross(T2[i], a); w = np.clip(np.arctan2(U[i] @ b, U[i] @ a), -.35, .35); U[i] = a * np.cos(w) + b * np.sin(w)          # no ring is twisted by more than 20 degrees against its neighbor
        W_ = np.cross(T2, U); ph = 2 * np.pi * np.arange(sides) / sides; ring = lambda i, rad: P2[i] + (-np.cos(ph) * hg[i] * rad)[:, None] * U[i] + (np.sin(ph) * wd[i] * rad)[:, None] * W_[i]; level = ring; i0, i1 = (int(np.argmin(np.abs(t - x))) for x in (span or (0, t[-1])))
        if askew:                                                                 # every side of the last rings slides along the vessel until the rim lies in the plane
            to = lambda A, x: np.stack([np.interp(x, t, a) for a in A.T], 1); ring = lambda i, rad: (lambda x: to(P2, x) + (-np.cos(ph) * np.interp(x, t, hg) * rad)[:, None] * to(U, x) + (np.sin(ph) * np.interp(x, t, wd) * rad)[:, None] * to(W_, x))(t[i] + max(0, 1 - abs(t[i1] - t[i]) / 14) * ((askew[0] - level(i1, rad)) @ askew[1]) / (T2[i1] @ askew[1]))
        o = len(V) - i0 * sides; V += [x for i in range(i0, i1 + 1) for x in ring(i, r2[i])]; le = t[i1] - t[i0]
        brk = [i0] + [int(np.argmin(np.abs(t - t[i0] - d))) for d in np.arange(1, max(1, round(le / 55))) * le / max(1, round(le / 55))] + [i1]
        for a_, b_ in zip(brk[:-1], brk[1:]):
            isl += 1
            for i in range(a_, b_):
                for k in range(sides):
                    x = [(i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k)]; FA.append([o + a * sides + (b % sides) for a, b in x]); UV.append([(isl * 300 + t[a], (b / sides - .5) * 2 * np.pi * r2[a]) for a, b in x]); ZO.append(0)
        for hollow, i, sg in ((ha, i0, 1), (hb, i1, -1)):
            isl += 1; e = [o + i * sides + k for k in range(sides)]; pl = lambda rad: [(isl * 300 + rad * math.cos(a), rad * math.sin(a) * sg) for a in ph]; w2 = min(wall, 0.4 * r2[i])
            if not hollow: V.append(P2[i] - T2[i] * sg * 0.35 * r2[i]); c_ = len(V) - 1; u_ = pl(r2[i]); [(FA.append([e[k], c_, e[(k + 1) % sides]] if sg > 0 else [e[(k + 1) % sides], c_, e[k]]), UV.append([u_[k], (isl * 300, 0), u_[(k + 1) % sides]] if sg > 0 else [u_[(k + 1) % sides], (isl * 300, 0), u_[k]]), ZO.append(0)) for k in range(sides)]; continue
            j1 = len(V); V += list(ring(i, r2[i] - w2)); q = i + sg; OPEN.setdefault(name, j1) if i == 0 else None; dp = min(3.2, 1.6 * r2[i])
            while 0 < q < m - 1 and abs(t[q] - t[i]) < dp and T2[q + sg] @ T2[i] > .96: q += sg          # the hollow follows the bend of its vessel
            dp = abs(t[q] - t[i]); i2 = len(V); V += list(ring(q, r2[q] - w2)); V.append(P2[q]); c_ = len(V) - 1; uo, ui = pl(r2[i]), pl(r2[i] - w2); isl += 1
            for k in range(sides):
                k1 = (k + 1) % sides; ln = 2 * np.pi * r2[i] / sides
                for f_, u_, z in (([e[k], j1 + k, j1 + k1, e[k1]], [uo[k], ui[k], ui[k1], uo[k1]], 2), ([j1 + k, i2 + k, i2 + k1, j1 + k1], [(isl * 300, k * ln * sg), (isl * 300 + dp, k * ln * sg), (isl * 300 + dp, (k + 1) * ln * sg), (isl * 300, (k + 1) * ln * sg)], 1), ([i2 + k, c_, i2 + k1], [((isl + 1) * 300 + ui[k][0] % 300, ui[k][1]), ((isl + 1) * 300 + (isl - 1) * 300 % 300, 0), ((isl + 1) * 300 + ui[k1][0] % 300, ui[k1][1])], 1)): FA.append(f_ if sg > 0 else f_[::-1]); UV.append(u_ if sg > 0 else u_[::-1]); ZO.append(z)
            isl += 1
    ob = newob(name, np.array(V) * MM, FA); l = ob.data.uv_layers.new(name="bake"); l.uv.foreach_set("vector", np.array([u for f in UV for u in f], np.float32).ravel()); ob.data.attributes.new("fz", "INT", "FACE").data.foreach_set("value", np.array(ZO, np.int32))
    bm = bmesh.new(); bm.from_mesh(ob.data); bad = bm.calc_volume(signed=True) < 0; bm.faces.ensure_lookup_table(); (bmesh.ops.reverse_faces(bm, faces=bm.faces) if bad else None); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(ob.data); bm.free(); smooth(ob); STRIP[name] = 1; print("  %-36s %5d triangles%s" % (name, len(ob.data.polygons), ", turned" if bad else "")); return ob
def get(n): return C["P_" + n].astype(float), C["r_" + n].astype(float)
def root_(P, r, n):                                                                # a branch is a little wider where it leaves, but keeps inside the vessel it leaves
    kd = dict(zip(map(str, C["names"]), C["kind"])); m_ = np.concatenate([[str(k) != n and kd[str(k)] == kd[n]] * len(C["P_" + str(k)]) for k in C["names"]]); s = arc(P); d = np.linalg.norm(CP - P[0], axis=1); i = np.where(m_, CR - d, -1e9).argmax()
    if d[i] > 0.2 * CR[i]:                                                        # it starts from the middle of the vessel and leaves it in one smooth bend, so that no edge of its mouth stands out
        k = s < 14; t = np.gradient(P[k], axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; b = np.flatnonzero(np.linalg.norm(np.gradient(t, axis=0), axis=1) / np.gradient(s[k]) * r[k] > 0.6); j = int(np.searchsorted(s, max(2.2 * CR[i] + d[i], s[b[-1]] + 3 if len(b) else 0))); A, B = CP[i], P[j]; e = (P[j + 1] - P[j - 1]) / np.linalg.norm(P[j + 1] - P[j - 1]); l = np.linalg.norm(B - A); t = np.linspace(0, 1, int(l / .5) + 2)[:, None]
        P, r = np.vstack([(2 * t ** 3 - 3 * t ** 2 + 1) * A + (t ** 3 - 2 * t ** 2 + t) * (B - A) + (3 * t ** 2 - 2 * t ** 3) * B + (t ** 3 - t ** 2) * l * e, P[j + 1:]]), np.r_[np.interp(t[:, 0] * s[j], s, r), r[j + 1:]]; print("  %s leaves its vessel anew over %.1f mm" % (n, s[j])); s = arc(P)
    k = np.linalg.norm(CP - CP[i], axis=1) < 9; q = np.linalg.norm(P[:, None] - CP[k & m_][None], axis=2).min(1) / CR[i]; u = np.minimum(q, 0.6); w = np.clip((q - 0.5) / 0.45, 0, 1); f = r * (1 + 0.28 * np.exp(-(s / (2.2 * r[0])) ** 2)); return P, np.minimum(f, 0.45 * CR[i] * (1 - u + np.sqrt(1 - u * u))) * (1 - w) + f * w
sd = lambda r: 18 if r.max() > 2.75 else 12 if r.max() > 1.9 else 10
def it(n, ha=0, hb=0, flat=(1, 1), span=None, child=True, askew=None):
    P, r = get(n) if isinstance(n, str) else n; P, r = root_(P, r, n) if child else (P, r); return (P, r, sd(r), *flat, ha, hb, span, askew)
arc = lambda P: np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
def chain(a, b, soft=2.0):                                                        # one vessel running over into the next without a knee
    (P, r), (Q, q) = get(a), get(b); X = np.vstack([P, Q[1:]]); y = np.r_[r, q[1:]]; s = arc(X); t = np.arange(0, s[-1], 0.5); X = np.stack([np.interp(t, s, X[:, i]) for i in range(3)], 1); y = np.interp(t, s, y); w = np.exp(-((t - arc(P)[-1]) / (3 * soft)) ** 2)[:, None]; k = np.exp(-0.5 * (np.arange(-12, 13) / (2 * soft)) ** 2); k /= k.sum(); sm = lambda a: np.convolve(np.r_[np.full(12, a[0]), a, np.full(12, a[-1])], k, "valid"); return X * (1 - w) + np.stack([sm(X[:, i]) for i in range(3)], 1) * w, y * (1 - w[:, 0]) + sm(y) * w[:, 0]
def spring(P, r):                                                                 # a coronary artery leaves the root of the aorta nearly square to its wall, a little wider, and bends into its course; it starts in the middle of that wall
    c, ax = np.array((9.3, -27.7, 497.5)), np.array((-.56, -.07, .83)); ax = ax / np.linalg.norm(ax); u = P[0] - c; u = u - (u @ ax) * ax; u /= np.linalg.norm(u); s = arc(P); i = int(np.searchsorted(s, 3.6 * r[0])); w_ = P[0] + (25 - (P[0] - c) @ u) * u; A, B = w_ - ((RT.ray_cast(Vector(w_ * MM), Vector(-u), 0.025)[3] or 0.0145) * 1000 + 0.6) * u, P[i]; d = (P[i + 1] - P[i - 1]) / np.linalg.norm(P[i + 1] - P[i - 1]); l = np.linalg.norm(B - A); u = u + (B - A) / l; u /= np.linalg.norm(u); t = np.linspace(0, 1, int(l / .5) + 2)[:, None]
    X = np.vstack([(2 * t ** 3 - 3 * t ** 2 + 1) * A + (t ** 3 - 2 * t ** 2 + t) * l * u + (3 * t ** 2 - 2 * t ** 3) * B + (t ** 3 - t ** 2) * l * d, P[i + 1:]]); y = np.r_[np.interp(t[:, 0] * s[i], s, r), r[i + 1:]]; return X, y * (1 + 0.30 * np.exp(-(arc(X) / (0.7 * r[0])) ** 2))
def foot(name, sides):                                                            # its first rings close up with the wall of the aorta: the rim lies all round in the middle of that wall
    o = O[name]; v = co(o) * 1000; b = RT; n = 8 * sides; j1 = OPEN.get(name); z0 = v[:sides].copy(), v[:sides].mean(0); q = v[:n].reshape(8, sides, 3); m = q.mean(1); a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(m, axis=0), axis=1))]; r_, t_, h_ = av.loc(q[0]); out_ = lambda t, h: 25 - np.array([b.ray_cast(Vector(p * MM), Vector(c - p).normalized(), 0.025)[3] or 0.025 for p, c in zip(av.pt(np.full(len(t), 25.0), t, h), av.pt(np.zeros(len(t)), t, h))]) * 1000
    R_ = out_(t_, h_); give = np.where(R_ > 5, R_ - 0.6 - r_, 0); print("  %s: its rim moves by %.1f to %.1f mm into the wall of the aorta" % (name, give.min(), give.max())); c = int(np.argmin(np.linalg.norm(v[n:] - m[0], axis=1))) + n
    for i in range(8): r_, t_, h_ = av.loc(q[i]); v[i * sides:(i + 1) * sides] = av.pt(r_ + give * max(0, 1 - a[i] / 8) ** 2, t_, h_)
    if j1 is None: v[c] = v[:sides].mean(0)
    else: v[j1:j1 + sides] = v[:sides].mean(0) + (v[:sides] - v[:sides].mean(0)) * (np.linalg.norm(v[j1:j1 + sides] - z0[1], axis=1) / np.linalg.norm(z0[0] - z0[1], axis=1))[:, None]; k = slice(j1 + sides, j1 + 2 * sides); r_, t_, h_ = av.loc(v[k]); v[k] = av.pt(r_ + give * max(0, 1 - np.linalg.norm(v[k].mean(0) - z0[1]) / 8) ** 2, t_, h_); v[k.stop] = v[k].mean(0)          # the inside of its open end moves along
    setco(o, v * MM)
RA_ = [bvh(O[n]) for n in ("right-atrium-front", "right-atrium-back")]
def into(P, r):                                                                   # a front vein opens into the right atrium: it slants down into the finished wall, widens there and ends 1.6 mm inside it, so that no mouth stands outside
    q = min((t.find_nearest(Vector(P[-1] * MM)) for t in RA_), key=lambda q: q[3]); c, n = np.array(q[0]) * 1000, np.array(q[1]); s = arc(P); i = int(np.searchsorted(s, s[-1] - max(2.5, .6 * q[3] * 1000))); A, d = P[i], P[i] - P[i - 2]; d /= np.linalg.norm(d); w = d - (d @ n) * n; w /= np.linalg.norm(w) + 1e-9; B = c - 1.6 * n + 1.6 * w; e = 0.75 * w - n; e /= np.linalg.norm(e); l = np.linalg.norm(B - A); t = np.linspace(0, 1, max(8, int(l / .4)))[1:, None]; print("  a front vein is led %.1f mm on into the wall of the right atrium" % (q[3] * 1000))
    return np.vstack([P[:i + 1], (2 * t ** 3 - 3 * t ** 2 + 1) * A + (t ** 3 - 2 * t ** 2 + t) * l * d + (3 * t ** 2 - 2 * t ** 3) * B + (t ** 3 - t ** 2) * l * e]), np.r_[r[:i + 1], r[i] * (1 + 0.5 * t[:, 0] ** 3)]
F1_, F2_ = (into(*chain(n, n + "-bridge")) for n in ("anterior-vein-1", "anterior-vein-2")); np.save(out + "/veinends.npy", np.array([F1_[0][-1], F2_[0][-1]]))
VF = (0.80, 1.10); GP, Gr = get("great-vein"); s = arc(GP); se, sv = s[-1], s[-1] - 42; GP = np.vstack([GP, GP[-1] + np.arange(1, 15)[:, None] * 0.6 * (GP[-1] - GP[-4]) / np.linalg.norm(GP[-1] - GP[-4])]); GS = (GP, np.r_[Gr, np.full(14, Gr[-1])]); s = arc(GP); ev = np.clip((s - sv) / 12, 0, 1); ro = np.clip((s - se + 14) / 8, 0, 1); GV = ((0.80 + 0.10 * ev) * (1 - ro) + ro, (1.10 - 0.05 * ev) * (1 - ro) + ro); SI = np.load(out + "/sinus.npz")         # the coronary sinus is the last 42 mm: 38 mm measured in women and men, 44 in men
Pr, rr = spring(*get("right-coronary")); sr = arc(Pr)[int(np.linalg.norm(Pr - (-14.6, -48.1, 434.9), axis=1).argmin())]; LM = spring(*chain("left-main", "left-anterior-descending", 1.5)); sl = arc(LM[0])[int(np.linalg.norm(LM[0] - get("left-main")[0][-1], axis=1).argmin())]
tubes("left-anterior-descending-artery", [it(LM, ha=1, span=(sl, 999), child=False), it("diagonal")]); tubes("left-main-coronary-artery", [it(LM, ha=1, hb=1, span=(0, sl), child=False)]); tubes("circumflex-artery", [it("circumflex"), it("left-marginal")])
tubes("great-cardiac-vein", [it(GS, hb=1, flat=GV, span=(0, sv), child=False)]); tubes("coronary-sinus", [it(GS, ha=1, hb=1, flat=GV, span=(sv, se), child=False, askew=(SI["c"], SI["n"])), it("posterior-vein", flat=VF)])
tubes("right-coronary-artery", [it((Pr, rr), ha=1, hb=1, span=(0, sr), child=False), it("right-marginal")]); tubes("right-coronary-artery@end", [it((Pr, rr), ha=1, span=(sr, 999), child=False)])
tubes("small-cardiac-veins", [it("small-vein", ha=1, flat=VF), it(F1_, hb=1, flat=VF, child=False), it(F2_, hb=1, flat=VF, child=False), it("anterior-vein-3", flat=VF)])
foot("left-main-coronary-artery", sd(LM[1])); foot("right-coronary-artery", sd(rr)); tubes("posterior-interventricular-artery", [it("posterior-interventricular")]); tubes("middle-cardiac-vein", [it("middle-vein", ha=1, flat=VF)]); tick("coronary vessels")
# ---- the fat: ends half a millimeter inside the finished atria and great vessels, so that they meet in a clean line; loses what lies hidden in muscle and vessels, and loose crumbs
f = field("fat") * MM; near_ = np.full(g.n, 0.01, np.float32)
for n in ("right-atrium-front", "right-atrium-back", "left-atrium", "left-auricle", "aorta", "pulmonary-arteries", "pulmonary-root", "aortic-root", "aortic-sinuses", "superior-vena-cava", "inferior-vena-cava", "pulmonary-veins-left", "pulmonary-veins-right"): np.minimum(near_, sdf(g, *mesh_arrays(O[n]), band=8), out=near_)
CS = np.load(out + "/courses.npz")
ra_ = np.minimum(*[sdf(g, *mesh_arrays(O[n]), band=12) for n in ("right-atrium-front", "right-atrium-back")]) * 1000; F["f"], F["ra"] = f, ra_; P, r = CS["P_right-coronary"], CS["r_right-coronary"]; F.update(zip("xyz", np.gradient(blur(field("Dc"), 2.5)))); N_ = np.stack([at(k, P) for k in "xyz"], 1); N_ /= np.linalg.norm(N_, axis=1)[:, None]; free = at("f", P + N_ * (r + 0.8)[:, None]) > 0; al_, dr_, ax_ = (np.full(g.n, x, np.float32) for x in (9, 9, -9))
for p, r_, n, e in zip(P[free], r[free], N_[free], at("ra", P[free])):
    i = np.round((p - go) / gh).astype(int); m = int(8 / gh); b_ = tuple(slice(max(0, j - m), j + m + 1) for j in i); q = [(go[a] + np.arange(b_[a].start, min(b_[a].stop, g.n[a])) * gh) - p[a] for a in range(3)]; q = [q[0][:, None, None], q[1][None, :, None], q[2][None, None, :]]; d = np.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2) - r_; u = d < dr_[b_]; dr_[b_][u] = d[u]; al_[b_][u] = (q[0] * n[0] + q[1] * n[1] + q[2] * n[2] - 0.15 * r_ + 0 * d)[u]; ax_[b_][u] = e
s_ = np.maximum(dr_ + ra_ - 5, ra_ - ax_ + 0.5); f = np.minimum(np.maximum(f, np.minimum(-s_, al_) * MM), np.maximum(s_, al_) * MM).astype(np.float32); [F.pop(k) for k in ("f", "ra", "x", "y", "z")]; del ra_, al_, dr_, ax_, s_          # between the right coronary artery and the right atrium the fat fills the groove to half the artery's height, so that no leaf of it stands up between the two
V_ = [np.minimum.reduce([sdf(g, *mesh_arrays(O[n]), band=8) for n in STRIP if ("artery" in n) == a_]) for a_ in (True, False)]; cor_ = np.minimum(*V_); pinch = 0.0012 - (V_[0] + V_[1]); del V_          # pinch: the crevice where an artery and a vein touch, which stays free of slivers of fat
k_, top_ = np.full(g.n, 0.0005, np.float32), np.full(g.n, 0.004, np.float32)          # how far it runs out onto a vessel instead of ending beside it in a sharp edge: two thirds of the vessel's radius, 3 mm at most
m_ = dist_from_mask(g, near_ < 0.004, band=16); near_ = np.minimum(near_, np.where(m_ < 0, m_ + 0.004, 0.01)); del m_          # nor does it press in between them
for n in CS["names"]:
    for p, r in zip(CS["P_" + str(n)], CS["r_" + str(n)]):
        i = np.round((p - go) / gh).astype(int); m = int((r + 4) / gh) + 1; b_ = tuple(slice(max(0, j - m), j + m + 1) for j in i); q = [((go[a] + np.arange(b_[a].start, min(b_[a].stop, g.n[a])) * gh) - p[a]) * MM for a in range(3)]; d = np.sqrt(q[0][:, None, None] ** 2 + q[1][None, :, None] ** 2 + q[2][None, None, :] ** 2) - r * MM; u = d < top_[b_]; top_[b_][u] = d[u]; k_[b_][u] = np.clip(0.67 * r, 0.4, 3) * MM
f = np.maximum(smin(f, cor_ + 0.0003, blur(k_, 1.5)), pinch); F["cor"] = cor_ * 1000; np.save(out + "/f_cor.npy", F["cor"].astype(np.float16)); del k_, top_, CS
q = [go[a] + np.arange(g.n[a]) * gh - (20, -1.5, 461)[a] for a in range(3)]; w = ss(np.sqrt(q[0][:, None, None] ** 2 + q[1][None, :, None] ** 2 + q[2][None, None, :] ** 2), 18, 10).astype(np.float32); ve_, b_ = (np.minimum(*[sdf(g, *mesh_arrays(O[n]), band=12) for n in p]) for p in (("great-cardiac-vein", "coronary-sinus"), ("left-atrium", "left-ventricle")))
q = np.maximum(smin(ve_, b_, 0.0042 * w + 1e-6) + 0.0005, -(field("Dc") + 0.5) * MM); f = np.where(w > 0, smin(f, q, 0.0012 * w + 1e-6), f).astype(np.float32); del ve_, b_, q, w          # at the back, where the great cardiac vein lies on the atrium and goes on as the coronary sinus, the fat fills the furrow on both sides of it to about two thirds of its height
f = np.maximum(f, -(near_ + 0.0005)); fat = to_mesh(g, blur(f, 0.45), "surface-fat"); apply(fat, "TRIANGULATE"); W_ = [sdf(g, *mesh_arrays(O[n]), band=8) for n in ("left-ventricle", "right-ventricle", "interventricular-septum")]; F["wall"] = np.minimum.reduce(W_) * 1000; del W_
v = co(fat) * 1000; t = faces_(fat); d, e = at("wall", v)[t].max(1), at("cor", v)[t].max(1); hid = (d < -0.28) | (e < -0.17); dry = (d < 0.03) | (e < 0.03); bm = bmesh.new(); bm.from_mesh(fat.data); bm.faces.ensure_lookup_table(); n0 = len(t); seen = {bm.faces[i] for i in np.flatnonzero(dry)}; gone = [bm.faces[i] for i in np.flatnonzero(hid)]; dead = []; k = 0          # what hangs together only under the skin of the muscle counts as loose
def pieces(bm, seen):
    for f0 in bm.faces:
        if f0 in seen: continue
        st = [f0]; seen.add(f0); grp = []
        while st:
            x = st.pop(); grp.append(x)
            for e in x.edges:
                for y in e.link_faces:
                    if y not in seen: seen.add(y); st.append(y)
        yield grp
for grp in pieces(bm, seen):
    lo = min(at("wall", np.array([v_.co for x in grp[::7] for v_ in x.verts]) * 1000)); A_ = sum(x.calc_area() for x in grp) * 1e6
    if A_ > 60: print("  island of fat: %.0f mm2 round" % A_, np.mean([x.calc_center_median() for x in grp], 0).round(3))
    if A_ < 420 or lo > 1.2: dead += grp; k += 1
bmesh.ops.delete(bm, geom=dead + gone, context="FACES"); bm.to_mesh(fat.data); bm.free(); print("  fat: %d of %d triangles lay hidden, %d crumbs dropped, %d left" % (hid.sum(), n0, k, len(fat.data.polygons))); apply(fat, "SMOOTH", factor=0.5, iterations=3)
v, t = co(fat) * 1000, faces_(fat); s = ss(np.maximum(at("Dv", v), 0), 0.135, 1.035) * (1 - ss(at("cor", v), 0.725, 0.025)); i, j = np.r_[t[:, [0, 1, 2]].T.ravel(), t[:, [1, 2, 0]].T.ravel()], np.r_[t[:, [1, 2, 0]].T.ravel(), t[:, [0, 1, 2]].T.ravel()]; d = np.maximum(np.bincount(i, minlength=len(v)), 1)
for _ in range(6): s = 0.5 * s + 0.5 * np.bincount(i, s[j], len(v)) / d
s = s - 0.15; p = s > 0; n = p[t].sum(1); E = []; T = [t[n == 3]]          # s: how yellow the painter makes it (paint.py, its noise left out). Where it is so thin that muscle or vessel show through, it ends, along an even line: shown alone it is yellow to its edge, and on the closed heart nothing changes
for m in (1, 2): q = t[n == m]; k = np.argmax(p[q] == (m == 1), 1); a, b, c = (q[np.arange(len(q)), (k + o) % 3] for o in range(3)); o = len(v) + sum(map(len, E)); ab, ac = o + np.arange(len(q)), o + len(q) + np.arange(len(q)); E += [np.c_[a, b], np.c_[a, c]]; T += [np.c_[a, ab, ac]] if m == 1 else [np.c_[ab, b, c], np.c_[ab, c, ac]]
E = np.sort(np.concatenate(E), 1); u, i = np.unique(E, axis=0, return_inverse=True); T = np.concatenate(T); T = np.where(T < len(v), T, len(v) + i.ravel()[np.maximum(T - len(v), 0)]); w = s[u[:, 0]] / (s[u[:, 0]] - s[u[:, 1]]); v = np.vstack([v, v[u[:, 0]] + w[:, None] * (v[u[:, 1]] - v[u[:, 0]])]); k, T = np.unique(T, return_inverse=True); bpy.data.objects.remove(fat, do_unlink=True); fat = newob("surface-fat", v[k] * MM, T.reshape(-1, 3))
bm = bmesh.new(); bm.from_mesh(fat.data); P = [(sum(x.calc_area() for x in grp) * 1e6, grp) for grp in pieces(bm, set())]; print("  fat, cut where it is thinner than a third of a millimeter: pieces of %s mm2, %d smaller ones dropped (%.0f mm2)" % (sorted((round(a) for a, _ in P if a > 50), reverse=True), sum(a <= 50 for a, _ in P), sum(a for a, _ in P if a <= 50))); bmesh.ops.delete(bm, geom=[x for a, grp in P if a <= 50 for x in grp], context="FACES"); bm.to_mesh(fat.data); bm.free()
put(fat, "zone", np.zeros(len(fat.data.vertices))); thin(fat, 24000); v, t = co(fat), faces_(fat); E, n = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0, return_counts=True); E = E[n == 1]; i, j = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]; d = np.bincount(i, minlength=len(v)); b = d == 2
for _ in range(4): v[b] = 0.5 * v[b] + 0.5 * (np.stack([np.bincount(i, v[j, a], len(v)) for a in range(3)], 1) / np.maximum(d, 1)[:, None])[b]          # thinning leaves teeth along its edge
setco(fat, v); smooth(fat); tick("fat")
bpy.ops.wm.save_as_mainfile(filepath=out + "/parts_a.blend"); import pickle; pickle.dump({k: v[1:] for k, v in DENSE.items()}, open(out + "/dense.pkl", "wb")); print("PIECES", " ".join("%s:%d" % (o.name, len(o.data.polygons)) for o in O if o.type == "MESH"), "TOTAL", sum(len(o.data.polygons) for o in O if o.type == "MESH")); tick("saved")
