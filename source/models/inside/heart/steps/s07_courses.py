# Where every coronary vessel runs, and the distance fields the fat is made from.
# The courses are the template's own centre lines. Ours, by rule: a little winding, how branches join, and the last stretch of each end, which tapers and sinks into the muscle.
import sys; sys.path.insert(0, sys.argv[sys.argv.index("--") + 1]); from tl import *; from vox import *; import json, heapq
here, out = args()[:2]; bpy.ops.wm.open_mainfile(filepath=out + "/atlas.blend"); O = bpy.data.objects; T = time.time()
def tick(s):
    global T; print("TIME %-44s %.2fs" % (s, time.time() - T), flush=True); T = time.time()
with bpy.data.libraries.load(out + "/clear.blend") as (a_, b_): b_.objects = ["LV2", "RV2", "core2"]
for o_, n_ in zip(b_.objects, ("LV_wall", "RV_wall", "septum")): bpy.context.scene.collection.objects.link(o_); o_.name = n_
bpy.context.view_layer.update()
def capped(o, name):
    d = dup(o, name); bm = bmesh.new(); bm.from_mesh(d.data); bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0); bmesh.ops.triangulate(bm, faces=bm.faces); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(d.data); bm.free(); d.data.update(); return d
def outer_solid(o, name, maxd=0.030):
    d = dup(o, name); bm = bmesh.new(); bm.from_mesh(d.data); b = BVHTree.FromBMesh(bm); bm.faces.ensure_lookup_table(); inner = []
    for f in bm.faces: n = f.normal; c = f.calc_center_median(); h = b.ray_cast(c + n * 2e-5, n, maxd); inner.append(h[0] is not None and h[1].dot(n) < 0)
    for _ in range(3):
        new = []
        for f in bm.faces: nb = [inner[g.index] for e in f.edges for g in e.link_faces if g is not f]; s = sum(nb) + (1 if inner[f.index] else 0); new.append(s * 2 > len(nb) + 1)
        inner = new
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if inner[f.index]], context="FACES"); bm.to_mesh(d.data); bm.free(); keep_biggest(d); return capped(d, name + "_c")
g = Grid((-0.060, -0.100, 0.404), (0.092, 0.048, 0.560), 0.0006); print("grid", g.n, "%.1fM" % (np.prod(g.n) / 1e6)); I = [g.o[i] + np.arange(g.n[i]) * g.h for i in range(3)]
def plane(p, nn): nn = np.array(nn, float); nn /= np.linalg.norm(nn); return ((I[0] - p[0] * MM)[:, None, None] * nn[0] + (I[1] - p[1] * MM)[None, :, None] * nn[1] + (I[2] - p[2] * MM)[None, None, :] * nn[2]).astype(np.float32)
def S(o, band=8): return sdf(g, *mesh_arrays(o), band=band)
def fill(o, ends, thr=0.0003):
    a = S(o); sol = a < thr
    for p, nn in ends: sol = sol | (plane(p, nn) > 0)
    b = ~flood(~sol)
    for p, nn in ends: b &= plane(p, nn) < 0
    return dist_from_mask(g, b, band=8)
F = {n: S(O[n]) for n in ("heart_left_ventricle", "heart_right_ventricle", "right_cardiac_atrium", "left_cardiac_atrium")}
hu = {n: sdf(g, *hull([O[n]]), band=12) for n in ("mitral_valve", "aortic_valve", "tricuspid_valve", "pulmonary_valve")}
aorta = S(capped(O["ascending_aorta"], "c_a")); trunk = S(outer_solid(O["pulmonary_trunk"], "o_t")); csin = S(capped(O["coronary_sinus"], "c_cs"))
ivc = fill(O["inferior_vena_cava_a"], [((0, 0, 412), (0, 0, -1)), ((0, 0, 449), (0.2, 0, 1))]); svc = fill(O["superior_vena_cava"], [((0, 0, 558), (0, 0, 1)), ((0, 0, 506), (0, 0, -1))], 0.0005); pv = [S(outer_solid(O["pulmonary_vein_" + k], "o_" + k)) for k in ("L_sup", "L_inf", "R_sup", "R_inf")]; tick("all distance fields")
def cavity(shell, plugs, close=0):
    solid = shell < 0
    for p in plugs: solid = solid | (p < 0)
    if close: d = dist_from_mask(g, solid, band=int(close / g.h) + 4); f_ = d < close; cav = ~flood(~f_) & ~f_; dc = dist_from_mask(g, cav, band=int(close / g.h) + 4); return (dc < close) & ~solid
    return ~flood(~solid) & ~solid
rac = cavity(F["right_cardiac_atrium"], [hu["tricuspid_valve"] - 0.005, svc - 0.002, ivc - 0.002, csin - 0.002], 0.0035); lac = cavity(F["left_cardiac_atrium"], [hu["mitral_valve"]] + pv, 0.0045)
X = (I[0] - 0.0261)[:, None, None] * 0.493 + (I[1] + 0.0145)[None, :, None] * -0.754 + (I[2] - 0.4746)[None, None, :] * -0.433
lvc = cavity(F["heart_left_ventricle"], [(X - 0.004).astype(np.float32)]); rvc = cavity(F["heart_right_ventricle"], [hu["tricuspid_valve"], hu["pulmonary_valve"]]); del X
walls = np.minimum.reduce([S(O["LV_wall"], 10), S(O["RV_wall"], 10), S(O["septum"], 10)])
vent = (F["heart_left_ventricle"] < 0) | lvc | (F["heart_right_ventricle"] < 0) | rvc | (hu["mitral_valve"] < 0) | (hu["tricuspid_valve"] < 0) | (walls < 0)
body = vent | (F["right_cardiac_atrium"] < 0) | rac | (F["left_cardiac_atrium"] < 0) | lac | (hu["aortic_valve"] < 0) | (hu["pulmonary_valve"] < 0)
Db = dist_from_mask(g, body, band=20); Dv = dist_from_mask(g, vent, band=20); R = 0.0055; Dc = dist_from_mask(g, Db < R, band=20) + R
Dv = blur(dist_from_mask(g, Dv < 0.0032, band=24) + 0.0032, 2.6)          # the one outer skin all three muscle parts share: narrow clefts closed, steps and voxel rings smoothed away
sst_ = lambda x, a, b: (lambda u: u * u * (3 - 2 * u))(np.clip((x - a) / (b - a), 0, 1)); pc, pa = np.array((17.5, -42.8, 508.3)) * MM, np.array((-.13, .59, .80)); pa /= np.linalg.norm(pa); A_ = [g.o[i] + np.arange(g.n[i]) * g.h - pc[i] for i in range(3)]; ah = (A_[0][:, None, None] * pa[0] + A_[1][None, :, None] * pa[1] + A_[2][None, None, :] * pa[2]).astype(np.float32); ar = np.sqrt(np.maximum(A_[0][:, None, None] ** 2 + A_[1][None, :, None] ** 2 + A_[2][None, None, :] ** 2 - ah ** 2, 0))
SLOPE = (sst_(ar, 0.036, 0.024) * sst_(ah, -0.046, -0.030) * sst_(ah, 0.006, 0.000) * sst_(A_[1][None, :, None], 0.002, -0.008) * sst_(A_[0][:, None, None], 0.016, 0.008)).astype(np.float32); Dv = Dv * (1 - SLOPE) + SLOPE * blur(dist_from_mask(g, Dv < 0.010, band=34) + 0.010, 5.0); RING = np.minimum(np.maximum(ar - 0.0129, -(ah + 0.0095)), np.maximum(np.maximum(ar - 0.0132, -(ah + 0.0095)), ah + 0.0024)).astype(np.float32); del ah, ar          # under the trunk's root the right ventricle narrows in one even slope, without a step where the muscle sleeve begins
tick("closed surface")          # grooves bridged: a ball 5.5 mm in radius cannot get in
def tri(a, p):
    q = g.index(p); i = np.clip(np.floor(q).astype(int), 0, np.array(g.n) - 2); f = q - i; r = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1): r = r + a[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz] * np.where(dx, f[:, 0], 1 - f[:, 0]) * np.where(dy, f[:, 1], 1 - f[:, 1]) * np.where(dz, f[:, 2], 1 - f[:, 2])
    return r
gx = np.gradient(blur(Dc, 1.5), g.h); gv = np.gradient(blur(Dv, 2.0))
def unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def nrm(p): return unit(np.stack([tri(a, p) for a in gx], 1))
def nrv(p): return unit(np.stack([tri(a, p) for a in gv], 1))
CL = json.load(open(out + "/cl.json"))
def line(n, comp=0, rev=False): P = np.array([p[1:4] for p in CL[n][comp]["pieces"]]) * MM; k = np.array([p[0] for p in CL[n][comp]["pieces"]]); _, u = np.unique(k, return_index=True); P = P[u]; return P[::-1] if rev else P
def arcs(P): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
def resample(P, step): s = arcs(P); t = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1)); return np.stack([np.interp(t, s, P[:, i]) for i in range(3)], 1)
def sm(P, s):
    n = len(P); r = int(3 * s)
    if n <= r + 1: return P
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum(); Q = np.vstack([2 * P[0] - P[r:0:-1], P, 2 * P[-1] - P[-2:-r - 2:-1]]); return np.stack([np.convolve(Q[:, i], k, mode="valid") for i in range(3)], 1)
W = 0.00055                                                                       # vessel wall outside the inside width: the thin end of what X5 measured in life
def widths(P, tab, from_end=False):                                               # tab: [(distance along in mm, outside width in mm)]
    s = arcs(P) * 1000; s = s[-1] - s if from_end else s; t = np.array(tab, float); return np.interp(s, t[:, 0], t[:, 1]) / 2 * MM
def even(P, dia, wall): L = np.linspace(0, 1, len(P)); return np.interp(L, np.linspace(0, 1, len(dia)), dia) / 2 * MM + wall
LOW = dict.fromkeys(("diagonal", "left-marginal", "right-marginal", "posterior-interventricular"), 0.02) | dict.fromkeys(("posterior-vein", "small-vein", "anterior-vein-1", "anterior-vein-2"), -0.12)          # the side branches lie half in the muscle
SINK = 0.34                                                                       # a vessel's middle lies at least this share of its radius above the muscle: a good third of its width is let into a bed
def settle(P, rf, lift, sink=None):
    P = resample(P, 0.001); r = rf(P)
    for it in range(12): d = tri(Dc, P); Q = P + nrm(P) * (r * lift - d)[:, None] * 0.7; P = sm(Q, 2.0)
    for it in range(25):                                                          # no deeper into the ventricles than its bed; the soft atria give way instead
        push = np.clip(rf(P) * (SINK if sink is None else sink) - tri(Dv, P), 0, None)
        if push.max() < 1.5e-4: break
        P = P + nrv(P) * push[:, None] * 0.8; P = sm(P, 1.5)
    return P, rf(P)
def wind(P, amp, wave, seed, hold=0.006):
    """a slow, uneven swing from side to side along the surface; the first few mm stay where they are"""
    s = arcs(P); rng = np.random.default_rng(seed); x = np.linspace(0, s[-1], max(4, int(s[-1] / (wave * MM)) * 2 + 2)); y = rng.normal(size=len(x)) * np.where(np.arange(len(x)) % 2, 1, -1) * 0.5 + np.where(np.arange(len(x)) % 2, 0.6, -0.6)
    f = np.interp(s, x, y); f = sm(np.stack([f] * 3, 1), wave / 5)[:, 0]; side = unit(np.cross(unit(np.gradient(P, axis=0)), nrm(P))); return P + side * (f * amp * MM * np.clip(s / max(hold, 1e-6), 0, 1))[:, None]
# ---- one entry per vessel: name, a(rtery) or v(ein), course, outside radius. All run from their thick end to their thin end, but for the great vein, which runs with its blood
LAY = {}
def put(n, k, P, r): LAY[n] = [k, P, r]
L0 = [("left-anterior-descending", "left_anterior_descending_artery", 0, False, [3.7, 3.4, 2.9, 2.4, 1.9], 1.0, 16), ("circumflex", "diagonal_branch_of_left_anterior_descending_artery", 0, False, [3.4, 3.1, 2.6, 2.0], 0.6, 11), ("diagonal", "diagonal_branch_of_anterior_descending_branch_of_left_coronary_artery", 0, False, [2.0, 1.7, 1.3], 1.1, 10),
      ("left-marginal", "left_marginal_branch", 0, False, [2.2, 1.9, 1.4], 1.4, 12), ("right-coronary", "right_coronary_artery", 0, True, [3.9, 3.8, 3.5, 3.0, 2.6], 1.0, 14), ("right-marginal", "right_marginal_artery", 0, False, [2.0, 1.7, 1.3], 1.1, 11), ("posterior-interventricular", "right_posterior_descending_artery", 0, False, [2.4, 2.1, 1.5], 1.0, 11)]
for q, (n, src, c, rev, dia, amp, wave) in enumerate(L0): P, r = settle(line(src, c, rev), lambda P, d=dia: even(P, d, W), -0.05 if n not in LOW else LOW[n] - 0.05, LOW.get(n)); P = wind(P, amp, wave, 20 + q); put(n, "a", P, even(P, dia, W))
gc, cs = line("great_cardiac_vein")[::-1], line("coronary_sinus")                 # the template files the vein's stretch round the left edge as the sinus: here it is one course, divided afterwards at the sinus's measured length
if np.linalg.norm(cs[0] * 1000 - (2.3, -16.3, 450.2)) < np.linalg.norm(cs[-1] * 1000 - (2.3, -16.3, 450.2)): cs = cs[::-1]
D_ = np.linalg.norm(gc[:, None] - cs[None], axis=2); D_[:len(gc) // 2] = 9; i, j = np.unravel_index(D_.argmin(), D_.shape); V0 = resample(np.vstack([gc[:i + 1], cs[j + 1:]]), 0.001); V0 = sm(V0, 3.0)
GV = [(0, 10.6), (8, 9.9), (22, 8.2), (38, 6.4), (50, 5.0), (66, 3.9), (92, 3.0), (104, 2.8), (130, 2.1), (170, 1.7), (215, 1.2)]
SINK = 0.18; P, r = settle(V0, lambda P: widths(P, GV, True), 0.0); u_ = np.clip((arcs(P) * 1000 - 95) / 25, 0, 1)[:, None]; P = wind(P, 1.7, 22, 41, hold=0.0) * u_ + wind(P, 2.1, 24, 43, hold=0.0) * (1 - u_); put("great-vein", "v", P, widths(P, GV, True)); print("  great vein and sinus: one course of %.0f mm" % (arcs(P)[-1] * 1000))
for q, (n, src, c, dia, amp, wave) in enumerate((("middle-vein", "middle_cardiac_vein", 0, [4.0, 3.0, 2.3, 1.7], 1.0, 13), ("small-vein", "small_cardiac_vein", 0, [2.1, 1.8, 1.3], 0.9, 10), ("posterior-vein", "posterior_vein_of_left_ventricle", 0, [2.6, 2.1, 1.5], 1.7, 15), ("anterior-vein-1", "anterior_cardiac_vein", 0, [1.8, 1.5, 1.2], 0.9, 9), ("anterior-vein-2", "anterior_cardiac_vein", 1, [1.8, 1.5, 1.2], 0.9, 9))):
    SINK = 0.18; P, r = settle(line(src, c), lambda P, d=dia: even(P, d, W * 0.5), LOW.get(n, 0.0), LOW.get(n)); P = wind(P, amp, wave, 60 + q); put(n, "v", P, even(P, dia, W * 0.5))
# ---- the anterior veins cross the groove on their own, into the right atrium
fRA = dist_from_mask(g, (F["right_cardiac_atrium"] < 0) | rac, band=40); gRA = np.gradient(blur(fRA, 1.0), g.h); STEM = {}
for n in ("anterior-vein-1", "anterior-vein-2"):
    P = LAY[n][1]; d_ = tri(fRA, P); q = P[int(d_.argmin())].copy()
    for _ in range(80):
        dd = float(tri(fRA, q[None])[0])
        if dd < 0.0004: break
        n_ = np.array([float(tri(a_, q[None])[0]) for a_ in gRA]); q = q - n_ / (np.linalg.norm(n_) + 1e-9) * min(0.0006, dd)
    STEM[n] = q.copy()
# ---- branches leave their parent on its own line, slanting the way the blood runs
def graft(child, parent, lead, reach=6.0):
    """lead > 0: the join lies this many mm nearer the parent's start"""
    k, P, r = LAY[child]; Q = LAY[parent][1]; s = arcs(Q) * 1000; i = int(np.linalg.norm(Q - P[0], axis=1).argmin()); j = int(np.argmin(np.abs(s - (s[i] - lead)))); a = arcs(P) * 1000; m = int(np.argmax(a > reach)); t = np.linspace(0, 1, 12)[:, None]; A, B = Q[j], P[m]; L = np.linalg.norm(B - A)
    ta = unit(np.gradient(Q, axis=0))[j] * np.sign(lead); tb = unit(P[m + 1] - P[m - 1]); C1, C2 = A + ta * L * 0.38, B - tb * L * 0.36; J = (1 - t) ** 3 * A + 3 * (1 - t) ** 2 * t * C1 + 3 * (1 - t) * t * t * C2 + t ** 3 * B
    P2 = resample(np.vstack([J, P[m + 1:]]), 0.001); r2 = np.interp(np.linspace(0, 1, len(P2)), np.linspace(0, 1, len(r)), r); LAY[child] = [k, P2, r2]
graft("circumflex", "left-anterior-descending", 1e-3, 5.0); graft("diagonal", "left-anterior-descending", 3.0); graft("left-marginal", "circumflex", 4.0, 11.0); graft("right-marginal", "right-coronary", 3.0); graft("posterior-interventricular", "right-coronary", 3.0)
graft("middle-vein", "great-vein", -4.0, 8.0); graft("small-vein", "great-vein", -2.0, 6.0); graft("posterior-vein", "great-vein", -7.0, 14.0)
b = LAY["left-anterior-descending"][1][0]; lm = line("left_coronary_artery", 0, True); ax = np.array((-.56, -.07, .83)); ax /= np.linalg.norm(ax); c = np.array((9.3, -27.7, 497.5)) * MM; q = lm[0] - c; h = q @ ax; rad = q - h * ax; root = c + h * ax + rad / np.linalg.norm(rad) * 0.0098
t1 = unit(LAY["left-anterior-descending"][1][3] - b); mid = lm[(np.linalg.norm(lm - b, axis=1) > 0.003)]; P = resample(sm(resample(np.vstack([root, mid, b]), 0.0006), 3.0), 0.0006); P[-1] = b; put("left-main", "a", P, np.interp(np.linspace(0, 1, len(P)), [0, .15, .85, 1], [2.95, 2.80, 2.70, 2.42]) * MM)
P = LAY["right-coronary"][1]; q = P[0] - c; h = q @ ax; rad = q - h * ax; root = c + h * ax + rad / np.linalg.norm(rad) * 0.0098; J = np.linspace(0, 1, 12)[:, None] * (P[0] - root) + root; P = resample(sm(np.vstack([J[:-1], P]), 2.0), 0.001); put("right-coronary", "a", P, even(P, [3.9, 3.8, 3.5, 3.0, 2.6], W))
print("  left main %.1f mm long, right coronary %.0f mm" % (arcs(LAY["left-main"][1])[-1] * 1000, arcs(P)[-1] * 1000))
# ---- arteries and veins part ways: side by side they slide apart, where they cross the vein goes over
def clash():
    w = 0; k = 0
    for x in LAY.values():
        for y in LAY.values():
            if x[0] == "a" and y[0] == "v": D = np.linalg.norm(x[1][:, None] - y[1][None], axis=2); q = x[2][:, None] + y[2][None] - D; w = max(w, q.max() * 1000); k += (q.max(1) > 0.0005).sum()
    return "%d points, worst %.1f mm" % (k, w)
print("  arteries and veins in each other before:", clash()); LL = list(LAY.values())
for it in range(60):
    mv = [np.zeros_like(x[1]) for x in LL]
    for i, x in enumerate(LL):
        for j, y in enumerate(LL):
            if not (x[0] == "a" and y[0] == "v"): continue
            d = x[1][:, None] - y[1][None]; D = np.linalg.norm(d, axis=2); nd = x[2][:, None] + y[2][None] + 0.0003 - D
            if nd.max() <= 0: continue
            tx = unit(np.gradient(x[1], axis=0)); ty = unit(np.gradient(y[1], axis=0))
            for side, (p_, q_, nn, tt, uu, sg, sh, m_) in enumerate(((x, y, nd, tx, ty, 1, 0.3, mv[i]), (y, x, nd.T, ty, tx, -1, 0.7, mv[j]))):
                k = nn.argmax(1); g_ = nn[np.arange(len(k)), k]; h = np.flatnonzero(g_ > 0); u = p_[1][h] - q_[1][k[h]]; N = nrm(p_[1][h]); par = np.abs((tt[h] * uu[k[h]]).sum(1)) > 0.77; t_ = unit(u - (u * N).sum(1)[:, None] * N)
                m_[h] += np.where(par[:, None], t_ * sh * g_[h][:, None], N * g_[h][:, None] * (0.9 if side else 0.0))
    if max(np.abs(m).max() for m in mv) < 1e-4: break
    for n, x, m in zip(LAY, LL, mv):
        P = x[1] + 0.6 * sm(m, 2.0); push = np.clip(x[2] * LOW.get(n, 0.2) - tri(Dv, P), 0, None); P = P + nrv(P) * push[:, None] * 0.8; Q = sm(P, 1.0); Q[0] = x[1][0]; x[1] = Q
print("  after %d rounds:" % (it + 1), clash())
for n, E in STEM.items():                                                         # a bow over the right coronary artery
    k, P, r = LAY[n]; i = int(np.linalg.norm(P - E, axis=1).argmin()); a_, n_ = P[i], nrm(((P[i] + E) / 2)[None])[0]; E = E + unit(E - a_) * 0.0015; rv = float(r.max() * 1.05); Lc = E - a_; up = 0.0008; x = LAY["right-coronary"]
    s_ = np.clip(((x[1] - a_) @ Lc) / (Lc @ Lc), 0, 1); foot = a_ + s_[:, None] * Lc; D = np.linalg.norm(x[1] - foot, axis=1); j = int(D.argmin()); up = max(up, float((x[1][j] - foot[j]) @ n_) + float(x[2][j]) + rv + 0.0002)
    while i > 3 and i > len(P) * 0.8 and np.linalg.norm(E - P[i]) < 2.4 * up: i -= 1
    if i < len(P) - 1 and i > len(P) * 0.6: P, r = P[:i + 1], r[:i + 1]
    elif i < len(P) - 1: LAY["anterior-vein-3"] = ["v", P[i:].copy(), r[i:].copy()]; P, r = P[:i + 1], r[:i + 1]          # it runs past its way out: the other limb becomes a vessel of its own
    rv = max(rv, float(r[-1])); a_ = P[i]; t_ = np.linspace(0, 1, 24)[:, None]; Q = (1 - t_) ** 2 * a_ + 2 * t_ * (1 - t_) * ((a_ + E) / 2 + n_ * 2 * up) + t_ ** 2 * E; rb = np.interp(t_[:, 0], [0, .4, 1], [r[-1], rv, rv])
    for q in range(80):          # round the artery, not through its far side
        d = Q[:, None] - x[1][None]; b = np.linalg.norm(d, axis=2) - x[2][None]; j = b.argmin(1); u = np.clip(rb + 0.00015 - b[np.arange(24), j], 0, None); u[0] = 0; Q = Q + unit(d[np.arange(24), j]) * u[:, None]
        if u.max() < 2e-5: break
        if q < 70: Q[1:-1] = 0.5 * Q[1:-1] + 0.25 * (Q[2:] + Q[:-2])
    LAY[n] = [k, P, r]; LAY[n + "-bridge"] = ["v", Q, rb]; print("  bridge of %s: %.1f mm long, %.1f mm high, %.2f mm clear of the artery" % (n, 1000 * np.linalg.norm(E - a_), 1000 * up, 1000 * (b.min(1) - rb)[1:].min()))
tick("courses laid")
# ---- the ends run on over the muscle, taper and sink into it
sk = to_mesh(g, Dv, "skin"); keep_biggest(sk); sv_, sf = mesh_arrays(sk); print("  skin of the ventricles: %d points" % len(sv_)); E_ = np.concatenate([sf[:, [0, 1]], sf[:, [1, 2]], sf[:, [2, 0]]]).astype(np.int64); E_ = np.unique(np.sort(E_, 1), axis=0); w_ = np.linalg.norm(sv_[E_[:, 0]] - sv_[E_[:, 1]], axis=1)
nb = [[] for _ in range(len(sv_))]
for (a, b), w in zip(E_.tolist(), w_.tolist()): nb[a].append((b, w)); nb[b].append((a, w))
def near(p): return int(np.linalg.norm(sv_ - p, axis=1).argmin())
lab = np.argmin(np.stack([S(O[n], 10) for n in ("LV_wall", "RV_wall", "septum")]), 0)[tuple(np.round(g.index(sv_)).astype(int).T)]          # which of the three pieces lies under each point of the skin
def run_on(n, L, r1=0.32, seed=0, home=None):                                     # home: the piece the vessel is lifted with; its end stays on it, and it keeps clear of every other vessel
    k, P, r = LAY[n]; s0 = near(P[-1]); d0 = unit(P[-1] - P[-min(9, len(P))]); rng = np.random.default_rng(seed); dist = {s0: 0.0}; prev = {}; h = [(0.0, s0)]; done = set(); others = np.concatenate([np.c_[x[1], x[2]] for m, x in LAY.items() if m != n]); others = others[np.linalg.norm(others[:, :3] - P[-1], axis=1) < L * 1.5 + 0.01]
    ball = np.flatnonzero(np.linalg.norm(sv_ - P[-1], axis=1) < L * 1.6); toll = np.ones(len(sv_)); toll[ball] = [1 + 9 * max(0.0, 1 - q / 0.0022) for q in (np.min(np.linalg.norm(others[:, :3] - p, axis=1) - others[:, 3]) - r[-1] for p in sv_[ball])] if len(others) else 1.0
    if home is not None: toll = toll * np.where(lab == home, 1, 4)
    while h:
        d, x = heapq.heappop(h)
        if x in done: continue
        done.add(x)
        if d > L * 6: continue
        for y, w in nb[x]:
            u = sv_[y] - sv_[s0]; c_ = toll[y] + 1.6 * rng.random(); q = d + w * c_
            if q < dist.get(y, 9e9): dist[y] = q; prev[y] = x; heapq.heappush(h, (q, y))
    far = {x: np.linalg.norm(sv_[x] - sv_[s0]) for x in done}; top = min(L, max(far.values())); ids = np.array([x for x in done if 0.75 * top < far[x] <= top]); v = sv_[ids] - sv_[s0]; along = (v @ d0) / np.linalg.norm(v, axis=1); t = ids[int(np.argmax(along - 0.30 * np.array([dist[x] for x in ids]) / L - (0.8 * (toll[ids] > 1.5))))]
    path = [t]
    while path[-1] != s0: path.append(prev[path[-1]])
    Q = sv_[path[::-1]]; Q = sm(resample(Q, 0.0006), 2.6); Q = resample(Q, 0.001); m = len(Q); u = np.linspace(0, 1, m + 1)[1:]; r2 = (r[-1] * (1 - u) ** 0.75 + r1 * MM * u ** 0.8)
    lift = (tri(Dv, P[-1][None])[0] / r[-1]) * (1 - u) - 0.75 * u; Q = Q - nrv(Q) * tri(Dv, Q)[:, None] + nrv(Q) * (lift * r2)[:, None]; w = np.clip(np.arange(m) / 8, 0, 1)[:, None]; Q = Q * w + (P[-1] + (Q - Q[0])) * (1 - w) * 1.0
    A = sm(np.vstack([P, Q]), 1.6); A[:len(P) - 8] = np.vstack([P, Q])[:len(P) - 8]; LAY[n] = [k, A, np.r_[r, r2]]; print("  %-28s runs on for %.0f mm, by rule" % (n, arcs(Q)[-1] * 1000)); return len(P)
KEEP = {}
def back_on(n, L, seed, home): k, P, r = LAY[n]; LAY[n] = [k, P[::-1], r[::-1]]; m = run_on(n, L, seed=seed, home=home); k, P, r = LAY[n]; LAY[n] = [k, P[::-1], r[::-1]]; KEEP[n] = len(P) - m          # a vein whose course begins at its thin end
run_ = lambda n, L, seed, home: KEEP.update({n: run_on(n, L, seed=seed, home=home)})
def thin_out(n, L):                                                               # the last stretch of a vessel thins out and sinks in on its own course
    k, P, r = LAY[n]; s = arcs(P); u = np.clip((s - s[-1]) / L + 1, 0, 1); q = r * (1 - u) ** 0.75 + 0.32 * MM * u ** 0.8; d = tri(Dv, P); LAY[n] = [k, P + nrv(P) * ((d / r * (1 - u) - 0.75 * u) * q - d)[:, None] * (u > 0)[:, None], q]; KEEP[n] = int((u <= 0).sum())
for n, a, b in (("posterior-interventricular", 0, 0.056), ("middle-vein", 0, 0.068), ("great-vein", 0.011, 9)): k, P, r = LAY[n]; j = (arcs(P) >= a) & (arcs(P) <= b); LAY[n] = [k, P[j], r[j]]          # at the tip the template runs the two of the back groove through the two of the front one: here they stop short of it, by rule
run_("posterior-interventricular", 0.011, 5, 2); thin_out("middle-vein", 0.013); run_("left-anterior-descending", 0.017, 0, 0); back_on("great-vein", 0.014, 31, 0)          # the four that meet at the tip first: each ends short of the others
for q, (n, L, o) in enumerate((("diagonal", 0.022, 0), ("left-marginal", 0.020, 0), ("circumflex", 0.011, 0), ("right-marginal", 0.022, 1), ("posterior-vein", 0.018, 0), ("small-vein", 0.018, 1), ("anterior-vein-3", 0.014, 1))): run_(n, L, (1, 2, 3, 4, 8, 9, 10)[q], o)
thin_out("right-coronary", 0.014)          # its end stays with the core and is seen from all sides once the left wall is off
k, P, r = LAY["great-vein"]; t_ = unit(P[-1] - P[-5]); e_ = unit(np.array((-.83, -.17, .54)) + 0.4 * t_); i = int(np.searchsorted(arcs(P), arcs(P)[-1] - 0.008)); A, B, ta = P[i], P[-1] + e_ * 0.004, unit(P[i + 1] - P[i - 1]); L_ = np.linalg.norm(B - A); u = np.linspace(0, 1, 16)[1:, None]          # the coronary sinus turns into the right atrium and ends inside its wall, not beside it; (-.83, -.17, .54) is the shortest way to the hollow there
LAY["great-vein"] = [k, np.vstack([P[:i + 1], (2 * u ** 3 - 3 * u ** 2 + 1) * A + (u ** 3 - 2 * u ** 2 + u) * L_ * ta + (3 * u ** 2 - 2 * u ** 3) * B + (u ** 3 - u ** 2) * L_ * e_]), np.r_[r[:i + 1], np.full(len(u), r[-1])]]; print("  the coronary sinus turns by %.0f degrees into the right atrium" % math.degrees(math.acos(t_ @ e_)))
nn, nq, nm = (np.array(v) for v in ((-.814, -.164, .557), (-.353, -.623, -.699), (-.461, .765, -.449)))          # into the atrium, along its wall in the direction the sinus leans, and across
for n, back, u_, reach in (("small-vein", 6.5, .32 * nq - .95 * nn, 13.0), ("middle-vein", 6.0, .1 * nq - .75 * nn - .65 * nm, 9.0)):          # both enter the sinus through its outer side, a little before its mouth
    k, P, r = LAY[n]; Q = LAY["great-vein"][1]; A = Q[int(np.searchsorted(arcs(Q), arcs(Q)[-1] - back * MM))]; m = int(np.argmax(arcs(P) > reach * MM)); B, tb = P[m], unit(P[m + 1] - P[m - 1]); L_ = np.linalg.norm(B - A); t = np.linspace(0, 1, 18)[:, None]
    P2 = np.vstack([(1 - t) ** 3 * A + 3 * (1 - t) ** 2 * t * (A + unit(u_) * L_ * .47) + 3 * (1 - t) * t * t * (B - tb * L_ * .42) + t ** 3 * B, P[m + 1:]]); LAY[n] = [k, P2, np.r_[np.interp(np.linspace(0, m, 18), np.arange(m + 1), r[:m + 1]), r[m + 1:]]]; KEEP[n] += len(P2) - len(P)
k, P, r = LAY["posterior-vein"]; Q = LAY["great-vein"][1]; x = LAY["circumflex"]; m = int(np.argmax(arcs(P) > 0.010)); s = arcs(Q); A = Q[int(np.abs(s - s[np.linalg.norm(Q - P[m], axis=1).argmin()] - 0.006).argmin())]; t = np.linspace(0, 1, 20)[:, None]          # it crosses the artery right beside its mouth: laid anew over it, in one low bow into the middle of the great vein
J = np.vstack([(1 - t) ** 2 * A + 2 * t * (1 - t) * (P[m] - unit(P[m + 3] - P[m]) * np.linalg.norm(P[m] - A) * 0.5) + t ** 2 * P[m], P[m + 1:]]); h = np.arange(19)
for q in range(400):
    d = J[1:20, None] - x[1][None]; b = np.linalg.norm(d, axis=2) - x[2][None]; j = b.argmin(1); J[1:20] += unit(d[h, j]) * np.clip(r[0] + 0.00015 - b[h, j], 0, None)[:, None]; J[5:20] += nrv(J[5:20]) * np.clip(r[0] * 0.4 - tri(Dv, J[5:20]), 0, None)[:, None]
    if q < 385: J[1:20] = 0.5 * J[1:20] + 0.25 * (J[2:21] + J[:19])
LAY["posterior-vein"] = [k, J, np.r_[np.interp(t[:, 0] * m, np.arange(m + 1), r[:m + 1]), r[m + 1:]]]; KEEP["posterior-vein"] += len(J) - len(P)
for n in ("anterior-vein-1", "anterior-vein-2"): back_on(n, 0.018, 40 + len(n), 1)
tick("ends run on"); print("  arteries and veins in each other now:", clash())
for n, (k, P, r) in LAY.items(): print("  %-28s %s %4.0f mm, outside width %.1f to %.1f, first (%.0f,%.0f,%.0f) last (%.0f,%.0f,%.0f), deepest in the ventricles %.2f mm" % (n, k, arcs(P)[-1] * 1000, 2000 * r[0], 2000 * r[-1], *(P[0] * 1000), *(P[-1] * 1000), 1000 * (tri(Dv, P) - r).min()))
Drvb = dist_from_mask(g, (F["heart_right_ventricle"] < 0) | rvc, band=20); Dlvb = dist_from_mask(g, (F["heart_left_ventricle"] < 0) | lvc, band=20); atb = dist_from_mask(g, (F["right_cardiac_atrium"] < 0) | rac | (F["left_cardiac_atrium"] < 0) | lac, band=20); gvb = np.minimum(np.minimum(aorta, trunk), np.minimum(svc, ivc))
SN = np.empty(len(sk.data.vertices) * 3); sk.data.vertices.foreach_get("normal", SN); np.savez(out + "/skin.npz", v=sv_ * 1000, f=sf.astype(np.int32), n=SN.reshape(-1, 3).astype(np.float32), wall=lab.astype(np.int8), up=(tri(atb, sv_) * 1000).astype(np.float32))
for n, a in dict(Dc=Dc, Dv=Dv, Db=Db, gvb=gvb, root=np.minimum(aorta, trunk), atb=atb, Drvb=Drvb, Dlvb=Dlvb).items(): np.save(out + "/f_%s.npy" % n, (a * 1000).astype(np.float16))
np.save(out + "/f_Clv.npy", (dist_from_mask(g, lvc, band=20) * 1000).astype(np.float16))
np.savez(out + "/grid.npz", o=g.o * 1000, n=np.array(g.n), h=g.h * 1000)
np.savez(out + "/courses.npz", names=np.array(list(LAY)), kind=np.array([x[0] for x in LAY.values()]), rule=np.array([KEEP.get(n, -1) for n in LAY]), **{"P_" + n: x[1] * 1000 for n, x in LAY.items()}, **{"r_" + n: x[2] * 1000 for n, x in LAY.items()}); tick("fields saved")
# ---- inside both ventricles, which the template leaves nearly bare: a net of ridges (trabeculae carneae) with free bridges, by rule; densest toward the tip, none in the ways out
sst = lambda x, a, b: (lambda u: u * u * (3 - 2 * u))(np.clip((x - a) / (b - a), 0, 1))
def vnoise(q, seed):
    L = np.random.default_rng(seed).random((32, 32, 32)); i = np.floor(q).astype(int); f = q - i; f = f * f * (3 - 2 * f); r = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): r = r + L[(i[:, 0] + a) % 32, (i[:, 1] + b) % 32, (i[:, 2] + c) % 32] * np.where(a, f[:, 0], 1 - f[:, 0]) * np.where(b, f[:, 1], 1 - f[:, 1]) * np.where(c, f[:, 2], 1 - f[:, 2])
    return r
from refit import loft; M0 = np.array((26.1, -14.5, 474.6)); FR = np.array(((-0.816, -0.574, 0.071), (-0.303, 0.318, -0.898), (0.493, -0.754, -0.433)))          # toward the wall between the ventricles, toward the underside, toward the tip
def net(u, seed, size, hw):                                                       # ridges along the borders of long, uneven cells: 1 on a border, 0 beyond hw mm from it
    sc = 1 / np.array(size, float); q = u * sc + 0.45 * np.stack([vnoise(u / 14.0 + 40, seed + k) for k in (1, 2, 3)], 1); i = np.floor(q).astype(int); J = np.random.default_rng(seed).random((32, 32, 32, 3)); d1 = np.full(len(q), 9e9); d2 = d1.copy(); c1 = np.zeros_like(q); c2 = c1.copy()
    for k in np.ndindex(3, 3, 3):
        c = i + np.array(k) - 1; c_ = c + J[tuple((c % 32).T)]; d = ((q - c_) ** 2).sum(1); a = d < d1; b = ~a & (d < d2); d2 = np.where(a, d1, np.where(b, d, d2)); c2 = np.where(a[:, None], c1, np.where(b[:, None], c_, c2)); d1 = np.where(a, d, d1); c1 = np.where(a[:, None], c_, c1)
    return np.clip(1 - ((d2 - d1) / 2 / np.linalg.norm((c2 - c1) * sc, axis=1) / hw) ** 2, 0, 1) ** 0.7
OUT = plane((17.5, -42.8, 508.3), (-.13, .59, .80))                                # height over the ring of the pulmonary valve
def ridges(hollow, seed, high, where, sink=None):                                 # how far the lining rises into the hollow; sink: how far it is set back first, so that the wall keeps its measure
    C = dist_from_mask(g, hollow, band=20); ix = np.argwhere((C < 0.0004 + (0 if sink is None else 0.0015)) & (C > -0.0050)); u = (g.pts(ix) * 1000 - M0) @ FR.T; q = high * where(u, OUT[tuple(ix.T)] * 1000) * np.maximum(net(u, seed, (8, 8, 19), 2.1) * (0.7 + 0.6 * vnoise(u / 9.0 + 60, seed + 9)), 0.55 * net(u, seed + 20, (5, 5, 10), 1.3))
    if sink is not None: s = np.zeros(g.n, np.float32); s[tuple(ix.T)] = where(u, OUT[tuple(ix.T)] * 1000); C = C - blur(s, 1.5) * sink; del s
    Q = np.zeros(g.n, np.float32); Q[tuple(ix.T)] = q * MM; return C, blur(Q, 0.8)
def bridges(C, seed, want, where, own, high):                                     # free strands that span from ridge to ridge a little above the lining
    rng = np.random.default_rng(seed); G = np.gradient(blur(C, 1.5), g.h); ix = np.argwhere(np.abs(C) < 0.0003); u = (g.pts(ix) * 1000 - M0) @ FR.T; ix = ix[(where(u, OUT[tuple(ix.T)] * 1000) > 0.75) & (np.abs(own[tuple(ix.T)]) > 0.0025)]; pt = g.pts(ix); si = own[tuple(ix.T)] < 0; got = []; f = np.full(g.n, 0.01, np.float32)
    for i in rng.permutation(len(pt))[:4000]:
        if len(got) == want: break
        n = -unit(np.array([tri(a, pt[i][None])[0] for a in G])); ax = FR[2] - (FR[2] @ n) * n
        if np.linalg.norm(ax) < 0.4 or (got and min(np.linalg.norm(pt[i] - p) for p in got) < 0.0085): continue
        ax = unit(ax); t = rng.uniform(0.35, 1.25) * rng.choice((-1, 1)); q = pt[i] + rng.uniform(0.011, 0.015) * (math.cos(t) * ax + math.sin(t) * np.cross(n, ax)); j = int(np.linalg.norm(pt - q, axis=1).argmin()); q = pt[j]
        if si[j] != si[i] or not 0.009 < np.linalg.norm(q - pt[i]) < 0.017: continue
        x = np.linspace(-0.12, 1.12, 15)[:, None]; P = pt[i] * (1 - x) + q * x + n * (0.0010 + high * MM * 4 * np.clip(x * (1 - x), -0.2, 1)); 
        if tri(C, P[4:11]).max() > -0.0016 or tri(C, P[7:8])[0] < -0.0062: continue
        got.append((pt[i] + q) / 2); o = loft("br", P * 1000, np.interp(x[:, 0], [0, .3, .7, 1], [1.5, 0.95, 0.9, 1.4]), seg=10); np.minimum(f, S(o, 14), out=f); bpy.data.objects.remove(o, do_unlink=True)
    print("  %d free bridges" % len(got)); return f
def smin(a, b, k): h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return b * (1 - h) + a * h - k * h * (1 - h)
def dress(hollow, A, B, seed, high, where, want, arch, sink=None):                           # both walls round a hollow get their share of the ridges
    C, Q = ridges(hollow, seed, high, where, sink); own = A - B; br = bridges(C, seed + 5, want, where, own, arch); add = np.maximum(C, -(C + Q)); add = np.where(br < 0.002, smin(add, br, 0.0012), add); k = (Q > 1e-5) | (br < 0.002); e0 = (A < 0).sum() + (B < 0).sum()
    if sink is not None: A, B = np.where(sink > 0, np.maximum(A, -C), A), np.where(sink > 0, np.maximum(B, -C), B); np.save(out + "/f_Clv.npy", (C * 1000).astype(np.float16))
    A, B = np.where(k, np.minimum(A, np.maximum(add, own)), A), np.where(k, np.minimum(B, np.maximum(add, -own)), B); print("  ridges and bridges add %.1f cm3" % (((A < 0).sum() + (B < 0).sum() - e0) * g.h ** 3 * 1e6)); return A.astype(np.float32), B.astype(np.float32)
def in_left(u, o): s = u[:, 0] / (np.hypot(u[:, 0], u[:, 1]) + 1e-6); a = 15 + 17 * sst(s, 0.1, 0.7); return sst(u[:, 2], a, a + 24)          # the upper half of the wall between the ventricles is smooth on the left
def in_right(u, o): return sst(u[:, 2], 26, 46) * sst(-o, 20, 36)
LVf, SEf = S(O["LV_wall"], 14), S(O["septum"], 14)
with bpy.data.libraries.load(out + "/clear.blend") as (a_, b_): b_.objects = ["papillary_muscle_of_heart_anterolateral", "papillary_muscle_of_heart_posteromedial"]
PM = list(b_.objects); [bpy.context.scene.collection.objects.link(o) for o in PM]; bpy.context.view_layer.update(); foot = np.minimum.reduce([S(o, 14) for o in PM]); bpy.data.batch_remove(PM)
LVn, SEn = dress(lvc, LVf, SEf, 11, 3.0, in_left, 16, 2.2, 0.0015 * sst(foot, 0.0005, 0.0050)); del foot          # but not under the feet of the papillary muscles, which stand on the old lining
bed = np.full(g.n, 0.01, np.float32)
for n, (k, P, r) in LAY.items():
    j = r > 0.0007
    if "bridge" not in n and j.sum() > 6: o = loft("b_" + n, P[j] * 1000, r[j] * 1000, seg=16); np.minimum(bed, S(o, 14), out=bed); bpy.data.objects.remove(o, do_unlink=True)
RVf = S(O["RV_wall"], 14); w3 = [LVn, RVf, SEn]; allw = np.minimum.reduce(w3); layer = np.maximum(np.maximum(Dv, -Dv - 0.0018 - 0.006 * SLOPE), allw - 0.0021 - 0.006 * SLOPE); layer = np.maximum(layer, np.where(SLOPE > 0, np.minimum(0.0022 - dist_from_mask(g, rvc, band=12), allw), -1)); layer = np.maximum(layer, -RING); new = []          # and none of it inside the ring of the pulmonary valve
for i, a in enumerate(w3): other = np.minimum(w3[i - 1], w3[i - 2]); new.append(np.minimum(np.maximum(a, Dv + 0.0012), np.maximum(layer, blur(a - other, 3.0) - 0.00025)).astype(np.float32))          # the outermost 1.8 mm is one skin, divided between the parts along smooth lines; clefts at the seams go to the nearest part
nz = gv[2] / np.sqrt(gv[0] ** 2 + gv[1] ** 2 + gv[2] ** 2 + 1e-12); thick = (0.0029 + 0.0008 * sst(-nz, 0.35, 0.8) + 0.0005 * sst(OUT, -0.034, -0.022) + 0.02 * sst(OUT, -0.015, -0.009)).astype(np.float32); del nz          # the right ventricle's wall as thin as measured after death (H4 table 2, men: front 2.8, side 2.9, underside 3.7, way out 3.4 mm); the template's is 5 to 9. It stays as it is only under the ring of the pulmonary valve
gone = (new[1] < 0) & (Dv < -thick); rvc |= gone; print("  the right ventricle's wall gives up %.1f of its %.1f cm3" % (gone.sum() * g.h ** 3 * 1e6, (new[1] < 0).sum() * g.h ** 3 * 1e6)); del gone; new[1] = np.maximum(new[1], -(Dv + thick))
deep = plane(M0, FR[2]); far = dist_from_mask(g, lvc, band=40) - 0.0125 - 0.006 * sst(deep, 0.040, 0.026); cut = np.maximum.reduce([-far, Dv + thick, 0.003 - new[0], -(np.minimum(new[2], 0) + 1)]); cut = np.maximum(cut, np.where(deep < 0.024, 0.01, -0.01)); gone = (cut < 0) & (new[2] < 0); print("  the lower half of the wall between the ventricles gives up %.1f cm3 on its right side: 13 mm are left, the average after death (H4), and the ridges" % (gone.sum() * g.h ** 3 * 1e6)); new[2] = np.maximum(new[2], -cut); rvc |= gone; del far, cut, gone
even = dist_from_mask(g, dist_from_mask(g, rvc, band=12) < 0.0022, band=12) + 0.0022; even = dist_from_mask(g, dist_from_mask(g, even < 0, band=14) < -0.0030, band=14) - 0.0030; k = (deep > 0.022) & (OUT < -0.016) & (hu["tricuspid_valve"] > 0.006) & (new[0] > 0.0015)          # the template's thin flaps and round holes on that side go: thinner than 4 mm the muscle is taken away, narrower than 6 mm the hollow is closed
flap, hole = k & (even < 0) & ~rvc & (Dv < -thick), k & (even > 0) & rvc; new[2] = np.where(flap, np.maximum(new[2], -even), np.where(hole & (new[2] < new[1]), np.minimum(new[2], -even), new[2])); new[1] = np.where(flap, np.maximum(new[1], -even), np.where(hole & (new[2] >= new[1]), np.minimum(new[1], -even), new[1])); rvc = (rvc | flap) & ~hole; print("  flaps of %.2f cm3 taken off, holes of %.2f cm3 closed" % (flap.sum() * g.h ** 3 * 1e6, hole.sum() * g.h ** 3 * 1e6)); del even, k, flap, hole, deep
new[1], new[2] = dress(rvc, new[1], new[2], 31, 2.4, in_right, 16, 2.0); del thick; np.save(out + "/f_Crv.npy", (dist_from_mask(g, rvc, band=20) * 1000).astype(np.float16))
LVb, RVb, SEb = LVn, RVf, SEn; LVn, RVn, SEn = (np.maximum(a, -(bed - 0.00006)) for a in new); print("  beds of the vessels take %.2f cm3 of muscle" % (sum(((a < 0) & (b >= 0)).sum() for a, b in zip(new, (LVn, RVn, SEn))) * g.h ** 3 * 1e6))
# under the great vein the bed breaks through the thin upper rim of the left wall in a row of slots: there the skin is closed again, hidden by the vessel
c_ = np.array((0.039, -0.002, 0.4735)); g2 = Grid(c_ - 0.018, c_ + 0.018, g.h); i_ = np.round((g2.o - g.o) / g.h).astype(int); s_ = tuple(slice(a, a + k) for a, k in zip(i_, g2.n)); d_ = np.sqrt(sum(q ** 2 for q in np.ix_(*(g2.o[k] + np.arange(g2.n[k]) * g.h - c_[k] for k in range(3)))))
skin = dist_from_mask(g2, dist_from_mask(g2, LVn[s_] < 0, band=16) < 0.0019, band=16) + 0.0019; skin = np.maximum.reduce([skin, 0.0002 - SEn[s_], np.clip((d_ - 0.0115) / 0.003, 0, 1) * 0.01]); print("  the rim of the left wall is closed under the great vein, %.2f cm3" % (((skin < 0) & (LVn[s_] >= 0)).sum() * g.h ** 3 * 1e6)); LVn[s_] = np.minimum(LVn[s_], skin)
for n_, f_ in (("LV_wall", LVn), ("RV_wall", RVn), ("septum", SEn)): o = to_mesh(g, blur(f_, 0.5), n_ + "_r"); keep_biggest(o); bpy.data.objects.remove(O[n_], do_unlink=True); o.name = n_; stats(o, n_)
bpy.data.batch_remove([o for o in O if o.name not in ("LV_wall", "RV_wall", "septum")]); bpy.ops.wm.save_as_mainfile(filepath=out + "/walls.blend"); tick("ridges in both ventricles")
