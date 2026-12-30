# The four valves, shut, with their cords and papillary muscles.
import sys; sys.path.insert(0, sys.argv[sys.argv.index("--") + 1]); from tl import *; from valves import *
here, out, hdr = args()[:3]; bpy.ops.wm.read_factory_settings(use_empty=True); O = bpy.data.objects
Z = np.load(out + "/atlas.npz"); W = lambda n: Z[n + "_v"].astype(float) * 1000; D = math.radians
lf = mat("leaflet", hexc("#e9d8b6"), 0.42); cd = mat("cord", hexc("#efe6d2"), 0.4); mu = mat("muscle", hexc("#8a5648"), 0.55)
mv = Frame((23.5, -16.1, 474.4), (.493, -.754, -.433)); tv = Frame((-3.5, -47.9, 459.4), (.73, -.67, -.11)); av = Frame((9.3, -27.7, 497.5), (-.56, -.07, .83)); pv = Frame((17.5, -42.8, 508.3), (-.13, .59, .80))
rm = ring_from(W("mitral_valve"), mv); rtv = ring_from(W("tricuspid_valve"), tv); toA = mv.loc(av.c)[1]; toS = tv.loc(np.array([20, -45, 455.]))[1]
# mitral: the front leaflet on a third of the ring, facing the aorta; the back one on two thirds, in three scallops
c1, c2 = toA - D(60), toA + D(60); ax = np.array([math.cos(toA), math.sin(toA)]); r1, r2 = rm(np.array([c1]))[0][0], rm(np.array([c2]))[0][0]; p, q = np.array([math.cos(c1), math.sin(c1)]) * r1, np.array([math.cos(c2), math.sin(c2)]) * r2
def smile(k, s):
    u = s if k == 0 else 1 - s; m = (p + q) / 2 - ax * np.linalg.norm(p - q) * 0.56
    return ((1 - u) ** 2)[:, None] * p + (2 * u * (1 - u))[:, None] * (2 * m - (p + q) / 2) + (u ** 2)[:, None] * q - ax * (0.9 * (np.sin(3 * math.pi * u) ** 2 - .5) * np.sin(math.pi * u))[:, None]
M, em = leaflets("mitral-valve", mv, rm, [(c1, c2), (c2, c1 + 2 * math.pi)], smile, lf, notch={1: (0.35, 0.66)}, seed=4)
# tricuspid: a front, a back and a septal leaflet
t0, t1, t2 = toS - D(52), toS + D(52), toS + D(190); hub = np.array([math.cos(toS), math.sin(toS)]) * 5.0; cor = [t0, t1, t2]
def star(k, s):
    def arm(j, u): r = rtv(np.array([cor[j]]))[0][0]; d = np.array([math.cos(cor[j]), math.sin(cor[j])]) * r - hub; return hub + u[:, None] * d + ((0.13, -0.10, 0.12)[j] * np.sin(math.pi * u) + 0.02 * np.sin(4 * math.pi * u))[:, None] * np.array([-d[1], d[0]])
    u = np.abs(2 * s - 1); return np.where((s < .5)[:, None], arm(k, u), arm((k + 1) % 3, u))
T, et = leaflets("tricuspid-valve", tv, rtv, [(t0, t1), (t1, t2), (t2, t0 + 2 * math.pi)], star, lf, depth=6.5, thick=(1.1, 0.7), seed=8)
# Both arterial valves have a corner that faces the other valve: the two cusps on the septum's side of the pulmonary valve look at the right and left cusp of the aortic one (University of Minnesota,
# Atlas of Human Cardiac Anatomy, cardiac valve nomenclature). The template's coronary openings then lie in the middle of two aortic cusps.
fa, fp = av.loc(pv.c)[1], pv.loc(av.c)[1]; turn = lambda x: [x, x + D(120), x + D(240)]
P_ = pockets("pulmonary-valve", pv, 12.2, -8.0, 5.0, turn(fp), lf, thick=0.55, nod=0.6, belly=2.8, band=2.8, dip=2.6, bend=(-0.05, 0.07, -0.06), hub=(-0.6, 0.4))
A_ = pockets("aortic-valve", av, 9.6, -5.5, 5.5, turn(fa), lf, belly=2.2, band=2.6)
cl = {"left main": (12.0, -24.0, 509.0), "right coronary": (0.1, -39.0, 505.7)}; mids = [math.degrees(x + D(60)) % 360 for x in turn(fa)]
print("aortic cusps face", [round(x) for x in mids], "| openings at", {k: round(math.degrees(av.loc(v)[1]) % 360) for k, v in cl.items()}, "| pulmonary corner towards the aorta at %.0f" % (math.degrees(fp) % 360))
tips = []
for n, A, B in (("papillary_muscle_of_heart_anterolateral", (59.7, -60.1, 455.3), (31.5, -24.2, 483.4)), ("papillary_muscle_of_heart_posteromedial", (58.9, -58.5, 452.5), (31.9, -25.8, 458.8))):      # set back by 19 mm to leave room for cords
    A, B = np.array(A), np.array(B); L = np.linalg.norm(B - A); d = (B - A) / L; v = W(n); o = newob(n, v * MM, Z[n + "_f"], mu); t = (v - A) @ d; axis = A + np.outer(t, d); k = (L - 19) / L
    v = A + np.outer(t * k, d) + (v - axis) * np.where(t / L > 0.75, np.clip(1.1 - 0.3 * (t / L - 0.75) / 0.25, 0.8, 1.1), 1.0)[:, None]; p = A + d * (L - 20.5)
    if n.endswith("medial"):                                                      # by rule: the atlas's back muscle ends 44 mm from the corner of the ring that it holds (measured 21.0 +- 5.4, H47), so deep that every edge of the leaflets lies nearer to the front one. It is brought up under that corner, clear of the septum
        p1, d1 = np.array((30.2, -28.4, 457.2)), np.array((-.652, .619, .434)); d1 /= np.linalg.norm(d1); w = np.cross(d, d1); w = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]); v = p1 + (v - p) @ (np.eye(3) + w + w @ w / (1 + d @ d1)).T; p, d = p1, d1
    setco(o, v * MM); smooth(o); tips.append((p, -d)); q = W("mitral_valve"); print(n, "length now %.0f mm, tip %.1f mm from the ring" % (L - 19, np.linalg.norm(q[np.abs((q - mv.c) @ mv.a) < 4] - p, axis=1).min()))
pr = []
for n, tip in (("papillary_muscle_of_heart_anterior", (7.7, -69.3, 456.2)), ("papillary_muscle_of_heart_medial", (22.6, -50.4, 441.9)), ("papillary_muscle_of_heart_posterior", (8.5, -59.7, 435.5))): o = newob(n, W(n) * MM, Z[n + "_f"], mu); smooth(o); into = W(n).mean(0) - np.array(tip); pr.append((np.array(tip), into / np.linalg.norm(into)))
np.savez(out + "/tips.npz", **{k: np.r_[t[0], t[1]] for k, t in zip(("anterolateral", "posteromedial", "anterior", "medial", "posterior"), tips + pr)}); C1, n1, e1 = cords("mitral-cords", em[::2], tips, cd); C2, n2, e2 = cords("tricuspid-cords", et[::2], pr, cd, step_=2.5, r0=0.40, r1=0.16, seed=5, small=True); print("cords: mitral %d trunks %d ends, tricuspid %d trunks %d ends" % (n1, e1, n2, e2))
for o in M + T + P_ + A_ + [C1, C2]: stats(o)
bpy.ops.wm.save_as_mainfile(filepath=out + "/core.blend")
setup(res=(760, 760), samples=24, hdr=hdr, strength=0.9); sun(-35, 50, 2); allv = M + T + P_ + A_
shot(out + "/c_top.png", allv, az=0, el=62); shot(out + "/c_aortic.png", A_, az=20, el=62); shot(out + "/c_mit.png", M, az=200, el=35); shot(out + "/c_cords.png", M + [C1, O["papillary_muscle_of_heart_anterolateral"], O["papillary_muscle_of_heart_posteromedial"]], az=70, el=-5)
