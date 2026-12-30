"""Ligaments and cartilages of the hip girdle, hip, knee, ankle and sole, fitted to the bones of this body (mm here, metres in the files).

    python3 build.py                  every part, then joints-lower.glb, parts.json, reshaped.npz (one to four minutes, with the load of the computer)
    python3 build.py menisci hip ...  only these parts, each kept in tmp/out/ (keys: PARTS below, and quads)
    python3 build.py files            the three files from what is in tmp/out/

Every part is drawn once, for the left side, and laid on the bones of each side: the right side's bones are looked at in a mirror and the result is turned round again.
"""
import json, os, subprocess, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kit import *
from vessels import vessels, vessels_of_others
from scipy import ndimage as nd
from scipy.spatial import ConvexHull


class Side:
    """S('tibia'): the shin bone of this side, on the left (the right one seen in a mirror); S['sacrum']: a part in the middle of the body"""
    def __init__(s, name): s.name, s.mirror = name, name == 'right'
    def __call__(s, part): return B(f'{s.name}-{part}', s.mirror)
    def __getitem__(s, part): return B(part, s.mirror)


def MADE(S, piece, part, _kept={}):
    """a part of another new piece of the body as it is now"""
    import glb
    if piece not in _kept: _kept[piece] = {n: (v * 1000, f) for n, _, v, f in glb.meshes(f'{ROOT}/models/body/{piece}/{piece}.glb')}
    v, f = _kept[piece][f'{S.name}-{part}']; return Solid(v * [-1, 1, 1], f[:, ::-1]) if S.mirror else Solid(v, f)


def VESSEL(S, part): return MADE(S, 'pelvis-vessels', part)


def lining(S, top, _kept={}):
    """The skin of the source is a closed wall 2 mm thick; this is its inner face alone, up to height `top` on this side: what lies in the wall or beyond it counts as inside."""
    if (S.name, top) not in _kept:
        K = S['skin']; c = K.v[K.f]; f = K.f[(c[:, :, 2].max(1) < top) & (c[:, :, 0].min(1) > 5)]; lab = pieces(len(K.v), f)[f[:, 0]]; keep = []
        for i in np.unique(lab):                                                                                # from the inner face one looks through the wall once: 2 hits
            g = f[lab == i]; t = K.v[g[np.linspace(0, len(g) - 1, 25).astype(int)]]; n = unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])); keep += [g] if (G.rays(K.v, K.f, t.mean(1) + .02 * n, n)[0] % 4 == 2).mean() > .5 else []
        _kept[S.name, top] = Solid(K.v, np.concatenate(keep), whole=False)
    return _kept[S.name, top]


# ---------------------------------------------------------------------------------------------------- knee
def heights(solid, x0, x1, y0, y1, z, down, step=.5):
    """how high the surface is that is first met from height z, over a plan: a map (x, y), nan where nothing is met"""
    xs, ys = np.arange(x0, x1, step), np.arange(y0, y1, step); X, Y = np.meshgrid(xs, ys, indexing='ij'); o = np.stack([X.ravel(), Y.ravel(), np.full(X.size, float(z))], 1); return (z + (-1 if down else 1) * solid.hit(o, A(0, 0, -1 if down else 1))).reshape(X.shape)


# the two menisci in plan: at each place the outer and the inner edge (x, y), the height of the rim, and how much of a root it is there (0: free, lying on the cartilage of the shin bone; 1: grown into the bone)
INNER = [((69.6, -106), (68.6, -100.4), 2., 1), ((65, -107), (64.6, -100.2), 2.8, .8), ((59.2, -106.4), (60, -98.2), 4.4, .15), ((52, -102.9), (54.2, -94.8), 5, 0), ((45, -97.2), (50.2, -90.2), 5.3, 0), ((40.2, -89), (47.4, -85), 5.6, 0), ((38, -80), (46.2, -78.8), 5.8, 0), ((38.8, -71.4), (47.6, -73.8), 6, 0),
         ((42.8, -64.2), (50.4, -71.6), 6.2, 0), ((49.4, -60), (53.8, -70.6), 6.2, 0), ((55.6, -60.6), (57, -70.8), 5.6, .1), ((60.6, -63.4), (60, -71.4), 4.4, .45), ((64.4, -67.2), (62.6, -72.8), 3, .85), ((67.6, -71), (64.8, -75.4), 2, 1)]
OUTER = [((73, -93.4), (73.4, -88.2), 1.9, 1), ((77, -95.6), (77.6, -88.4), 2.8, .8), ((82.1, -98), (83.5, -90.3), 4.5, .15), ((88.8, -100), (89.2, -92), 5, 0), ((96.5, -98.1), (94.2, -90.1), 5.3, 0), ((102.8, -92.4), (97, -86.4), 5.5, 0), ((107.2, -84.7), (97.8, -81.9), 5.6, 0), ((107.8, -76.4), (97.6, -77.3), 5.6, 0),
         ((104.7, -68.6), (95.3, -73.8), 5.8, 0), ((98.8, -63.2), (91.9, -72.3), 5.8, 0), ((90.5, -62), (87.7, -71.9), 5.6, 0), ((83.7, -64.6), (83.3, -73.2), 4.8, .1), ((78.3, -68.4), (79.1, -75.2), 3.6, .5), ((74, -71.8), (75.6, -77.4), 2.6, .9), ((70.4, -73.6), (71.8, -78.4), 1.8, 1)]


def menisci(S):
    """Two wedges between the bones, with room above and below for the joint cartilage that the source body lacks; their ends run flat into the shin bone between its two humps."""
    from scipy.interpolate import PchipInterpolator as Q
    T, F = S('tibia'), S('femur'); x0, x1, y0, y1 = 28, 120, -120, -44; top, bot = heights(T, x0, x1, y0, y1, 395, True), heights(F, x0, x1, y0, y1, 340, False); bot[bot > 420] = np.nan
    gy, gx = np.gradient(top, .5); ok = np.isfinite(top) & (top > 353) & (np.hypot(gx, gy) < 1.3)                                          # the plateau; beyond its edge the lower face goes on level
    i = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True); flat = nd.gaussian_filter(top[tuple(i)], 2.2); at = lambda m, p: nd.map_coordinates(m, [(p[:, 0] - x0) / .5, (p[:, 1] - y0) / .5], order=1, mode='nearest')
    i = nd.distance_transform_edt(~np.isfinite(top), return_distances=False, return_indices=True); real = top[tuple(i)]; roof = nd.gaussian_filter(np.minimum(np.where(np.isfinite(bot), bot, 390.), 390.), 1.6); roof = np.minimum(roof, np.where(np.isfinite(bot), bot + .3, 390.)); out = []
    for W, m in ((INNER, 41), (OUTER, 41)):
        c = np.array([[*a, *b, h, g] for a, b, h, g in W], float); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff((c[:, :2] * .6 + c[:, 2:4] * .4), axis=0), axis=1))]; tip = np.array([0, .4, 1.3, 2.8, 4.8])
        u = np.r_[tip, np.linspace(7.2, t[-1] - 7.2, m - 10), t[-1] - tip[::-1]]; c = np.stack([Q(t, c[:, k])(u) if k > 3 else CS(t, c[:, k])(u) for k in range(6)], 1); O, I, h, root = c[:, :2], c[:, 2:4], c[:, 4], c[:, 5]
        d = np.minimum(u, t[-1] - u); wide = np.maximum(.3, np.sqrt(np.maximum(0, 1 - (1 - np.minimum(d / 3, 1)) ** 2)))[:, None]; mid = (O + I) / 2; O, I = mid + (O - mid) * wide, mid + (I - mid) * wide                          # rounded ends
        r = np.array([0, .3, .62, .92]); k = 4; R = np.zeros((m, 2 * k + 3, 3)); thin = .3 + .8 * root                                       # ring: lower face from the thin edge outwards, the rim, upper face back
        for j, q in enumerate(r):
            p = I + (O - I) * q; base = at(flat, p) * (1 - root) + at(real, p) * root; gap = np.maximum(at(roof, p) - base, 1.); low = base + np.clip(.3 * gap - .25, .28, 2.2 - .7 * q) * (1 - root) - .7 * root
            up = np.minimum(low + thin + (h - thin + .7 * root) * q ** 1.05, base + gap - np.clip(.26 * gap - .1, .35, 2.)); up = np.maximum(up, low + np.minimum(thin, .3 + .4 * q)); R[:, j] = np.c_[p, low]; R[:, 2 * k + 2 - j] = np.c_[p, up]
        for j in range(R.shape[1]): R[2:-2, j, 2] = nd.gaussian_filter1d(R[:, j, 2], .8, mode='nearest')[2:-2]
        for _ in range(3): d, g = T(R[2:-2, k + 3:]); R[2:-2, k + 3:] += g * np.maximum(0, .75 - d)[..., None]
        e = unit(O - I); lo, hi = R[:, k - 1, 2], R[:, k + 3, 2]
        for j, (z, b) in enumerate(((.12, .62), (.5, 1.), (.86, .66))): R[:, k + j] = np.c_[O - e * .08 * np.linalg.norm(O - I, axis=1)[:, None] + e * (b * (.35 + .16 * h) * wide[:, 0])[:, None], lo + (hi - lo) * z]
        for a, b, hh in ((0, 1, 1.), (-1, -2, 1.)):                                                              # the very end lies in the bone, the ring next to it already stands clear of it
            for ring, low, high in ((a, -1.2, -.7), (b, -.9, .7 * hh)):
                w = np.r_[np.zeros(k), .15, .5, .85, np.ones(k)]; q = R[ring].copy(); q[:, 2] = at(real, q); R[ring] = T.onto(q, low + (high - low) * w)
        for X in (S('patella'), F): d, g = X(R[1:-1]); R[1:-1] += g * np.maximum(0, .35 - d)[..., None]        # the kneecap sits so low in this body that it nearly touches the front end of the inner one
        out.append(unfold(*loft(R)))
    return join(*out)


def CS(t, y):
    from scipy.interpolate import CubicSpline
    return CubicSpline(t, y, bc_type='natural')


def cruciates(S):
    T, F = S('tibia'), S('femur')
    # back one: from the slope behind the plateau up over its edge, forwards and inwards to the front of the inner condyle's outer wall; its outer fibres go to the front of the mark
    pcl = cord([T.onto(A(70.4, -62, 364)[None], 3.)[0], T.onto(A(69.4, -65.4, 370.4)[None], 3.7)[0]], (T, (70.8, -59.6, 358.4), (1, 0, 0), 6.4, 5), (F, (65, -75.8, 384), (.3, -.94, -.1), 8.2, 4.6), [(0, 5.6), (.5, 5.2), (1, 5.4)], [(0, 2.8), (.5, 3.), (1, 3.1)], fan=(9, 9), walls=[(F, .3)])
    # front one: from the hollow in front of the two humps up, back and outwards, close under the front edge of the notch, to the back of the outer condyle's inner wall; its front fibres go to the top of the mark
    acl = cord([(74, -80.8, 376.6)], (T, (69.2, -89.4, 371), (-.2, -.98, 0), 7.6, 4.8), (F, (82.8, -64.8, 390.6), (0, -.26, .97), 8.4, 4.4), [(0, 3), (.3, 2.8), (.45, 2.9), (.7, 3.9), (1, 4.4)], [(0, 4.9), (.35, 4.9), (.55, 4.3), (.75, 3.6), (1, 3.2)], fan=(10, 10), walls=[(T, .3), (F, .4), (Solid(*pcl), .6)])
    return join(acl, pcl)


def collaterals(S):
    T, F, H = S('tibia'), S('femur'), S('fibula'); men = Solid(*OUT('menisci', S)); art = SOLIDS(S, 'popliteal-artery', 'popliteal-vein')
    # the deep layer of the inner one: short and thin, from the thigh bone above its joint surface to the shin bone just below its own, grown together with the rim of the inner cartilage pad on its way
    deep = band([[(34, -71.6, 392.4), (34.3, -66.4, 392.4), (36, -61.3, 392.4)], [(36.6, -78.4, 378), (36.4, -72, 378), (37, -64.4, 378)], [(36.6, -85, 366.5), (36, -76.5, 366.5), (37, -66.5, 366.5)], [(37, -88, 358.6), (36, -78, 358.2), (38, -67, 358.4)]],
                10, 5, 1.2, (F, 4), (T, 3), [(men, .2), (F, .2), (T, .2)], edge=.3, rise=4, tip=(2, 2), corner=.88, fill=(men, 4.5))
    inner = band([[(33, -71.4, 411.8), (34, -60.4, 405)], [(33, -76, 402), (32.6, -64.6, 396.6)], [(33, -84, 381), (32, -73.6, 379)], [(35, -87.4, 362), (34.6, -76.4, 361)], [(44, -92, 341), (42.6, -80, 341)], [(52, -96.4, 322), (49, -84.6, 322)], [(61.4, -99.4, 301.6), (57.6, -89, 301.6)]],
                 27, 8, ([0, .1, .25, .5, .8, 1], [1.9, 2.3, 2.4, 2.4, 2.3, 1.9]), (F, 9), (T, 16), [(art, .1), (men, .2), (F, .2), (T, .5), (Solid(*deep), .55, True)], edge=.42, rise=10, tip=(4, 4), corner=.88, core=A(75, -76, 370))
    outer = band([[(112, -79, 399.6), (111.6, -72.2, 399)], [(112.8, -76.2, 391.6), (112.6, -72.6, 391)], [(117.6, -71.4, 352), (117.2, -68.6, 352)], [(118.6, -70.6, 343), (118.6, -66, 342.6)]],
                 17, 7, ([0, .15, .3, .7, .88, 1], [2, 2.3, 2.3, 2.3, 2.3, 2]), (F, 6), (H, 9), [(men, .2), (F, .15), (T, .15), (H, .15)], edge=.3, rise=7, p=2, tip=(3.4, 3), corner=.8)
    return join(inner, outer, deep)


def patellar(S):
    """A flat strong band from the apex of the kneecap and the edges beside it, straight down in front of the joint, to the bump on the shin bone, round whose front it lies."""
    T, K = S('tibia'), S('patella')
    return band([[(69.6, -112.4, 366), (75.6, -115.6, 370), (82.6, -118, 371.6), (89.6, -116, 370), (95.6, -112.4, 366)], [(68.6, -112.4, 361.4), (75.2, -115, 361.8), (82.8, -116.2, 362), (90.4, -115, 361.8), (97.4, -112, 361.4)], [(68.8, -112, 357), (75.6, -115, 357), (83.1, -116.4, 357), (90.6, -115.2, 357), (98, -111.6, 357)],
                 [(70.2, -111.2, 348), (77, -115, 348), (84, -116.6, 348), (91, -115.4, 348), (98.2, -111.2, 348)], [(71.8, -110.6, 340), (78.2, -114.8, 340), (84.8, -117, 340), (91.4, -116, 340), (97.8, -111.2, 340)], [(72.2, -108.4, 328), (78.4, -112.8, 328), (84.6, -115.6, 328), (90.8, -114.6, 328), (96.4, -111, 328)], [(71, -105.4, 311), (77.4, -109.6, 309.6), (83.6, -112.6, 309), (89.6, -112.4, 309.6), (95.4, -110, 311)]],
                25, 11, ([0, .05, .11, .2, .3, .5, .66, .8, .92, 1], [.5, 1.5, 3.8, 5.2, 5.6, 5.7, 5.2, 3.2, 1.3, .5]), (K, 3), (T, 14), [(K, -.4), (T, .3)], edge=.34, rise=1, ends=(1, 1), turns=160, v=.25, tip=(2, 6), corner=.8, low=.4, fill=(K, 4), least=.25)


# ---------------------------------------------------------------------------------------------------- pelvis
def symphysis():
    """The disc between the two pubic bones: its two faces lie .6 mm inside the facing surfaces of the bones, its edge bulges a little, most in front, and its lower end stays above the nerves and vessels that pass under it."""
    L, R = B('left-hip-bone'), B('right-hip-bone'); under = Solid(*join(part('penis'), *[part(f'{s}-pudendal-nerve') for s in ('left', 'right')], *[(lambda V: (V.v * [-1 if s == 'right' else 1, 1, 1], V.f))(VESSEL(Side(s), 'internal-pudendal-artery')) for s in ('left', 'right')])); c, d, e = A(-116.2, 790.6), unit(A(-.667, .744)), unit(A(.744, .667)); k = 44; ph = np.arange(k) * 2 * np.pi / k
    def x(q): o = np.c_[np.zeros(len(q)), q]; l, r = L.hit(o, A(1, 0, 0)), -R.hit(o, A(-1, 0, 0)); return l, r
    u = np.cos(ph)[:, None] * d + np.sin(ph)[:, None] * e; rad = np.zeros(k)
    for i in range(k): s = np.arange(2, 24, .25); l, r = x(c + u[i] * s[:, None]); w = np.where(np.isfinite(l) & np.isfinite(r), l - r, 99.); q = np.c_[0 * s, c + u[i] * s[:, None]]; w[np.min([under(q + A(1, 0, 0) * np.nan_to_num(r + (l - r) * z)[:, None], 9.)[0] for z in (.05, .2, .35, .5, .65, .8, .95)], axis=0) < 2.4] = 99.; rad[i] = s[max(0, np.argmax(np.r_[w > np.interp(q[:, 2], [784, 796], [9, 12.4]), True]) - 1)]      # the gap gets wide in front: the disc goes so far that it narrows evenly toward its lower end
    rad = np.minimum(rad, 1 / ((abs(np.cos(ph)) / 21) ** 2.4 + (abs(np.sin(ph)) / 8) ** 2.4) ** (1 / 2.4)); rad = nd.gaussian_filter1d(rad, 2.2, mode='wrap') - .4 - np.maximum(0, np.sin(ph)); q = c + u * rad[:, None]; q = curve(np.vstack([q, q[:1]]), 41)[:-1]
    V, f, _ = fill(np.c_[np.zeros(len(q)), q], 3.4, frame=np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.]])); n = len(q); l, r = x(V[:, 1:]); l, r = l + .6, r - .6; top, bot = V + A(1, 0, 0) * l[:, None], V + A(1, 0, 0) * r[:, None]; N = len(V)
    o = V[:n]; t = unit(np.roll(o, -1, 0) - np.roll(o, 1, 0)); out = np.cross(t, A(1, 0, 0)); out *= np.sign((out * (o - o.mean(0))).sum(1))[:, None]; front = .5 + .5 * np.clip(-(out @ A(0, .744, .667)), 0, 1)
    P, F, rim = [top, bot], [f, f[:, ::-1] + N], [np.arange(n)]; at = 2 * N
    for z in (.14, .32, .5, .68, .86): P.append(top[:n] * (1 - z) + bot[:n] * z + out * (2.2 * front * np.sin(np.pi * z) ** .7)[:, None]); rim.append(np.arange(n) + at); at += n
    rim.append(np.arange(n) + N); j = np.arange(n); j1 = (j + 1) % n
    for a, b in zip(rim, rim[1:]): F += [np.stack([a[j1], a[j], b[j]], 1), np.stack([a[j1], b[j], b[j1]], 1)]
    V, F = np.vstack(P), np.vstack(F); return (V, F) if G.volume(V, F) > 0 else (V, F[:, ::-1])


def sacral(S):
    H, C = S('hip-bone'), S['sacrum']; both = Solid(*join((H.v, H.f), (C.v, C.f))); nerve, floor, glut, sciatic, plexus = S('pudendal-nerve'), S['pelvic-floor'], S('gluteus-maximus'), S('sciatic-nerve'), Solid(S('sacral-plexus').v, S('sacral-plexus').f, sure=True)
    round_it = Solid(*join(*[(x.v, x.f) for x in (S('sacral-plexus'), S('iliac-veins'), VESSEL(S, 'gluteal-arteries'))]), sure=True)      # with the vessels as the source has them
    # the front one (to the spine of the ischium): a thin fan on the back of the coccygeus muscle, in front of the pudendal nerve
    spinous = band([[(25.4, -22, 831), (19, -18, 825.4), (11.4, -14, 818.4), (11, -13.4, 811.4), (14.4, -13, 804.4)], [(32, -23.4, 827.6), (28, -20.4, 822), (25, -19, 816), (24.4, -18.6, 811), (25.6, -19.4, 806.6)], [(40, -29.4, 819.4), (39.4, -29.5, 818.1), (39, -29.6, 816.8), (38.8, -29.6, 814.8), (39.2, -30.2, 812.8)], [(47.2, -35.8, 819.2), (47, -36, 818.4), (47, -36, 817.6), (47, -36, 816.6), (47.2, -35.8, 815.6)]],
                   13, 6, ([0, .15, .5, .85, 1], [1.4, 1.9, 2.2, 2.4, 1.8]), (both, 3), (both, 2), [(floor, -1.3), (both, .1), (round_it, .15), (nerve, .15), (Solid(S('sacral-spinal-nerves').v, S('sacral-spinal-nerves').f, sure=True), .15), (S['rectum'], .15)], edge=.3, rise=5, turns=60, bend=6, p=1.8, tip=(1.5, 1))
    P = Solid(*spinous)
    # the back one: a broad base on the rear lower spine of the ilium and down the edge of the sacrum, a narrow thick middle, and a foot that spreads again along the inner margin of the sit bone and runs out forward on it. Both edges are hollow.
    tuber = band([[(56.4, -28.6, 869.4), (53.4, -26.6, 872), (49, -25, 871), (43.6, -21.6, 862.4), (37.4, -16.2, 853), (33.6, -13, 844), (27, -13.4, 836), (19.6, -10, 829.4), (14, -6.6, 822.4)], [(52.4, -26, 853), (49.6, -23, 851), (46, -19.4, 846), (41.8, -16, 838), (37, -15, 829), (31, -15.4, 821), (25, -14.8, 813)],
                  [(48.8, -22, 826), (46.8, -20.6, 823.4), (44.6, -19.4, 820), (42.2, -18.6, 816.2), (39.8, -18.4, 812.6), (37.4, -18.6, 809), (35, -19, 805.4)], [(49.8, -23.2, 806), (48.2, -22.6, 804.4), (46.5, -22.2, 802.8), (44.8, -22.2, 801.2), (43, -22.6, 799.6), (41.2, -23.2, 798), (39.4, -24, 796.4)],
                  [(55.4, -28, 796), (52.8, -27.4, 793), (50, -27.8, 789.6), (47.4, -29, 786), (44.8, -31.4, 782), (42.2, -34.6, 778), (39.6, -38.4, 774)], [(59, -31.6, 788), (56, -32.6, 783), (52.6, -34.8, 777.6), (49, -38, 772.4), (45.4, -42, 768), (42, -46.6, 764.8), (39, -51.6, 762.6)]],
                 24, 11, ([0, .12, .35, .6, .8, 1], [1.8, 2.3, 3.2, 4, 3, 1.6]), (both, 3), (H, 6), [(glut, -.4), (P, .2), (both, .15), (plexus, .15), (sciatic, .15), (nerve, .3)], edge=.25, rise=8, turns=24, bend=8, v=.25, p=1.8, tip=(5, 5), corner=.86)
    return join(spinous, tuber)


def obturator(S):
    """The sheet that closes the hole of the hip bone, laid between the two obturator muscles; at the top it ends in a free arched edge, and above that edge nerve and vessels leave the pelvis."""
    H, nerve, inner, outer = S('hip-bone'), S('obturator-nerve'), S('obturator-internus'), S('obturator-externus'); art = VESSEL(S, 'obturator-artery'); n = unit(A(.646, -.449, -.618)); C = A(42.6, -85.4, 789.6) - n * 3.2; u = unit(np.cross(n, A(0, 0, 1.))); w = np.cross(n, u)
    ph = np.radians(np.linspace(-38, 252, 49)); d = np.cos(ph)[:, None] * u + np.sin(ph)[:, None] * w; r = H.hit(np.repeat(C[None], len(ph), 0), d); r = nd.gaussian_filter1d(r, .8, mode='nearest') + .7
    o = H.onto(C + d * r[:, None], -.95); s = np.linspace(0, 1, 9)[1:-1, None]; o = np.vstack([o, o[-1] + (o[0] - o[-1]) * s + w * 5 * np.sin(np.pi * s)])      # the free edge: one even arch
    V, f, q = fill(o, 3.3, frame=np.array([u, w, n])); k = len(o); edge = np.zeros(len(V), bool); edge[:len(ph)] = True; t = .4 + .3 * np.exp(-(cKDTree(o[len(ph):]).query(V)[0] / 3) ** 2); t[edge] = .3; f = f if (normals(V, f)[k:] @ n).mean() > 0 else f[:, ::-1]
    e = np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]); e = np.vstack([e, e[:, ::-1]]); deg = np.bincount(e[:, 0], minlength=len(V))
    for i in range(60):
        m = np.stack([np.bincount(e[:, 0], V[e[:, 1], c], len(V)) for c in range(3)], 1) / deg[:, None]; V = np.where(edge[:, None], V, V + .5 * ((m - V) @ n)[:, None] * n)
        for M, room, way in ((outer, -.35, -1), (inner, -.55, 1), (art, 1.4, -1), (nerve, .3, -1)): s = M(V, 6.)[0]; V = np.where(edge[:, None], V, V + way * np.clip(t + room - s, 0, .4)[:, None] * n)
    N = normals(V, f); return shell(V + N * t[:, None], V - N * t[:, None], f, .5)


# ---------------------------------------------------------------------------------------------------- hip
HEAD, NECK = A(86.9, -78.7, 811.4), unit(A(.813, .154, -.562))                                                  # middle of the thigh bone's head, and the way its neck runs
# the capsule fibre by fibre, round the neck (0 above, 90 in front, 180 below, 270 behind): angle at the socket and at the thigh bone, mm beyond the socket's rim at which it starts, thickness at the start, at the rim, over the head, round the neck and at the thigh bone, and how many fibres on the next line stands
HIP = [(4, 20, 5.5, .8, 1.4, 1.4, 1.4, .7, 1), (16, 28, 8, 1., 2.2, 2.2, 2.1, .9, 1), (25, 36, 10, 1.3, 3.7, 3.8, 3.6, 1.2, 2), (35, 57, 10.5, 1.5, 4.2, 4.2, 4.1, 1.3, 2), (44, 75, 10.5, 1.5, 4.2, 4.3, 4.1, 1.2, 1), (46.5, 79, 10, 1.5, 4., 1.2, 1., .6, 1), (52, 96, 10, 1.5, 3.8, 1., 1., .6, 1), (57.5, 113, 9.5, 1.5, 3.9, 1.2, 1., .6, 1), (60, 117, 9, 1.5, 4.1, 4.3, 4.1, 1.2, 2),
       (71, 147, 8, 1.4, 3.8, 3.9, 3.9, 1.2, 1), (78, 156, 7, 1.2, 3., 3.1, 3., 1., 1), (87, 162, 6, .8, 1.3, 1.3, 1.4, .7, 1), (96, 164, 7, 1., 1.8, 1.8, 1.6, .7, 1), (105, 167, 9, 1.3, 2.8, 2.8, 2.2, .9, 2), (122, 172, 9, 1.3, 2.8, 2.7, 2.1, .9, 1), (134, 178, 7, .9, 1.6, 1.6, 1.5, .7, 3), (165, 193, 4, .8, 1.2, 1.2, 1.3, .7, 4), (200, 216, 3.5, .8, 1.3, 1.3, 1.4, .7, 3),
       (219, 246, 4.5, 1., 1.9, 1.9, 1.8, .8, 2), (234, 280, 5.5, 1.2, 2.8, 2.9, 2.7, 1., 4), (270, 335, 8, 1.3, 3., 3.1, 3., 1.2, 2), (288, 358, 8, 1.2, 2.7, 2.9, 2.9, 1.2, 1), (300, 368, 7, .9, 1.7, 1.7, 1.7, .8, 1), (316, 373, 6, .8, 1.3, 1.3, 1.4, .7, 3)]
HOLD = [(0, 35.5), (18, 38), (32, 42), (60, 43), (90, 42), (120, 38.5), (150, 36), (180, 31), (210, 27), (240, 23.5), (270, 23), (300, 24.5), (330, 30), (360, 35.5)]     # how far down the neck it holds on to the thigh bone


def hip(S):
    """One closed sleeve from the rim of the socket to the line between the trochanters; its thick strands are the three ligaments, turned round the neck, its thin places the capsule between them."""
    H, F = S('hip-bone'), S('femur'); U = unit(A(0, 0, 1) - NECK[2] * NECK); W = unit(np.cross(U, NECK)); W = W * -np.sign(W[1]); rh = 22.8; e = lambda th: np.cos(np.radians(th))[..., None] * U + np.sin(np.radians(th))[..., None] * W; at = lambda t, th, p: HEAD + NECK * np.asarray(t)[..., None] + e(th) * np.asarray(p)[..., None]
    K = np.array(HIP, float); K = np.vstack([K, K[:1] + np.array([360, 360] + [0] * 7)]); x = np.r_[0, np.cumsum(K[:-1, 8])]; n = int(x[-1]); from scipy.interpolate import PchipInterpolator as Q
    k = np.stack([Q(x, K[:, i])(np.arange(n)) for i in range(8)], 1); th, tf, off, T = k[:, 0], k[:, 1], k[:, 2], k[:, 3:]
    def rim(a):
        s = cut(H.v, H.f, HEAD, np.cross(NECK, e(a))); p = s.reshape(-1, 3) - HEAD; t, r = p @ NECK, p @ e(a); z = (r > rh - 2.5) & (r < rh + 13) & (abs(t) < 24); t, r = t[z], r[z]; i = (t - .9 * abs(r - rh - 3)).argmax(); return t[i], r[i]
    R = np.array([rim(a) for a in th]); R = nd.gaussian_filter1d(R, 1., axis=0, mode='wrap'); walk = [H.onto(at(R[:, 0], th, R[:, 1]), 0.)]; way = e(th) - .3 * NECK
    for i in range(12): p = walk[-1]; g = H(p)[1]; d = unit(way - (way * g).sum(1, keepdims=True) * g); walk.append(H.onto(p + d * (off / 12)[:, None], 0.))
    walk = np.array(walk); lead = np.stack([0 * off, .45 + 0 * off, 1.4 + 0 * off, off / 2]); y = (1 - lead / off) * 12; i = np.minimum(y.astype(int), 11); j = np.arange(n); grip = H.onto(walk[i, j] * (1 - y + i)[..., None] + walk[i + 1, j] * (y - i)[..., None], 0.)
    for _ in range(12): grip = H.onto(grip + .5 * ((np.roll(grip, 1, 1) + np.roll(grip, -1, 1)) / 2 - grip), 0.)        # an even line on the bone
    s = np.r_[np.linspace(0, .935, 12), .97, .991, 1]; te = np.interp(tf % 360, *np.array(HOLD, float).T); G_ = np.zeros((len(s), n, 3)); TH = np.zeros((len(s), n)); ring = np.where((tf > 25) & (tf < 155), 0, 1)
    for j in range(n):                                                                                          # each fibre in its own turned half plane: over the head, close round the neck
        u = np.linspace(0, 1, 60); t = R[j, 0] + (te[j] - R[j, 0]) * u; a = th[j] + (tf[j] - th[j]) * (.35 * u + .65 * u * u * (3 - 2 * u))
        h = 60 - F.hit(at(t, a, np.full(60, 38.)), -e(a)) - 22; h = np.interp(u, u[np.isfinite(h)], h[np.isfinite(h)]); h = np.maximum(h, np.sqrt(np.maximum(0, rh ** 2 - t ** 2)) * (t < 8)); y = h + .25; y[0] = max(y[0], R[j, 1] + .3); hull = [0]
        for i in range(1, 60):
            while len(hull) > 1 and (y[hull[-1]] - y[hull[-2]]) * (i - hull[-2]) <= (y[i] - y[hull[-2]]) * (hull[-1] - hull[-2]): hull.pop()
            hull.append(i)
        c = np.interp(np.arange(60), hull, y[hull]); z = np.maximum(nd.gaussian_filter1d(.32 * c + .68 * y, 3., mode='nearest'), y); z = nd.gaussian_filter1d(z, 1.5, mode='nearest'); z[0], z[-1] = y[0], h[-1]
        G_[:, j] = at(np.interp(s, u, t), np.interp(s, u, a), np.interp(s, u, z)); TH[:, j] = Q([0, .34, .74, 1], T[j, 1:])(s) + .7 * ring[j] * np.exp(-((s - .66) / .1) ** 2) * np.clip(2.4 - T[j, 3], 0, 1)      # the ring of fibres round the neck, not seen in front
    P = np.concatenate([grip, G_]); T = np.concatenate([T[:, 0] + (T[:, 1] - T[:, 0]) * ease(lead, 0, off), TH]); m = len(P)                                                               # P: the smooth inner face; the strands stand out on the outer one
    pull = np.r_[0, 0, 0, .4, .9, .9, .8, .6, .4, np.full(m - 12, .2), 0, 0, 0][:, None, None]                    # where a fibre leaves the socket's rim it runs straight on, it does not dip behind the rim
    for _ in range(24): L = P.copy(); L[1:-1] += .5 * pull[1:-1] * ((P[:-2] + P[2:]) / 2 - P[1:-1]) + .05 * (pull[1:-1] > 0) * ((np.roll(P, 1, 1) + np.roll(P, -1, 1)) / 2 - P)[1:-1]; P = np.where(pull > 0, press(L, [(H, .05), (F, .12)], 0, most=4), P)
    V, f = grid_faces(P, ring=True); N = normals(V, f).reshape(P.shape); N = N * np.sign((N * (P - P.mean(1, keepdims=True))).sum()); top, bot = P + N * T[..., None], P.copy()
    seam(top, bot, H, 0, T, 0., unit(P[2] - P[0])); seam(top, bot, F, m - 1, T, 0., unit(P[-3] - P[-1]))
    top[1:7] = clear(top[1:7], N[1:7], H, .4, True)                                                              # no bone shows through where the sheet is thin
    inn = [0, 1, 4, 7, 10, 13, m - 2, m - 1]; k = len(inn)
    i = inn[1:-1]; bot[i] = clear(bot[i], N[i], F, .05, True, 6, np.maximum(0, ((top[i] - bot[i]) * N[i]).sum(-1) - .35))        # nor does the inner face, which has fewer rows, cut into the ball of the joint
    b = grid_faces(bot[inn], ring=True)[1][:, ::-1] + m * n; j = np.arange(n); j1 = (j + 1) % n; q = m * n; F_ = [f, b]
    for o, i, turn in ((0, q, 1), ((m - 1) * n, q + (k - 1) * n, -1)): F_ += [np.stack([o + j, o + j1, i + j1], 1)[:, ::turn], np.stack([o + j, i + j1, i + j], 1)[:, ::turn]]
    V, f = np.vstack([top.reshape(-1, 3), bot[inn].reshape(-1, 3)]), np.vstack(F_); return unfold(V, f if G.volume(V, f) > 0 else f[:, ::-1])


# ---------------------------------------------------------------------------------------------------- ankle
def SOLIDS(S, *names): return Solid(*join(*[(x.v, x.f) for x in (S(n) if not n.startswith('*') else S[n[1:].replace('SIDE', S.name)] for n in names)]))


FIBULARIS = {'left': dict(brevis='FJ1409M', longus='FJ1410M'), 'right': dict(brevis='FJ1409', longus='FJ1410')}


def bridge(v, f, at, reach, k=12, rows=5):
    """The source's long tendon is crumpled at one place: that stretch is taken out, and even rings lead from one end of the gap to the other."""
    f = f[~(np.linalg.norm(v - at, axis=1) < reach)[f].any(1)]; a, b = rims(f); c = v[a].mean(0), v[b].mean(0); d = unit(c[1] - c[0]); x = unit(np.cross(d, A(0, 0, 1))); y = np.cross(d, x); two = 2 * np.pi; ring = np.arange(k) * two / k; ends = []
    for L, m in ((a, c[0]), (b, c[1])):                                                                         # each end of the gap, once round, with its angles and its distances from the middle
        w = np.unwrap(np.arctan2((v[L] - m) @ y, (v[L] - m) @ x)); L, w = (L, w) if w[-1] > w[0] else (L[::-1], w[::-1]); i = (w % two).argmin(); L, w = np.roll(L, -i), np.roll(w, -i) % two; w = np.maximum.accumulate(np.where(np.arange(len(w)) > len(w) / 2, np.where(w < 1, w + two, w), w)); ends.append((L, w, np.linalg.norm(v[L] - m - ((v[L] - m) @ d)[:, None] * d, axis=1)))
    way = [unit(c[0] - v[np.linalg.norm(v - c[0], axis=1) + 99 * ((v - c[0]) @ d > -1) < 9].mean(0)), unit(v[np.linalg.norm(v - c[1], axis=1) + 99 * ((v - c[1]) @ d < 1) < 9].mean(0) - c[1])]; g = np.linalg.norm(c[1] - c[0]); V, F, last = [v], [f], (a, None)
    def sew(p, u, q, w):                                                                                        # triangles between two closed rows of points in the order of their angles
        i = j = 0; m, n = len(p), len(q); u, w = np.r_[u, u[0] + two], np.r_[w, w[0] + two]
        while i < m or j < n:
            if j == n or (i < m and u[i + 1] <= w[j + 1]): F.append([[p[i], p[(i + 1) % m], q[j % n]]]); i += 1
            else: F.append([[p[i % m], q[(j + 1) % n], q[j]]]); j += 1
    row, at_ = ends[0][:2], len(v)
    for t in np.arange(1, rows + 1) / (rows + 1):
        m = (2 * t ** 3 - 3 * t * t + 1) * c[0] + (t ** 3 - 2 * t * t + t) * g * way[0] + (3 * t * t - 2 * t ** 3) * c[1] + (t ** 3 - t * t) * g * way[1]; r = [np.interp(ring, w, q, period=two) for _, w, q in ends]; r = r[0] * (1 - t) + r[1] * t
        V.append(m + r[:, None] * (np.cos(ring)[:, None] * x + np.sin(ring)[:, None] * y)); new = np.arange(k) + at_; at_ += k; sew(*row, new, ring); row = new, ring
    sew(*row, *ends[1][:2]); V, F = np.vstack(V), np.vstack(F); used, i = np.unique(F, return_inverse=True); V, F = V[used], i.reshape(-1, 3); W, w = links(len(V), F), 1 - ease(np.linalg.norm(V - at, axis=1), reach + 1, reach + 6)
    for u in (.5, -.53) * 8: V += (u * w)[:, None] * (W @ V - V)
    return V, F


def tendons(S):
    """The two fibularis tendons lie hard on the bones behind and below the outer ankle, where in life ligaments run under them: behind the ankle they are moved back by up to 3 mm (rear ligament between shin bone and fibula), below it out by up to 7.4 mm (ligament from fibula to heel)."""
    out = {}
    for key in FIBULARIS[S.name].values():
        v, f = source(key, S.mirror); z = v[:, 2]; here = 1 - ease(-v[:, 1], 78, 96)
        out[key] = v + here[:, None] * (A(.96, 0, -.28) * (7.4 * ease(-z, 2, 27) * (1 - ease(-z, 36, 51)))[:, None] + A(0, 1, 0) * (3 * (1 - ease(z, 14, 46)) * (1 - ease(-z, 15, 36)))[:, None]), f
    long = FIBULARIS[S.name]['longus']; out[long] = bridge(*out[long], A(100, -66, -41), 8)
    return out


def ankle(S):
    T, F, L, C = S('tibia'), S('fibula'), S('talus'), S('calcaneus'); bones = SOLIDS(S, 'tibia', 'fibula', 'talus', 'calcaneus', '*navicular-bone-of-SIDE-foot'); foot = SOLIDS(S, 'talus', 'calcaneus', '*navicular-bone-of-SIDE-foot'); outer = Solid(*join(*tendons(S).values()), sure=True); inner = SOLIDS(S, 'tibialis-posterior', 'flexor-digitorum-longus')
    deltoid = band([[(62.6, -94.6, 8), (57, -94.2, 3.4), (50.6, -89.6, .4), (47.4, -83, .8), (46.2, -76.4, 3.2), (49.6, -70, 6.8)], [(62.2, -95.6, 3), (57.2, -95, -2), (51.8, -90.4, -5), (48.4, -83, -4.4), (47.6, -76, -1.6), (50.2, -69.4, 1.6)], [(63.6, -104.6, -9), (58.4, -103.4, -16), (55, -93.4, -21), (53.4, -81.6, -22), (51, -72.4, -20), (50, -63.6, -13.6)], [(64.4, -107.6, -12.4), (59.4, -106.6, -20), (57.6, -94.8, -25.4), (55, -81, -28), (55, -73.6, -27.4), (52, -62, -19)]],
                   14, 13, ([0, .2, .5, .85, 1], [1.8, 2.3, 2.5, 2.2, 1.6]), (T, 5), (foot, 4), [(inner, .15), (bones, .12)], edge=.45, rise=4, p=3, turns=60, v=.25, tip=(3, 3), corner=.86)
    front = band([[(96.8, -74.2, -8.8), (96.6, -72.2, -12.8), (96.2, -69.4, -17)], [(92.6, -79.4, -8.9), (92.4, -78.4, -12.6), (91.6, -77, -16.2)], [(84.6, -87.2, -8.8), (84.8, -87, -12.4), (82.8, -86.4, -15.8)]], 11, 7, 2.1, (F, 3), (L, 3.5), [(bones, .12)], edge=.4, rise=4, tip=(2, 2.4), corner=.8)
    heel = cord([(91, -58.4, -30.6)], (F, (95.4, -63.2, -21.8), (0, .88, -.46), 3.8, 2.2), (C, (86.2, -51.4, -42.4), (-.35, .93, .1), 4.4, 3), [(0, 3.2), (1, 3.3)], [(0, 1.7), (.45, 1.45), (1, 1.6)], fan=(5, 6), k=12, step=3.4, walls=[(L, .15), (C, .15), (F, .15)])
    back = band([[(89.8, -60.4, -9.6), (90.6, -58, -17.4)], [(84, -61.4, -10.6), (84.6, -59, -17.8)], [(77, -57, -13), (77, -54.8, -18.6)], [(70.4, -53.4, -14.4), (70.2, -51.6, -18.2)]], 12, 7, 2.8, (F, 2.5), (L, 3), [(outer, .1), (bones, .15)], edge=.4, rise=6, turns=60, tip=(1.8, 1.6), corner=.82)
    # broader below than above, obliquely down and outward from the edge of the shin bone to that of the fibula
    upper = band([[(94.6, -81, 18), (92.4, -83.6, 14), (89.8, -86, 9.4)], [(98.6, -76.6, 10), (96.6, -79, 5), (94, -81.4, -.4)], [(102.6, -69, 2.2), (100.2, -72.4, -3.4), (98, -75, -9.4)]], 13, 11, ([0, .15, .35, .6, .8, 1], [.6, 1, 1.5, 2.2, 1.9, 1]), (T, 3.5), (F, 3.5), [(bones, .12)], edge=.25, p=2., rise=5, turns=60, tip=(3, 3), corner=.72, least=.2)
    rear = band([[(82.4, -53.4, 17.4), (79, -53, 10), (72.6, -54.6, 3.6)], [(86.6, -51.8, 12), (85.4, -53, 5), (82.6, -56.6, -2.8)], [(92.4, -50.4, 7), (91.6, -50.8, -1), (90.4, -54.4, -9.4)]], 9, 8, 2., (T, 3), (F, 3), [(bones, .12)], edge=.45, rise=4, turns=60, tip=(3.6, 3.2), corner=.8)
    return join(deltoid, front, heel, back, upper, rear)


# ---------------------------------------------------------------------------------------------------- sole
SHARE = np.cumsum([0, .26, .25, .23, .19, .17]) / 1.1 # how the breadth of the sheet is shared out among the slips, big toe first
TRUNK = [((60.2, -45.6), (.434, -.901), 15), ((74.8, -76), (.434, -.901), 17), ((86.6, -101), (.434, -.901), 21), ((97.4, -124), (.44, -.898), 26), ((106, -141.5), (.42, -.907), 31)]                 # middle, direction and breadth, from the inner bump under the heel to where it divides
SLIPS = [[(95, -168), (94.1, -182.1), (98.4, -194.3)], [(109, -167.2), (114.1, -180.1), (119, -190.3)], [(119.2, -160.5), (125.5, -171.5), (131, -181)], [(126.6, -152.6), (133.4, -160.9), (139.2, -169.1)], [(132.6, -145), (141.4, -150), (148.1, -156.7)]]                                                # the five slips: half way, where each forks round the flexor tendons, and its end at the root of the toe
HALF = np.array([[3.4, 3.3, 4.8, 3.3], [3.2, 3.1, 4.6, 3.1], [3, 2.9, 4.4, 2.9], [2.5, 2.5, 4.1, 2.7], [2.2, 2.2, 3.8, 2.4]]) # half breadths there, and at the end the outer and the inner side of each prong
TOES = ['big', 'second', 'third', 'fourth', 'little']
ROWS = 13, 20, 25                                    # its points: whole up to row 13, the slips whole up to row 20, 25 rows in all


def plan():
    """The sheet of the sole in plan: rows from heel to toes by five slips by (inner edge, middle, middle, outer edge); its thickness; how far the rows lie from the heel end."""
    from scipy.interpolate import PchipInterpolator as Q
    (r1, r2, m), k = ROWS, np.arange(8.); ed = np.stack([np.array(c)[None] + (SHARE[:, None] - .5) * w * np.array([-d[1], d[0]]) for c, d, w in TRUNK]); fine = np.linspace(0, 4, 801); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(CS(k[:5], ed.mean(1))(fine), axis=0), axis=1))]
    far = np.r_[LEAD, np.linspace(LEAD[-1], s[-1], r1 - 2)[1:]]; u = np.r_[np.interp(far, s, fine), 4 + 2 * np.arange(1, r2 - r1 + 1) / (r2 - r1), np.interp(np.arange(1, m - r2) / (m - 1 - r2), [0, .75, 1], [6, 6.94, 7])]; G_ = np.zeros((m, 5, 4, 2))
    for j in range(5):
        mid = np.vstack([(ed[:, j] + ed[:, j + 1]) / 2, SLIPS[j]]); c = CS(k, mid)(u); h = Q(k, np.r_[np.linalg.norm(ed[:, j + 1] - ed[:, j], axis=1) / 2, HALF[j, 0], HALF[j, 1], HALF[j, 2]])(u); hi = np.interp(u, [6, 6.25, 6.6, 7], [0, 1.7, HALF[j, 3] - .3, HALF[j, 3]]); h = h - .85 * ease(u, 4., 4.2) * (1 - ease(u, 4.6, 5.6)); t = unit(np.gradient(c, axis=0)); q = np.stack([-t[:, 1], t[:, 0]], 1)
        n = np.interp(u, [6.6, 7], [0, .35]) * (h - hi) / 2; h, hi = h - n, hi + n                               # the prongs get narrow towards their ends
        for i, x in enumerate((-h, -hi, hi, h)): G_[:, j, i] = c + q * x[:, None]
        for i, w in ((0, SHARE[j]), (1, (SHARE[j] + SHARE[j + 1]) / 2), (2, (SHARE[j] + SHARE[j + 1]) / 2), (3, SHARE[j + 1])):                  # the heel end is rounded
            G_[:r1 + 1, j, i] = CS(k[:5], np.array([np.array(c) + (w - .5) * b * np.array([-d[1], d[0]]) for c, d, b in TRUNK]))(np.interp(far + 3.4 * (1 - max(0, 1 - abs(2 * w - 1) ** 2.2) ** (1 / 2.2)) * (1 - ease(far, 3, 24)), s, fine))
    T = np.stack([Q(range(8), [2.95, 2.75, 2.2, 1.75, 1.45, e, e, e])(u) for e in (1.25, 1.1, 1., .95, .9)], 1)[:, :, None]; x = np.stack([SHARE[:-1], (SHARE[:-1] + SHARE[1:]) / 2, (SHARE[:-1] + SHARE[1:]) / 2, SHARE[1:]], 1) * 2 - 1; w = ease(u, 3.4, 4.4)[:, None, None]
    T = T * ((1 - w) * (.5 + .5 * np.maximum(0, 1 - abs(x) ** 2.4) ** (1 / 2.4))[None] + w * A(.8, 1, 1, .8)); T[:r1 + 1] *= (.55 + .45 * ease(far, 0, 7))[:, None, None]; T[:r1 + 1] = np.where(u[:r1 + 1, None, None] > 3.99, T[:r1 + 1].mean((1, 2), keepdims=True), T[:r1 + 1]); return G_, T, far


def flexors(S):
    """The short toe flexor lies up to 1.9 mm in the skin of the sole in front and comes near it further back; so does the long one at the little toe. Their under sides are pressed up until the sheet that covers them finds room there: the belly gets flatter, and the tendons, too thin for that, move up as well. From the place on where the slips fork round them they lie where the source has them."""
    G_, T, _ = plan(); up = A(0, 0, 1.); q = np.concatenate([G_, T[..., None]], 3)[:ROWS[1] + 1, :, [0, 1, 3]]; out = {}
    for ax in (0, 2): a, b = np.moveaxis(q, ax, 0)[:-1], np.moveaxis(q, ax, 0)[1:]; w = np.linspace(0, 1, 9)[:-1].reshape(-1, 1, 1, 1, 1); q = np.moveaxis((a * (1 - w) + b * w).reshape(-1, *a.shape[1:]), 0, ax)
    q, t = q[..., :2].reshape(-1, 2), q[..., 2].ravel()
    for key in ('FJ1413', 'FJ1414'):
        key += '' if S.mirror else 'M'; v, f = source(key, S.mirror); M = Solid(v, f)
        p = tapes(v, f, 1.); p = p[~np.isfinite(M.hit(p - .05 * up, -up))]; d, i = cKDTree(q).query(p[:, :2]); room = p[:, 2] + 56 + np.nan_to_num(S['skin'].hit(np.c_[p[:, :2], np.full(len(p), -56.)], -up), nan=99.); need = np.clip(t[i] + .75 - room, 0, 4.5) * (d < 1.4); p, need = p[need > 0], need[need > 0]
        lift = np.array([(need * np.exp(-((p[:, :2] - x[:2]) ** 2).sum(1) / 50)).max() for x in v]); fork, way = np.array([x[1] for x in SLIPS[1:]]), unit(np.array([np.subtract(x[2], x[1]) for x in SLIPS[1:]])); d = v[:, None, :2] - fork; past = (d * way).sum(2); off = np.linalg.norm(d - past[..., None] * way, axis=2); lift *= 1 - ease(past[np.arange(len(v)), off.argmin(1)], -1, 7)
        e = np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]); e = np.vstack([e, e[:, ::-1]]); deg = np.bincount(e[:, 0], minlength=len(v)); even = lambda x: .5 * x + .5 * np.bincount(e[:, 0], x[e[:, 1]], len(v)) / deg
        lo = np.fmin(v[:, 2], -100 + M.hit(np.c_[v[:, :2], np.full(len(v), -100.)], up)); hi = np.fmax(v[:, 2], -20 - M.hit(np.c_[v[:, :2], np.full(len(v), -20.)], -up)); high = (v[:, 2] - lo) / np.maximum(hi - lo, .3); keep = np.maximum(0, lift - .38 * (hi - lo))
        for _ in range(3): lift, keep = even(lift), even(keep)
        lift = lift * (1 - high) + keep * high; out[key] = np.where(lift[:, None] > .01, unfold(v + up * lift[:, None], f)[0], v), f      # what is not lifted stays as it is
    return out


def plantar(S):
    """The sheet under the short toe flexor: narrow and thick at the heel, broad and thin in front, five slips, each forked round the tendons at the root of its toe."""
    r1, r2, m = ROWS; G_, T, far = plan(); C, skin, (fdb, fdl), fhl = S('calcaneus'), S['skin'], flexors(S).values(), S('flexor-hallucis-longus'); fdb, long = Solid(*fdb), Solid(*join(fdl, (fhl.v, fhl.f))); base = [S[f'proximal-phalanx-of-{S.name}-{t}-toe'] for t in TOES]
    up = A(0, 0, 1.); end = np.zeros((5, 4)); side = np.arange(-9, 9.1, .3); z_ = lambda M, p: -90 + M.hit(np.concatenate([p, np.full(p.shape[:-1] + (1,), -90.)], -1).reshape(-1, 3), up).reshape(p.shape[:-1])
    for s in range(5):                                                                                          # the prongs end on the under side of the toe's first bone, left and right of the tendons
        c = G_[-1, s].mean(0); q = unit(G_[-1, s, 3] - G_[-1, s, 0]); t = z_(base[s], c + q * side[:, None]); ok = side[np.isfinite(t)]; x = np.clip((G_[-1, s] - c) @ q, ok.min() + 1.3, ok.max() - 1.3); move = c + q * x[:, None] - G_[-1, s]; G_[-2:, s] += move; G_[-3, s] += move * .5; end[s] = np.interp(x, ok, t[np.isfinite(t)])
    way = np.stack([unit(G_[:, :, 3] - G_[:, :, 0])] * 4, 2); lo, hi = np.full(T.shape, -1e3), np.full(T.shape, 1e3)                   # between the skin and what the sheet covers, looked at from below, a little to both sides of every point as well
    for x, along in [(x, w) for x in np.arange(-2.1, 2.2, .7) for w in (-.5, -.25, 0, .25, .5)]:
        p = G_ + way * x; n = np.roll(p, -1 if along > 0 else 1, 0); n[-1 if along > 0 else 0] = p[-1 if along > 0 else 0]; p = p * (1 - abs(along)) + n * abs(along)
        for M, room in ((fdb, .2), (long, -.1), (C, -.3)): t = np.nan_to_num(z_(M, p), nan=1e3) - room - T / 2; hi = np.where(np.arange(m)[:, None, None] <= r2 + 1, np.minimum(hi, t), hi)
        if abs(x) < 1: lo = np.maximum(lo, -60 - np.nan_to_num(skin.hit(np.concatenate([p, np.full(T.shape + (1,), -60.)], 3).reshape(-1, 3), -up), nan=1e3).reshape(T.shape) + T / 2 + .15)
    hi = np.maximum(hi, lo); P = np.concatenate([G_, np.clip(np.full(T.shape + (1,), -68.), lo[..., None], hi[..., None])], 3); z = P[..., 2]; k = np.flatnonzero(far <= 6); heel = z_(C, G_[k]) + .3 - T[k] / 2
    def one(z):                                                                                                 # points that are one point as long as the sheet is whole
        x = (z[:r1 + 1, :-1, 3] + z[:r1 + 1, 1:, 0]) / 2; z[:r1 + 1, :-1, 3] = x; z[:r1 + 1, 1:, 0] = x; x = (z[:r2 + 1, :, 1] + z[:r2 + 1, :, 2]) / 2; z[:r2 + 1, :, 1] = x; z[:r2 + 1, :, 2] = x
    for it in range(260):
        z[k] = heel; z[-1] = end + .3 - T[-1] / 2; z[-2] = end + .1 - T[-2] / 2
        n = z.copy(); g = np.linalg.norm(np.diff(G_, axis=0), axis=3); n[1:-1] = z[1:-1] + .5 * ((z[:-2] * g[1:] + z[2:] * g[:-1]) / (g[1:] + g[:-1]) - z[1:-1]); w = n.copy(); w[..., 1:3] += .25 * ((n[..., 0] + n[..., 3])[..., None] / 2 - n[..., 1:3]) * (np.arange(m) <= r2)[:, None, None]; w[:, 1:, 0] += .25 * (np.arange(m) <= r1)[:, None] * ((n[:, 1:, 1] + n[:, :-1, 1]) / 2 - n[:, 1:, 0]); z[1:-1] = w[1:-1]; one(z)
        z[1:-1] = np.clip(z, lo, hi)[1:-1]; one(z)
    R = np.zeros((m, 11, 3)); I = np.arange(m * 11).reshape(m, 11); I = np.stack([I[:, 0:10:2], I[:, 1:10:2], I[:, 1:10:2], I[:, 2:11:2]], 2); R.reshape(-1, 3)[I] = P; at = m * 11; cuts = [(2 * s, r1) for s in range(1, 5)] + [(2 * s + 1, r2) for s in range(5)]; V, f = grid_faces(R, cuts)
    for c, r in cuts: s, j = (c // 2 - 1, 3) if c % 2 == 0 else (c // 2, 1); I[r + 1:, s, j] = at + np.arange(m - 1 - r); at += m - 1 - r
    V[I] = P; t = np.zeros(len(V)); t[I] = T; N = normals(V, f); N *= np.sign(-N[:, 2].sum()); low, top = V + N * t[:, None] / 2, V - N * t[:, None] / 2                              # low: the side of the skin
    for M, rows, i in [(C, np.arange(33).reshape(3, 11), 0)] + [(base[s], I[-3:, s], 2) for s in range(5)]: a, b = low[rows], top[rows]; seam(a, b, M, i, t[rows], .3, unit(V[rows[2 - i]] - V[rows[i]])); low[rows], top[rows] = a, b
    v, f = weld(*shell(low, top, f if (normals(low, f)[:, 2].sum() < 0) else f[:, ::-1], .5)); return unfold(v, f)


# ---------------------------------------------------------------------------------------------------- bands round the ankle
def yoke(stem, upper, lower, r1, rest, c, thick, a, b, d, walls, core, rise, tip=(3, 3), edge=.3, p=1.7, low=.3, fade=.25, turns=16, corner=1., stay=0.):
    """A sheet that forks into two limbs. stem: lines across it (upper edge, middle, lower edge) from its end a on, the last one where it forks; upper, lower: lines across the two limbs that go on from it to their ends b and d; a, b, d, tip, edge, p, low, fade, corner: as in band.
    r1: the row where it forks; rest: rows of the two limbs; c: squares across each half; rise: the way in which the stem leaves the bone, and in which it is pushed off what it passes there; stay: the share of the way back to where it was drawn that the stem goes after each turn, less and less toward the fork."""
    x, full = lens(2 * c + 1, edge, p); y, prof = lens(c + 1, edge, p); S0 = np.stack([curve(r, t=(x + 1) / 2) for r in stem]); short = lambda q, mm: mm * bow(corner * q); L, T, O, hold = [], [], [], []
    for half, limb, e, n in ((slice(0, c + 1), upper, b, rest[0]), (slice(c, None), lower, d, rest[1])):
        C = curve(np.concatenate([S0[:, half], np.stack([curve(r, t=(y + 1) / 2) for r in limb])]), 1200); s = np.vstack([np.zeros(c + 1), np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=2), axis=0)]); s0, s1, f = short(x[half], tip[0]), s[-1] - short(y, tip[1]), s[np.linalg.norm(C - S0[-1, half], axis=2).sum(1).argmin()]
        u = np.linspace(0, 1, r1 - 2)[1:, None]; lead = LEAD if e else np.array([0, .7, 2.]); w = np.linspace(0, 1, n - len(lead) + 2)[1:-1, None]; q = np.vstack([s0 + LEAD[:, None], (s0 + LEAD[-1]) * (1 - u) + f * u, f * (1 - w) + (s1 - lead[-1]) * w, s1 - lead[::-1, None]])
        P = np.stack([np.stack([np.interp(q[:, j], s[:, j], C[:, j, k]) for k in range(3)], 1) for j in range(c + 1)], 1); da, db = (q - s0).mean(1), (s1 - q).mean(1); narrow(P, C, s, q, x[half], da, tip[0], corner, False); narrow(P, C, s, q, y, db, tip[1], corner, True); g = ease(np.arange(len(q)), r1 - 1, r1 + 2)[:, None]
        t = thick * ((1 - g) * full[half] + g * prof) * (.6 + .4 * ease(da, 0, 6))[:, None] * (.6 + .4 * ease(db, 0, 6) if e else fade + (1 - fade) * ease(db, 0, 10))[:, None]; h = np.zeros(len(q), bool)
        for z, r in ((a, da), (e, db)):
            if z: k = r <= z[1]; h |= k; lie(P, t, z[0], k, low, r)
        L.append(P); T.append(t); hold.append(h); w = ease(da, 6, 24)[:, None, None]; O.append(unit(outward(P, core) * w + unit(rise) * (1 - w)))
    def one(X): j = (X[0][:r1 + 1, -1] + X[1][:r1 + 1, 0]) / 2; X[0][:r1 + 1, -1] = j; X[1][:r1 + 1, 0] = j
    one(L); one(T); wide = [np.linalg.norm(P[:r1 + 1] - P[:r1 + 1, [m]], axis=2) for P, m in zip(L, (-1, 0))]
    drawn = [P[:r1 + 1].copy() for P in L]; back = stay * (1 - ease(np.arange(r1 + 1), r1 - 6, r1 - 1))[:, None, None]
    for it in range(turns):
        for P, D in zip(L, drawn): P[:r1 + 1] += back * (D - P[:r1 + 1])
        for P, m, h, r in zip(L, (-1, 0), hold, wide): i = np.flatnonzero(~h[:r1 + 1]); q = P[i][:, [m]]; w = P[i] - q; P[i] = q + w * np.minimum(1, r[i] / np.maximum(np.linalg.norm(w, axis=2), 1e-6))[..., None]      # pulled tight, the stem would spread toward the limbs: it stays as broad as drawn
        for k in (0, 1): L[k] = taut(L[k], walls, T[k] / 2, hold[k], 8, .5, .15, 3 if it > turns - 4 else 0, out=O[k])
        i = np.flatnonzero(~hold[0][:r1 + 1]); j = (L[0][i, -1] + L[1][i, 0]) / 2; j = .5 * j + .25 * (L[0][i, -2] + L[1][i, 1]); L[0][i, -1] = j; L[1][i, 0] = j; one(L)
    I = [np.arange(P.shape[0] * (c + 1)).reshape(-1, c + 1) for P in L]; I[1] += I[0].size; I[1][:r1 + 1, 0] = I[0][:r1 + 1, -1]; V = np.concatenate([P.reshape(-1, 3) for P in L]); t = np.concatenate([x.ravel() for x in T]); F = []
    for P, i in zip(L, I): _, f = grid_faces(P); F.append(i.ravel()[f])
    f = np.vstack(F); used, k = np.unique(f, return_inverse=True); at = np.zeros(len(V), int); at[used] = np.arange(len(used)); f = k.reshape(f.shape); V, t = V[used], t[used, None] / 2; I = [at[i] for i in I]; N = normals(V, f); up = np.sign((N * (V - core)).sum()); top, bot = V + up * N * t, V - up * N * t
    for z, i, r in ((a, np.concatenate([I[0][:3], I[1][:3, 1:]], 1), 0), (b, I[0][-3:], 2), (d, I[1][-3:], 2)):
        if z: x, y = top[i], bot[i]; seam(x, y, z[0], r, 2 * t[i, 0], low, unit(V[i[2 - r]] - V[i[r]])); top[i], bot[i] = x, y
    return unfold(*shell(top, bot, f if up > 0 else f[:, ::-1], None))


def retinacula(S):
    """The bands that hold the long tendons down where they turn into the foot, drawn over these very tendons: the upper one in front; the Y in front, whose lower limb runs round the inner edge of the foot; the one behind the inner ankle; the upper and the lower one over the fibularis tendons. All are thickened strips of one wrapping, so that their edges run out thin."""
    T, F, C = S('tibia'), S('fibula'), S('calcaneus'); bones = SOLIDS(S, 'tibia', 'fibula', 'talus', 'calcaneus', '*navicular-bone-of-SIDE-foot', 'medial-cuneiform-bone', 'cuboid-bone'); lig = Solid(*OUT('ankle', S)); outer = Solid(*join(*tendons(S).values()), sure=True); short = MADE(S, 'muscle-mends', 'extensor-digitorum-brevis')
    front = SOLIDS(S, 'tibialis-anterior', 'extensor-hallucis-longus', 'extensor-digitorum-longus', 'fibularis-tertius', 'anterior-tibial-artery', 'foot-arteries', 'extensor-hallucis-brevis'); V = S('lower-leg-veins'); lab = pieces(len(V.v), V.f); long = [i for i in np.unique(lab) if np.ptp(V.v[lab == i, 2]) > 20]; inner = SOLIDS(S, 'tibialis-posterior', 'flexor-digitorum-longus', 'flexor-hallucis-longus', 'posterior-tibial-artery'); inner = Solid(*join((inner.v, inner.f), (V.v, V.f[np.isin(lab[V.f[:, 0]], long)])))      # not the short vein of the heel: it goes through the band
    skin = lining(S, 90); under = SOLIDS(S, 'great-saphenous-vein', 'small-saphenous-vein', 'sural-nerve'); big = S('abductor-hallucis')
    W = lambda M, off=.12: [(under, .15), (skin, .3), (lig, .1), (bones, .08, True), (M, off, True)]; mid = A(76, -76, -10); k = dict(edge=.12, p=1.7, v=.15, bulge=None, ends=(.6, .6), rise=6, core=mid, tip=(5, 5), corner=.88)
    top = band([[(104, -62.5, 15.5), (103.4, -64.3, 26), (101, -68, 37.5)], [(101.4, -83, 16.5), (99.6, -80.4, 27), (98.4, -77.4, 37)], [(95.6, -96, 16.5), (95.6, -90.4, 27), (94.4, -86.4, 37)], [(82, -104, 16.5), (84, -99.4, 27), (84, -95, 37)], [(71.6, -101, 16.5), (73, -99.4, 27), (74, -98.6, 37)], [(62, -95.6, 16), (63, -94.4, 27), (64.4, -92.4, 38)]], 14, 7, 1.2, (F, 2.5), (T, 3.5), W(front, .5), turns=140, **k)
    sole = Solid(*OUT('plantar', S)); end = A((76.9, -100.5, -90), (80.6, -110.1, -90)); end[:, 2] += (sole.hit(end, A(0, 0, 1.)) + 50 - sole.hit(end + A(0, 0, 50.), A(0, 0, -1.))) / 2; end += A(2.8, .3, -.35)      # the lower limb of the Y runs into the edge of the sheet of the sole
    y = yoke([[(84.8, -73.6, -31.8), (89.8, -73, -31.2), (94.6, -72.2, -32.7)], [(97.5, -83, -18), (99.4, -82.8, -19.6), (101.4, -82.8, -21.2)], [(105.2, -89, -7.2), (107, -90.8, -10), (108.4, -92.8, -12.8)], [(102, -101.2, .2), (105, -107, -5.4), (107.6, -112.4, -11)], [(92.8, -108.8, 7.2), (95.8, -115, 1), (98.6, -120.8, -5.2)]],
             [[(83, -105.6, 12.8), (83.6, -112.8, 4.4)], [(73, -102.4, 13.6), (69.8, -107.6, 4)], [(62.8, -98.8, 13.6), (60.4, -98.8, 4)], [(57.2, -95, 12.8), (51.8, -92, 5)]],
             [[(85, -118.4, -1.4), (85.4, -125.8, -9)], [(73.6, -118.6, -8), (74, -127, -16)], [(62.6, -113, -17.4), (66, -121.8, -24.6)], [(57.6, -109.8, -30), (62, -120.4, -35)], [(58, -107.6, -44), (61.6, -118, -47)], [(61.6, -104.4, -55), (65, -114.8, -57)], [(68.4, -102, -60.8), (72, -112, -61.6)], end],
             11, (9, 14), 3, 1.2, (C, 5), (T, 4), None, [(under, .15), (skin, .3), (lig, .1), (bones, .08), (short, .1, True), (Solid(*join((front.v, front.f), (outer.v, outer.f), (big.v, big.f))), .15, True), (S('fibularis-tertius'), .7, True)], mid, A(.35, .77, .4), tip=(3, 4), edge=.15, corner=.88, stay=.5)
    back = band([[(48.6, -87, 3), (46.6, -83.4, 6.8), (45.6, -79.2, 11.4), (46.6, -75, 15.8), (49, -72.6, 18.4)], [(41.6, -74, -6), (41.6, -68, 0), (44, -64, 9)], [(38.8, -64, -17), (38.4, -59.5, -9), (39.8, -56, 2)], [(43.4, -57, -31), (40.6, -52, -22), (42.4, -49.5, -9)], [(51.4, -49.6, -48), (49, -45, -49.2), (47.6, -40, -46.6), (47.8, -38.4, -42), (49.8, -37, -37)]], 13, 7, 1.1, (T, 3), (C, 4), [(S('achilles-tendon'), .1)] + W(inner), turns=140, **k)
    side = band([[(100.6, -52.4, -3), (101.6, -52, -11.5), (100.6, -52.6, -19.6)], [(94, -44.6, -11), (95, -45.6, -24)], [(87.5, -41, -22.6), (90.5, -44, -33.4)], [(72.8, -37, -26.6), (71.6, -33.4, -33), (72.6, -34, -40), (76, -38, -45.4), (81.4, -45.4, -48.6)]], 11, 7, 1.25, (F, 2), (C, 3.5), W(outer), turns=140, **k)
    o, d, r, u = A(98, -66, -42), unit(A(.33, -.76, -.56)), unit(A(.92, .4, 0)), unit(A(.22, -.51, .83)); lines = []     # the lower one: a strap drawn cut by cut round both tendons, from the heel bone above them to the heel bone below them
    for s in np.linspace(-6.4, 6.4, 7):
        q = cut(outer.v, outer.f, o + d * s, d).reshape(-1, 3) - o; q = np.stack([q @ r, q @ u], 1); q = q[abs(q).max(1) < 14]; e = np.array([(o + d * s + u * y + r * (12 - C.hit(o + d * s + u * y + r * 12, -r)[0]) - o - d * s) @ np.stack([r, u], 1) for y in (q[:, 1].max() + .7, q[:, 1].min() - .7)])
        w = np.arange(8) * np.pi / 4; h = np.vstack([e, (q[:, None] + .5 * np.stack([np.cos(w), np.sin(w)], 1)).reshape(-1, 2)]); i = list(ConvexHull(h).vertices[::-1]); i = i[i.index(0):] + i[:i.index(0)]; c = h[i[:i.index(1) + 1]]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; c = np.stack([np.interp(np.linspace(0, L[-1], 9), L, z) for z in c.T], 1); lines.append(o + d * s + c[:, :1] * r + c[:, 1:] * u)
    lines = np.array(lines); lines = o + (lines - o) - (((lines - o) @ d) * np.interp(np.arange(9), [0, 4, 8], [.1, 0, .32]))[..., None] * d            # broadest over the tendons, narrowest at its lower end
    low = band(lines.transpose(1, 0, 2), 13, 5, 1.2, (C, 1.2), (C, 1.2), [(skin, .3), (bones, .08), (outer, .15, True)], turns=60, **{**k, 'core': o + 3 * u, 'tip': (2, 2)})
    return join(top, y, back, side, low)


QUADS = {'left': dict(rectus='FJ1433M', inter='FJ1441M', later='FJ1442M', medial='FJ1443M'), 'right': dict(rectus='FJ1433', inter='FJ1441', later='FJ1442', medial='FJ1443')}
CUT = 361.5                                                                                                    # the lower end of the kneecap
INTO = dict(rectus=(76.5, 90, 18), inter=(78.5, 89, 20), later=(84.5, 90.5, 28), medial=(78.5, 87.5, 20))             # from where to where across the ligament each head runs into it, and over how many mm it bends there
BACK = dict(rectus=.8, inter=.6, later=1., medial=1.)                                                          # and how far behind the middle of the ligament, so that no thinned end shows in front


def quads(S):
    """The four heads of the thigh muscle end at the lower end of the kneecap: their last stretch is drawn into the ligament that goes on from there, then cut and closed."""
    lig = OUT('patellar', S); out = {}
    def midline(v, f):
        s = cut(v, f, A(0, 0, CUT), A(0, 0, 1.)); s = s[np.linalg.norm(s[:, 0, :2] - (83, -109), axis=1) < 40]; x = np.linspace(s[..., 0].min(), s[..., 0].max(), 42)[1:-1]; y = []
        for q in x: a, b = s[:, 0], s[:, 1]; k = (a[:, 0] < q) != (b[:, 0] < q); w = (q - a[k, 0]) / (b[k, 0] - a[k, 0]); z = a[k, 1] + (b[k, 1] - a[k, 1]) * w; y.append((z.min(), z.max()))
        y = np.array(y); return x, y.mean(1), np.ptp(y, axis=1).max()
    lx, ly, _ = midline(*lig); L = np.poly1d(np.polyfit(lx, ly, 4))
    for head, key in QUADS[S.name].items():
        v, f = source(key, S.mirror); x, y, t = midline(v, f); own = np.poly1d(np.polyfit(x, y, 1 if head == 'later' else 5)); a, b, span = INTO[head]; v, f = finer(v, f, v[:, 2] < CUT + span + 3, 3.2)
        X = np.clip(v[:, 0], x[0] - 3, x[-1] + 3); gx = a + (v[:, 0] - x[0]) * (b - a) / (x[-1] - x[0]); gy = L(np.clip(gx, lx[0], lx[-1])) + (v[:, 1] - own(X)) * min(1, 2. / t) + BACK[head]; w = 1 - ease(v[:, 2], CUT + 1.5, CUT + span)
        q = v.copy(); q[:, 0] += w * (gx - v[:, 0]); q[:, 1] += w * (gy - v[:, 1]); out[key] = saw(q, f, A(0, 0, CUT), (0, 0, 1))
    return out


# ---------------------------------------------------------------------------------------------------- the files
PARTS = {'symphysis': ('pubic-symphysis', symphysis), 'sacral': ('sacrotuberous-ligaments', sacral), 'obturator': ('obturator-membrane', obturator), 'hip': ('hip-ligaments', hip), 'menisci': ('knee-menisci', menisci), 'cruciates': ('cruciate-ligaments', cruciates), 'collaterals': ('knee-collateral-ligaments', collaterals),
         'patellar': ('patellar-ligament', patellar), 'ankle': ('ankle-ligaments', ankle), 'plantar': ('plantar-aponeurosis', plantar), 'bands': ('ankle-retinacula', retinacula)}
# name (for the left side), systems, material, what is approximate, sources
SAID = {
    'pubic-symphysis': ('Pubic symphysis', ['skeletal'], 'cartilage', 'The source body has no disc here, so this one fills the gap between the two bones, which is wider here than in most people, and the small hollow often found inside it is not shown.', ['gray1918', 'stolarczyk2021', 'becker2010', 'sp-pelvis']),
    'knee-menisci': ('Menisci of the left knee', ['skeletal'], 'cartilage', 'The source body has no menisci, so these were fitted between its bones after a detailed knee of another man and published sizes, and the narrow gaps above and below them are where the joint cartilage would lie, which is not shown.', ['gray1918', 'hubmap-knee', 'beeler2020', 'hamdan2020', 'barnes2026', 'perelli2022', 'johannsen2012', 'laprade2014', 'sp-medial-meniscus', 'sp-lateral-meniscus']),
    'cruciate-ligaments': ('Left cruciate ligaments', ['skeletal'], 'tendon', 'The source body has no cruciate ligaments, so these follow published measurements, and the twist of their fibers is simplified.', ['gray1918', 'hubmap-knee', 'sp-acl', 'runer2023', 'winkler2021', 'gali2013', 'sp-pcl']),
    'knee-collateral-ligaments': ('Collateral ligaments of the left knee', ['skeletal'], 'tendon', 'The source body has no collateral ligaments, so their course and width follow published measurements, and the thin wide part in front of the deep layer on the inner side is left out.', ['gray1918', 'hubmap-knee', 'laprade2007', 'laprade2026', 'laprade2003', 'figueroa2021', 'shetty2021', 'chaware2021', 'chappell2014', 'meister2000', 'sp-mcl']),
    'patellar-ligament': ('Left patellar ligament', ['skeletal', 'muscular'], 'tendon', 'In the source body this band was part of the thigh muscles, so it was drawn anew after published sizes, and its exact width and thickness are approximate.', ['gray1918', 'aithal2021', 'basso2001', 'sp-patella']),
    'sacrotuberous-ligaments': ('Left sacrotuberous and sacrospinous ligaments', ['skeletal'], 'tendon', 'The source body has no ligaments here, so their course follows Gray’s Anatomy and their size published averages.', ['gray1918', 'aldabe2019', 'hammer2009', 'sp-pelvis']),
    'obturator-membrane': ('Left obturator membrane', ['skeletal'], 'tendon', 'The source body has no membrane here, so its outline follows the rim of the opening, and its thickness and the size of the gap at the top are approximate.', ['gray1918', 'nyangoh2015', 'jo2016']),
    'hip-ligaments': ('Ligaments of the left hip', ['skeletal'], 'tendon', 'The source body has no capsule here, so where its bands begin and end follows published descriptions, and how far they stand out from the thin parts between them is approximate.', ['gray1918', 'ng2019', 'telleria2014', 'tamaki2020', 'wagner2012', 'dambrosi2021', 'karunaseelan2026', 'sp-hip']),
    'ankle-ligaments': ('Ligaments of the left ankle', ['skeletal'], 'tendon', 'The source body has no ligaments here, so each band was laid between the places on the bones that the literature gives, and its width is approximate.', ['gray1918', 'golano2010', 'yang2021', 'tanaka2024', 'lim2025', 'fujimoto2020', 'yuen2017', 'sp-ankle', 'sp-syndesmosis']),
    'plantar-aponeurosis': ('Left plantar aponeurosis', ['muscular'], 'tendon', 'The source body has no such sheet, so it was laid under the short toe flexor after published sizes, and its thin inner and outer parts are left out.', ['gray1918', 'chen2014', 'stecco2013', 'sp-foot-fascia']),
    'ankle-retinacula': ('Left ankle bands (retinacula)', ['muscular'], 'tendon', 'The source body has no such bands, so they were drawn tightly over its tendons, and their edges, which fade into the wrapping of the leg in life, are approximate.', ['gray1918', 'stecco2010', 'abuhijleh2007', 'numkarunarunrote2007', 'pirri2024', 'extensor2025', 'banu2024', 'zeng2022', 'zhang2024', 'sun2024', 'bruechert2026', 'dangintawat2019a', 'dangintawat2019b'])}
SAYS = {(pid if pid == 'pubic-symphysis' else f'{side}-{pid}'): (name.replace('Left', 'Right').replace('left', 'right') if side == 'right' else name, *rest) for pid, (name, *rest) in SAID.items() for side in (('mid',) if pid == 'pubic-symphysis' else ('left', 'right'))}


def OUT(key, S):
    """the finished shape of a part on this side (in the mirror for the right one)"""
    d = np.load(f'{HERE}/tmp/out/{key}.npz'); return d[f'{S.name}|v'], d[f'{S.name}|f']


def files():
    """joints-lower.glb, parts.json and reshaped.npz from what is in tmp/out"""
    back = lambda S, v, f: (v * [-1, 1, 1], f[:, ::-1]) if S.mirror else (v, f); mesh, bent = {}, {}
    for key, (pid, _) in PARTS.items():
        d = np.load(f'{HERE}/tmp/out/{key}.npz')
        if key == 'symphysis': mesh[pid] = d['mid|v'], d['mid|f']; continue
        for S in (Side('left'), Side('right')): mesh[f'{S.name}-{pid}'] = back(S, *OUT(key, S))
    d = np.load(f'{HERE}/tmp/out/quads.npz')
    for k in sorted({k.split('|')[0] for k in d.files}): bent[k] = d[k + '|v'], d[k + '|f']
    for S in (Side('left'), Side('right')): bent.update({k: back(S, v, f) for k, (v, f) in {**tendons(S), **flexors(S)}.items()})
    for S in (Side('left'), Side('right')): bent.update({k: back(S, v, f) for k, (v, f) in vessels(S).items()})
    keep = lambda path, shapes: np.savez_compressed(path, **{f'{k}|{n}': (a / 1000).astype(np.float64) if n == 'v' else a.astype(np.int32) for k, (v, f) in shapes.items() for n, a in (('v', v), ('f', f))}); keep(f'{HERE}/reshaped.npz', bent)
    keep(f'{ROOT}/models/body/last-mends/lower/for-the-team.npz', {k: back(S, v, f) for S in (Side('left'), Side('right')) for k, (v, f) in vessels_of_others(S).items()})
    json.dump([dict(id=pid, name=name, systems=systems, kind=kind, status='schematic', note=note, facts=[], sources=['bodyparts3d', *src]) for pid, (name, systems, kind, note, src) in SAYS.items()], open(f'{HERE}/parts.json', 'w'), indent=1, ensure_ascii=False)
    np.savez(f'{HERE}/tmp/mesh.npz', **{f'{k}|{n}': a / 1000 if n == 'v' else a for k, (v, f) in mesh.items() for n, a in (('v', v), ('f', f))}); print(len(mesh), 'parts,', sum(len(f) for _, f in mesh.values()), 'triangles;', len(bent), 'shapes bent or cut')
    subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', f'{HERE}/export.py'], check=True, stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    os.makedirs(f'{HERE}/tmp/out', exist_ok=True); asked = sys.argv[1:]
    for key in [k for k in asked if k in PARTS] or (list(PARTS) if not asked else []):
        res = {}
        if key == 'symphysis': res['mid|v'], res['mid|f'] = symphysis(); print(key, audit(res['mid|v'], res['mid|f'])); np.savez(f'{HERE}/tmp/out/{key}.npz', **res); continue
        for name in ('left', 'right'): v, f = PARTS[key][1](Side(name)); res[f'{name}|v'], res[f'{name}|f'] = v, f; print(key, name, audit(v, f), flush=True)
        np.savez(f'{HERE}/tmp/out/{key}.npz', **res)
    if not asked or 'quads' in asked:
        res = {}
        for name in ('left', 'right'):
            S = Side(name); lig, bone = Solid(*OUT('patellar', S)), [S('tibia'), S('patella')]
            for key, (v, f, face) in quads(S).items():
                h = np.minimum(lig(v[face])[0], np.minimum(bone[0](v[face])[0], bone[1](v[face])[0])); print(key, audit(v, f), 'cut face', face.sum(), 'points, farthest out of the ligament or bone', h.max().round(2), flush=True)
                res[f'{key}|v'], res[f'{key}|f'] = v * [-1 if S.mirror else 1, 1, 1], f[:, ::-1] if S.mirror else f
        np.savez(f'{HERE}/tmp/out/quads.npz', **res)
    if not asked or 'files' in asked: files()
