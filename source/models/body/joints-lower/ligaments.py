"""The ligaments of pelvis and leg one by one, and those that were missing (December 29, 2026). Millimetres, as in kit.py.

    python3 ligaments.py new spring hip-cut ...   only these shapes, each kept in tmp/lig/ (keys: DRAWN below, and cut)
    python3 ligaments.py files                    joints-lower.glb and parts.json from lumps.glb and what is in tmp/lig/
    python3 ligaments.py                          everything, about five minutes

lumps.glb is joints-lower.glb as build.py left it, with several ligaments to a part. Nothing here touches reshaped.npz or draws the old bands anew:
four lumps were loose bands under one name and are only sorted (SORTED); the hip was one sleeve and is cut (hip_cut).
Every new shape is drawn once, for the left side, and laid on the bones of each side; the right side is looked at in a mirror.
"""
import json, os, subprocess, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from kit import *
from scipy import ndimage as nd
import glb


class Side:
    """S('tibia'): the shin bone of this side, on the left (the right one seen in a mirror); S['sacrum']: a part in the middle of the body; S.of('navicular-bone-of-SIDE-foot')"""
    def __init__(s, name): s.name, s.mirror = name, name == 'right'
    def __call__(s, part): return B(f'{s.name}-{part}', s.mirror)
    def __getitem__(s, part): return B(part, s.mirror)
    def of(s, part): return B(part.replace('SIDE', s.name), s.mirror)


def join(*shapes):
    V, F, at = [], [], 0
    for v, f in shapes: V.append(v); F.append(np.asarray(f) + at); at += len(v)
    return np.vstack(V), np.vstack(F)


def solids(*s): return Solid(*join(*[(x.v, x.f) for x in s]))


_lumps = {}
def LUMP(S, part):
    if not _lumps: _lumps.update({n: (v * 1000, f) for n, _, v, f in glb.meshes(f'{HERE}/lumps.glb')})
    v, f = _lumps[f'{S.name}-{part}']; return (v * [-1, 1, 1], f[:, ::-1]) if S.mirror else (v, f)


# ---------------------------------------------------------------- the lumps, sorted: old part: {new part: a place in the middle of each of its bands}
SORTED = {
    'ankle-ligaments': {'deltoid-ligament': [(55, -85, -9)], 'posterior-talofibular-ligament': [(80, -56, -15)], 'posterior-tibiofibular-ligament': [(84, -52, 4)], 'anterior-talofibular-ligament': [(90, -79, -12)], 'calcaneofibular-ligament': [(91, -58, -32)], 'anterior-tibiofibular-ligament': [(97, -78, 5)]},
    'cruciate-ligaments': {'posterior-cruciate-ligament': [(69, -67, 371)], 'anterior-cruciate-ligament': [(76, -77, 380)]},
    'knee-collateral-ligaments': {'tibial-collateral-ligament': [(43, -82, 354), (36, -72, 375)], 'fibular-collateral-ligament': [(115, -72, 371)]},
    'knee-menisci': {'medial-meniscus': [(53, -83, 368)], 'lateral-meniscus': [(88, -81, 372)]},
    'sacrotuberous-ligaments': {'sacrospinous-ligament': [(31, -24, 818)], 'sacrotuberous-ligament': [(43, -26, 811)]}}


def sort(S, lump):
    """{new part: (points, triangles)}: the loose bands of a lump by where they lie; not a point is moved"""
    v, f = LUMP(S, lump); lab = pieces(len(v), f); out = {}; mid = np.stack([v[lab == i].mean(0) for i in range(lab.max() + 1)]); names = [(n, p) for n, ps in SORTED[lump].items() for p in ps]; far = np.linalg.norm(mid[:, None] - np.array([p for _, p in names], float), axis=2)
    assert len(names) == len(mid) and (far.min(1) < 4).all() and len(set(far.argmin(1))) == len(mid), (lump, far.min(1))
    for i, k in enumerate(far.argmin(1)): g = f[lab[f[:, 0]] == i]; u, h = np.unique(g, return_inverse=True); out.setdefault(names[k][0], []).append((v[u], h.reshape(-1, 3)))
    return {n: join(*x) for n, x in out.items()}


# ---------------------------------------------------------------- the hip
ROWS, COLS, INNER = 19, 42, [0, 1, 4, 7, 10, 13, 17, 18]                                                      # how build.py's hip() numbers its points: 19 rows from socket to thigh bone by 42 fibres round the neck, then the 8 rows of the inner face; hip-grid.npz says which point of the finished file each one is
# each ligament: the fibres at the foot of its two flanks, and the row from which the thin window between the two limbs of the Y is open
STRANDS = {'iliofemoral-ligament': (1, 14, (7, 9, 7)), 'pubofemoral-ligament': (15, 19, None), 'ischiofemoral-ligament': (30, 38, None)}
LEAST = 1.1                                                                                                    # mm of capsule that stay beneath a ligament
DIVE, GUARD = (.9, .25), .5                                                                                    # mm past the foot line and mm down; mm from the foot line to the column that keeps the shading


def hip_cut(S):
    """The sleeve becomes a whole thin sleeve, the capsule, and three ligaments that lie on it. Both have the points of the old surface up to the foot line of each flank, where they meet; past it each dives steeply under the other (DIVE). So the old surface is there in full, no gap can open, and the line where they cross stays on the foot line, however either is thinned. One more column of points close to the line on the open side (GUARD) keeps the shading of the old surface."""
    v, f = LUMP(S, 'hip-ligaments'); order = np.load(f'{HERE}/hip-grid.npz')[S.name]; assert len(v) == len(order) == (ROWS + len(INNER)) * COLS; back = np.argsort(order); v, f = v[order], back[f]; top, bot = v[:ROWS * COLS].reshape(ROWS, COLS, 3), v[ROWS * COLS:].reshape(len(INNER), COLS, 3); N = normals(v, f)[:ROWS * COLS].reshape(top.shape)
    q = np.arange(ROWS); inner = np.stack([[np.interp(q, INNER, bot[:, j, k]) for k in range(3)] for j in range(COLS)]).transpose(2, 0, 1); thick = np.maximum(((top - inner) * N).sum(-1), .2)
    deep = np.maximum(thick - np.maximum(LEAST, .3 * thick), 0); deep[0] = deep[-1] = .3; deep[[1, -2]] = np.minimum(deep[[1, -2]], .55 * thick[[1, -2]]); low = top - N * deep[..., None]; H = S('hip-bone'); low[1:8] = clear(low[1:8], N[1:8], H, .45, True); deep = np.maximum(((top - low) * N).sum(-1), .3)
    def share(j, o, mm): return np.minimum(mm / np.linalg.norm(top[:, (j + o) % COLS] - top[:, j % COLS], axis=1), .3)           # mm from fibre j toward its neighbour, as a share of the way, row by row
    def at(X, j, o, t): t = t.reshape(-1, *[1] * (X.ndim - 2)); return X[:, j % COLS] * (1 - t) + X[:, (j + o) % COLS] * t
    dive = np.minimum(DIVE[1], .5 * thick); dive[[0, -1]] = np.minimum(dive[[0, -1]], .3); feet, out = [], {}                             # feet: (fibre, side on which the capsule is open, rows)
    for a, b, window in STRANDS.values(): feet += [(a, -1, q >= 0), (b, 1, q >= 0)] + ([(window[0], 1, q > window[2]), (window[1], -1, q > window[2])] if window else [])
    for name, (a, b, window) in STRANDS.items():
        n = b - a + 1; c = np.arange(a, b + 1); own = np.ones((ROWS, n), bool); own[:, [0, -1]] = False                                            # own: inside the foot line
        if window: w0, w1, r = window; own[r + 1:, w0 - a:w1 - a + 1] = False; own[r, w0 - a + 1] = False
        far = nd.distance_transform_cdt(np.pad(own, ((3, 3), (0, 0)), 'edge'), 'chessboard')[3:-3]; d = deep[:, c]                                       # far: how many fibres inside the foot line
        d = np.where(far == 1, np.minimum(d, .65), np.where(far == 2, np.minimum(d, 1.2), d)); deep[:, c] = np.where(own, d, 0)
        T = top[:, c]; U = T - N[:, c] * (deep[:, c] + .15)[..., None]; edge = ~own; U[edge] = (T - N[:, c] * np.minimum(.6, .55 * thick[:, c])[..., None])[edge]; full = {j: (T[:, j - a], U[:, j - a]) for j in c}
        def guard(j, o): t = share(j, o, GUARD); return tuple(at(np.stack([full[j][k], full[j + o][k]], 1), 0, 1, t) for k in (0, 1))
        def sink(j, o): t = share(j, o, DIVE[0]); p, m, e = at(top, j, o, t), unit(at(N, j, o, t)), at(dive, j, o, t)[:, None]; return p - m * e, p - m * (e + .2)
        def beyond(i, j, i2, j2, by): return top[i, j] + .7 * (top[i2, j2] - top[i, j]) - by * N[i2, j2]                                              # the tip of the window: a point past the foot line, a little under the capsule
        cols = [sink(a, -1), full[a], guard(a, 1)]
        for j in range(a + 1, b):
            if window and j == w0: cols.append(guard(j, -1)); k0 = len(cols)
            cols.append(full[j])
            if window and j == w1: cols.append(guard(j, 1))
        cols += [guard(b, -1), full[b], sink(b, 1)]; P, Q = (np.stack([x[k] for x in cols], 1) for k in (0, 1))
        if window:                                                                                               # the window: its rim dives under the capsule in the same way
            rows = np.arange(r + 1, ROWS); (p0, q0), (p1, q1) = sink(w0, 1), sink(w1, -1); P[rows, k0 + 1], Q[rows, k0 + 1] = p0[rows], q0[rows]; w = w0 + 1
            out[name] = strand_with_window(P, Q, p1[rows], q1[rows], beyond(r, w, r + 1, w, .5), beyond(r, w, r + 1, w, .75), r, k0, k0 + 2)
        else: out[name] = shell(P.reshape(-1, 3), Q.reshape(-1, 3), grid_faces(P)[1], None)
        V, g = out[name]; out[name] = freed(V, g, np.arange(len(V)) >= len(V) // 2)
    deep[:, np.setdiff1d(np.arange(COLS), np.concatenate([np.arange(a, b + 1) for a, b, _ in STRANDS.values()]))] = 0      # where no ligament lies on it the capsule keeps the old surface
    C, I, D, M, lines, F = [], [], [], [], [], []                                                                # the capsule: its fibres and the new ones beside the foot lines
    for j in range(COLS):
        beside = [(np.zeros(ROWS), deep[:, j])]
        for c, o, rows in feet:
            for side, mm, dives in ((o, GUARD, False), (-o, DIVE[0], True)):
                if (c if side > 0 else c - 1) % COLS != j: continue
                t = share(c, side, mm); e = at(deep, c, side, t); beside.append((t if side > 0 else 1 - t, np.where(rows, np.maximum(at(dive, c, side, t), e) if dives else 0., e)))
        for t, e in sorted(beside, key=lambda x: x[0].mean()): u = t[INNER][:, None]; C.append(at(top, j, 1, t)); M.append(unit(at(N, j, 1, t))); D.append(e); I.append(bot[:, j] * (1 - u) + bot[:, (j + 1) % COLS] * u); lines.append(j)
    C, M, D, I = (np.stack(x, 1) for x in (C, M, D, I)); m = len(lines); R = [*range(ROWS), *range(ROWS + len(INNER) - 1, ROWS - 1, -1)]; have = {frozenset((t[i], t[i - 1])) for t in f for i in range(3)}                       # the edges of the old sleeve: each square keeps its diagonal
    for r0, r1 in zip(R, R[1:] + R[:1]):
        for k in range(m): k1 = (k + 1) % m; a, b, c, d = r0 * m + k, r0 * m + k1, r1 * m + k1, r1 * m + k; F += [(a, b, c), (a, c, d)] if frozenset((r0 * COLS + lines[k], r1 * COLS + (lines[k] + 1) % COLS)) in have else [(a, b, d), (b, c, d)]
    F = np.array(F)
    for _ in range(60):                                                                                          # where the inner face, which has fewer rows, would come through, the capsule stays a little thicker
        V = np.vstack([(C - M * D[..., None]).reshape(-1, 3), I.reshape(-1, 3)]); c = crossings(V, F)
        if not c: break
        hit = np.zeros(len(V), bool); hit[F[np.unique(np.array(c))]] = True; D[hit[:ROWS * m].reshape(ROWS, m)] *= .85
    out['hip-joint-capsule'] = V, (F if G.volume(V, F) > 0 else F[:, ::-1]); return out


def freed(v, f, may):
    """unfold() of kit.py for the points that may move: those of the hidden under side"""
    W = links(len(v), f); v = v.copy()
    for _ in range(60):
        c = crossings(v, f)
        if not c: break
        k = np.zeros(len(v), bool); k[f[np.unique(np.array(c))]] = True; k &= may; v[k] += .3 * (W @ v - v)[k]
    return v, f


def strand_with_window(P, Q, Pk, Qk, tip, tipq, r, k0, k1):
    """The Y: a grid of points P (upper face) and Q (lower face) with the squares between columns k0 and k1 taken out from row r on. The rim of the hole on the k0 side already stands in column k0 + 1; Pk, Qk: the rim on the k1 side; tip: the rim point under the fork, which lies in row r between the two columns."""
    m, n = P.shape[:2]; I = np.arange(m * n).reshape(m, n); V = [P.reshape(-1, 3), Pk, tip[None]]; J = m * n + np.arange(len(Pk)); t = m * n + len(Pk); F = []
    def quad(a, b, c, d): F.extend([(a, c, d), (a, d, b)])                                                    # a b / c d
    for i in range(m - 1):
        for j in range(n - 1):
            if i >= r and k0 <= j < k1: continue
            quad(I[i, j], I[i, j + 1], I[i + 1, j], I[i + 1, j + 1])
    L = lambda i: I[i, k0 + 1]; K = lambda i: J[i - r - 1]                                                     # the two rims, from row r + 1 on
    F += [(I[r, k0], I[r + 1, k0], I[r, k0 + 1]), (I[r + 1, k0], L(r + 1), t), (I[r + 1, k0], t, I[r, k0 + 1]), (I[r, k0 + 1], t, I[r + 1, k1]), (t, K(r + 1), I[r + 1, k1]), (I[r, k0 + 1], I[r + 1, k1], I[r, k1])]
    for i in range(r + 1, m - 1): quad(I[i, k0], L(i), I[i + 1, k0], L(i + 1)); quad(K(i), I[i, k1], K(i + 1), I[i + 1, k1])
    F = np.array(F); V = np.vstack(V); W = np.vstack([Q.reshape(-1, 3), Qk, tipq[None]]); return shell(V, W, F, None)


# ---------------------------------------------------------------- the ligaments that were missing
def spring(S):
    """From the front edge of the shelf of the heel bone forward to the underside of the navicular, a broad thick band like a hammock under the ball of the talus, over the tendon of the tibialis posterior."""
    C, N_, T = S('calcaneus'), S.of('navicular-bone-of-SIDE-foot'), S('talus'); below = solids(S('tibialis-posterior'), S('flexor-digitorum-longus'), S('flexor-hallucis-longus'))
    return band([[(59, -87.4, -27.6), (64.6, -89.6, -29.4), (70, -91.6, -30.8)], [(58.8, -94.4, -27.4), (64.6, -96.2, -29.8), (70, -97.4, -31.6)], [(59, -101.2, -26), (64.2, -102, -28.4), (69.8, -101.4, -30.8)]],
                12, 9, ([0, .2, .5, .8, 1], [3, 4, 4.3, 4, 3]), (C, 3), (N_, 3), [(below, .1), (T, .25), (C, .15), (N_, .15)], edge=.45, rise=3, p=2.6, turns=60, tip=(2, 2), corner=.84)


def inguinal(S):
    """Along the lower edge of the outer belly muscle, from the front upper spine of the ilium to the bump of the pubic bone, slightly hollow upward: a cord in its outer half, flatter and wider toward the pubic bone. Nerve, artery and vein of the thigh pass behind it, the spermatic cord over its inner end."""
    H, O = S('hip-bone'), S('external-oblique'); behind = solids(S('femoral-vein'), S('iliac-veins'), S('femoral-artery'), S('iliac-arteries'), S('femoral-nerve')); over = solids(S('chest-wall-arteries'), S('chest-wall-veins'), S['sperm-ducts'])       # the small vessels of the belly wall climb over it
    # x, then y and z of the upper and of the lower edge: read off cuts through oblique, cord and vessels
    way = [(124, -148, 888.6, -145, 882.6), (119.5, -151.4, 883.6, -148.6, 877.2), (110, -152.6, 873.4, -150, 865.8), (98, -153.8, 861.4, -152, 853.8), (85, -154, 849.8, -152.4, 842.2), (75, -153.4, 840.6, -151, 832.4), (66, -152.2, 832.8, -149.2, 824.6), (59, -150.6, 826.2, -147.4, 818), (52, -149.2, 820.2, -146.2, 812), (46, -149.4, 818, -146.6, 808.6), (40, -148.8, 815.6, -146.4, 805.6), (35, -145.8, 811.6, -143.2, 802.8), (30, -141.6, 807.4, -140, 800)]
    from scipy.interpolate import UnivariateSpline
    c = np.array([(x, (y + u) / 2 - .4, (z + w) / 2) for x, y, z, u, w in way]); x = -c[:, 0]; line = [(q, *(float(UnivariateSpline(x, c[:, k], s=len(c) * .12)(-q)) for k in (1, 2))) for q in np.linspace(118, 32, 12)]; stand = (0, -.3, .95)
    P = cord(line, (H, (128.6, -139.9, 892), stand, 3.2, 1.3), (H, (24.4, -137.5, 801.2), stand, 3.8, 1.4), [(0, 3.5), (.45, 4), (.7, 4.9), (.9, 5), (1, 4.2)], [(0, 1.3), (.5, 1.5), (.75, 1.35), (1, 1.2)], fan=(7, 7), k=16, step=2.5, p=2.2, walls=[(O, .1), (H, .15)], full=True)[3]
    for _ in range(12):                                                                                         # makes room for the vessels in broad shallow hollows: every push is spread over its neighborhood
        D = np.zeros_like(P)
        for M, room in ((behind, .2), (over, .2)): e, g = M(P); D += g * np.clip(room - e, 0, 1.)[..., None]
        D[:3] = D[-3:] = 0; D = nd.gaussian_filter(D, (2.2, 1.1, 0), mode=('nearest', 'wrap', 'nearest')); D[:2] = D[-2:] = 0; P += D
    return unfold(*loft(P))


def anterior_sacroiliac(S):
    """A thin broad sheet over the front of the joint, from the wing of the sacrum to the edge of the ilium's joint surface."""
    H, C = S('hip-bone'), S['sacrum']; both = solids(H, C); over = solids(S('sacral-plexus'), S('lumbar-plexus'), S('iliac-arteries'), *([S('iliac-veins')] if S.mirror else []))    # on the right a vein lies close on the joint, on the left only the tip of one comes out of the bone
    return band([[(47, -47.6, 918), (46.5, -57, 903), (46, -64, 889), (45.5, -65, 877), (45, -62, 868)], [(58, -50, 918), (58.5, -60, 901), (57.5, -68, 884), (56, -71, 872), (53, -70, 864)], [(68, -54.6, 918), (70, -65, 901), (69, -73, 883), (66.6, -76.6, 870), (64, -78, 861)]],
                11, 13, 1.5, (C, 4), (H, 4), [(over, .4), (both, .35)], edge=.4, rise=5, turns=60, tip=(2.5, 2.5), corner=.86)


def posterior_sacroiliac(S):
    """Two bands behind the joint: the short one nearly level, from the first two bumps beside the holes of the sacrum to the rough back part of the ilium; the long one steep, from the third bump to the rear upper spine of the ilium."""
    H, C = S('hip-bone'), S['sacrum']; both = solids(H, C); nerve = Solid(S('sacral-spinal-nerves').v, S('sacral-spinal-nerves').f, sure=True)
    short = band([[(30.4, -38, 906), (29, -33.6, 898), (28.4, -25, 889), (29.4, -16.4, 879.4)], [(36, -29, 909), (34.4, -25.4, 899), (35.4, -20, 890), (38.4, -15.4, 881)], [(41.4, -19.4, 912), (39.4, -17, 901), (42.4, -15.6, 891), (47, -15.6, 882.6)]],
                 9, 10, 2.4, (C, 3), (H, 3), [(nerve, .15), (both, .15)], edge=.4, rise=4, turns=40, tip=(2, 2), corner=.86)
    long = band([[(35, -11, 861.6), (32, -9.6, 859.6), (28.6, -7.8, 858.6)], [(36.4, -10.6, 876), (33.6, -9.4, 875), (30.6, -9.4, 874)], [(41.4, -10.4, 889.6), (38, -8.8, 891), (34.6, -8.6, 893)]],
                12, 7, 1.9, (C, 4), (H, 4), [(nerve, .15), (both, .15), (Solid(*short), .1)], edge=.4, rise=5, turns=60, tip=(2, 2), corner=.82)
    return join(short, long)


def head_of_femur(S):
    """Inside the joint: from the upper half of the pit in the ball of the thigh bone down through the hollow of the socket to both sides of its notch, flat and spread like a fan."""
    H, F = S('hip-bone'), S('femur'); room = np.full((13, 8), .2); room[-3:] = A(-.2, -.9, -1.6)[:, None]              # its last rows sink into the socket: that bone lies on the other side of the band than the femur, which band() does not know, so it is given as a wall only
    ends = H.onto(np.array([(62.6, -91, 802.4), (60.2, -84.6, 800), (61, -76.6, 798.4), (65.6, -69.6, 797.4)]), -1.)
    return band([[(68.6, -81, 822.5), (69, -75.6, 820.5), (69.4, -70, 818.9)], [(63.6, -82, 812), (63.4, -76.4, 811), (63.8, -71, 809.6)], [(61.6, -86, 805), (61, -78.4, 804), (62.6, -71, 802.6)], ends],
                13, 8, ([0, .2, .5, .8, 1], [3.4, 3.4, 2.8, 2.4, 1.8]), (F, 2.4), None, [(F, .25), (H, room)], edge=.4, rise=3, turns=80, v=.3, tip=(1.4, 2.4), corner=.8)


def sac(S, middle, half, most, behind, front, reach=None, step=2.6, power=2.4, room=.2, floor=.25, ease_=10):
    """A flat closed sac, seen from the front an oval round `middle` (x, z) with the half widths `half`: it lies on what is first met from the front of the solids `behind`, evened out, and is up to `most` mm thick, less where the solids `front` leave less room."""
    ph = np.linspace(0, 2 * np.pi, 45)[:-1]; e = lambda t: np.sign(t) * abs(t) ** (2 / power); o = np.c_[middle[0] + half[0] * e(np.cos(ph)), 0 * ph, middle[1] + half[1] * e(np.sin(ph))]; o = curve(np.vstack([o, o[:1]]), 41)[:-1]
    V, f, _ = fill(o, step, frame=np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0.]])); r = np.minimum(((abs(V[:, 0] - middle[0]) / half[0]) ** power + (abs(V[:, 2] - middle[1]) / half[1]) ** power) ** (1 / power), 1)
    far = np.c_[V[:, 0], np.full(len(V), -200.), V[:, 2]]; first = lambda M: -200 + M.hit(far, A(0, 1, 0)); y = np.min([np.nan_to_num(first(M), nan=99) for M in behind], axis=0); lost = y > (reach if reach is not None else 90); y[lost] = np.nan
    e_ = np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]); e_ = np.vstack([e_, e_[:, ::-1]]); deg = np.bincount(e_[:, 0], minlength=len(V)); mean = lambda x: np.bincount(e_[:, 0], x[e_[:, 1]], len(V)) / deg
    s = np.where(lost, np.nanmean(y), y)
    for _ in range(400): s = np.where(lost, mean(s), s)
    base = s.copy()
    for _ in range(ease_): s = np.minimum(.4 * s + .6 * mean(s), base)                                          # stretched over the hollows, never into what it lies on
    s = s - floor; t = np.maximum(most * np.maximum(0, 1 - r ** 2.4) ** .7, .4); lid = np.full(len(V), -1e3)
    for M in front:
        h = M.hit(np.c_[V[:, 0], s + .1, V[:, 2]], A(0, -1, 0)); lid = np.maximum(lid, np.nan_to_num(s + .1 - h, nan=-1e3))
    t = np.clip(np.minimum(t, s - lid - room), .3, None)
    for _ in range(6): t = np.minimum(t, .5 * t + .5 * mean(t))
    back, fore = np.c_[V[:, 0], s, V[:, 2]], np.c_[V[:, 0], s - t, V[:, 2]]; g = f if (normals(fore, f)[:, 1]).mean() < 0 else f[:, ::-1]; return shell(fore, back, g, .5)


def suprapatellar(S):
    quads = [S(n) for n in ('rectus-femoris', 'vastus-intermedius', 'vastus-lateralis', 'patella')]
    return sac(S, (87.6, 421.5), (9.6, 19), 3.6, [S('femur')], [*quads, S('vastus-medialis')])


def prepatellar(S):
    return sac(S, (82, 381), (18.5, 18.5), 3.2, [S('patella'), S('patellar-ligament'), S('rectus-femoris')], [S['skin']], reach=-108)


def infrapatellar(S):
    """It lies against the rear face of the patellar ligament, in the pocket between ligament and shin bone just above the place where they meet, and below the small artery that crosses this gap; most of the pocket is on the outer side, where the bursa is most often seen."""
    L, walls = S('patellar-ligament'), [S('tibia'), S('anterior-tibial-artery')]; mid, half = (88.6, 350.8), (8.2, 3.8); ph = np.linspace(0, 2 * np.pi, 41)[:-1]; e = lambda t: np.sign(t) * abs(t) ** (2 / 2.3)
    V, f, _ = fill(np.c_[mid[0] + half[0] * e(np.cos(ph)), 0 * ph, mid[1] + half[1] * e(np.sin(ph))], 1.1, frame=np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0.]])); x, z = V[:, 0], V[:, 2]; r = np.minimum((abs((x - mid[0]) / half[0]) ** 2.3 + abs((z - mid[1]) / half[1]) ** 2.3) ** (1 / 2.3), 1)
    e_ = np.vstack([f[:, :2], f[:, 1:], f[:, ::2]]); e_ = np.vstack([e_, e_[:, ::-1]]); deg = np.bincount(e_[:, 0], minlength=len(V)); mean = lambda q: np.bincount(e_[:, 0], q[e_[:, 1]], len(V)) / deg
    face = -60 - L.hit(np.c_[x, 0 * x - 60, z], A(0, -1, 0)); past = np.isnan(face); face[past] = np.nanmean(face)   # the rear face of the ligament, carried on past its outer edge
    for _ in range(200): face = np.where(past, mean(face), face)
    s = face
    for _ in range(8): s = np.maximum(.5 * s + .5 * mean(s), face)
    s = s + .12; free = np.min([np.nan_to_num(M.hit(np.c_[x + dx, s, z + dz], A(0, 1, 0)), nan=99) for M in walls for dx, dz in ((0, 0), (.8, 0), (-.8, 0), (0, .8), (0, -.8))], axis=0)
    t = np.clip(np.minimum(2.7 * np.maximum(0, 1 - r ** 2.4) ** .6, free - .2), .15, None)
    for _ in range(6): t = np.minimum(t, .5 * t + .5 * mean(t))
    fore, back = np.c_[x, s, z], np.c_[x, s + t, z]; return shell(fore, back, f if normals(fore, f)[:, 1].mean() < 0 else f[:, ::-1], .3)


DRAWN = {'spring': ('plantar-calcaneonavicular-ligament', spring), 'inguinal': ('inguinal-ligament', inguinal), 'front-si': ('anterior-sacroiliac-ligament', anterior_sacroiliac), 'back-si': ('posterior-sacroiliac-ligament', posterior_sacroiliac),
         'head': ('ligament-of-head-of-femur', head_of_femur), 'supra': ('suprapatellar-bursa', suprapatellar), 'pre': ('prepatellar-bursa', prepatellar), 'infra': ('infrapatellar-bursa', infrapatellar)}


# ---------------------------------------------------------------- names, notes and sources. SAID: part: (name with ~ for the side, note, sources beside BodyParts3D and Gray)
SORTED_NOTE = {'ankle-ligaments': 'The source body has no ligaments here, so this band was laid between the places on the bones that the literature gives, and its width is approximate.',
               'hip-ligaments': 'The source body has no ligaments here, so where this band begins and ends follows published descriptions, and its edges, which blend into the capsule in life, are approximate.'}
HIP, ANKLE = ['ng2019', 'telleria2014', 'tamaki2020', 'wagner2012', 'sp-hip'], SORTED_NOTE['ankle-ligaments']
SAID = {
    'medial-meniscus': ('Medial meniscus of the ~ knee', 'The source body has no menisci, so this one was fitted between its bones after a detailed knee of another man and published sizes, and the narrow gaps above and below it are where the joint cartilage would lie, which is not shown.', ['hubmap-knee', 'beeler2020', 'hamdan2020', 'barnes2026', 'johannsen2012', 'laprade2014', 'sp-medial-meniscus']),
    'lateral-meniscus': ('Lateral meniscus of the ~ knee', 'The source body has no menisci, so this one was fitted between its bones after a detailed knee of another man and published sizes, and the narrow gaps above and below it are where the joint cartilage would lie, which is not shown.', ['hubmap-knee', 'beeler2020', 'hamdan2020', 'barnes2026', 'perelli2022', 'laprade2014', 'sp-lateral-meniscus']),
    'anterior-cruciate-ligament': ('~ anterior cruciate ligament', 'The source body has no cruciate ligaments, so this one follows published measurements, and the twist of its fibers is simplified.', ['hubmap-knee', 'sp-acl', 'runer2023']),
    'posterior-cruciate-ligament': ('~ posterior cruciate ligament', 'The source body has no cruciate ligaments, so this one follows published measurements, is about a fifth shorter than most, and the twist of its fibers is simplified.', ['hubmap-knee', 'winkler2021', 'gali2013', 'sp-pcl']),
    'tibial-collateral-ligament': ('~ tibial collateral ligament', 'The source body has no collateral ligaments, so its course and width follow published measurements; a long outer band and a short deep one are shown, and the thin wide part in front of the deep one is left out.', ['hubmap-knee', 'laprade2007', 'laprade2026', 'sp-mcl']),
    'fibular-collateral-ligament': ('~ fibular collateral ligament', 'The source body has no collateral ligaments, so its course and width follow published measurements.', ['hubmap-knee', 'laprade2003', 'figueroa2021', 'shetty2021', 'chaware2021', 'chappell2014', 'meister2000']),
    'sacrotuberous-ligament': ('~ sacrotuberous ligament', 'The source body has no ligaments here, so its course follows Gray\u2019s Anatomy and its size published averages.', ['aldabe2019', 'hammer2009', 'sp-pelvis']),
    'sacrospinous-ligament': ('~ sacrospinous ligament', 'The source body has no ligaments here, so its course follows Gray\u2019s Anatomy and its size published averages.', ['hammer2009', 'sp-pelvis']),
    'iliofemoral-ligament': ('~ iliofemoral ligament', SORTED_NOTE['hip-ligaments'], [*HIP, 'karunaseelan2026']), 'pubofemoral-ligament': ('~ pubofemoral ligament', SORTED_NOTE['hip-ligaments'], HIP), 'ischiofemoral-ligament': ('~ ischiofemoral ligament', SORTED_NOTE['hip-ligaments'], HIP),
    'hip-joint-capsule': ('Capsule of the ~ hip joint', 'The source body has no capsule here, so its edges follow published descriptions, and it is drawn thinner beneath the three ligaments that strengthen it.', ['ng2019', 'telleria2014', 'dambrosi2021', 'sp-hip']),
    'anterior-talofibular-ligament': ('~ anterior talofibular ligament', ANKLE, ['golano2010', 'yang2021', 'tanaka2024', 'sp-ankle']), 'posterior-talofibular-ligament': ('~ posterior talofibular ligament', ANKLE, ['golano2010', 'sp-ankle']), 'calcaneofibular-ligament': ('~ calcaneofibular ligament', ANKLE, ['golano2010', 'tanaka2024', 'sp-ankle']),
    'deltoid-ligament': ('~ deltoid ligament', 'The source body has no ligaments here, so this one was laid between the places on the bones that the literature gives, as one sheet without a line between its four parts.', ['golano2010', 'lim2025', 'fujimoto2020', 'sp-ankle']),
    'anterior-tibiofibular-ligament': ('~ anterior tibiofibular ligament', ANKLE, ['golano2010', 'yuen2017', 'sp-syndesmosis']), 'posterior-tibiofibular-ligament': ('~ posterior tibiofibular ligament', ANKLE, ['golano2010', 'yuen2017', 'sp-syndesmosis']),
    'plantar-calcaneonavicular-ligament': ('~ plantar calcaneonavicular ligament', 'The source body has no ligament here, so it was fitted between its calcaneus and its navicular bone after measurements on 62 feet, as one band where dissections tell three.', ['santiago2019', 'ajoy2023', 'taniguchi2003', 'mengiardi2016']),
    'inguinal-ligament': ('~ inguinal ligament', 'The source body has no separate ligament here, so it was drawn along the lower edge of its external oblique muscle between the two bony points that Gray names, and its width is approximate.', ['jo2016', 'sarna2020']),
    'anterior-sacroiliac-ligament': ('~ anterior sacroiliac ligament', 'The source body has no ligament here, so it was laid over the front of the joint after Gray\u2019s description, and its edges and thickness are approximate.', ['steinke2010']),
    'posterior-sacroiliac-ligament': ('~ posterior sacroiliac ligament', 'The source body has no ligament here, so its short and its long band were laid between the places that Gray names, with lengths and thickness checked against ultrasound measurements; their widths are approximate.', ['legoff2011', 'moore2010', 'steinke2010']),
    'ligament-of-head-of-femur': ('Ligament of the head of the ~ femur', 'The source body has no ligament here, so it was fitted between the pit in the head of its femur and the notch of the socket after measurements on 229 hips and on scans, and its width is approximate.', ['perumal2019', 'chang2015', 'perumal2017']),
    'suprapatellar-bursa': ('~ suprapatellar bursa', 'The source body has no bursa here, so it was fitted into the free space in front of its femur after sizes measured by ultrasound; the opening into the knee joint that most people have is not shown.', ['martino1992']),
    'prepatellar-bursa': ('~ prepatellar bursa', 'The source body has no bursa here, so it was laid over the front of its patella after the mean sizes in nine knees, as one flat sac where most knees have two or three layers.', ['aguiar2007', 'dye2003']),
    'infrapatellar-bursa': ('~ deep infrapatellar bursa', 'The source body has no bursa here, so it was fitted into the narrow pocket between its patellar ligament and its tibia; it is as high as the mean on scans of living knees, but thinner, and much smaller than bursae that were filled for scans.', ['viegas2007', 'laprade1998', 'aydingoz2004'])}
KIND = {'medial-meniscus': 'cartilage', 'lateral-meniscus': 'cartilage', 'suprapatellar-bursa': 'cartilage', 'prepatellar-bursa': 'cartilage', 'infrapatellar-bursa': 'cartilage'}                # a bursa has no colour of its own on the page of the body: the pale blue sets it off from the bands
AFTER = {**{k: list(v) for k, v in SORTED.items()}, 'hip-ligaments': ['iliofemoral-ligament', 'pubofemoral-ligament', 'ischiofemoral-ligament', 'hip-joint-capsule']}                                    # old part: the new ones


def shapes():
    """{part: (points, triangles)} of everything that is new or cut, both sides, each side where it belongs"""
    out = {}
    for name in ('left', 'right'):
        S = Side(name); own = {n: x for lump in SORTED for n, x in sort(S, lump).items()}; cut = np.load(f'{HERE}/tmp/lig/cut.npz'); own.update({n: (cut[f'{name}-{n}|v'], cut[f'{name}-{n}|f']) for n in AFTER['hip-ligaments']})
        for key, (pid, _) in DRAWN.items(): d = np.load(f'{HERE}/tmp/lig/{key}.npz'); own[pid] = d[f'{name}|v'], d[f'{name}|f']
        out.update({f'{name}-{n}': (v * [-1, 1, 1], f[:, ::-1]) if S.mirror else (v, f) for n, (v, f) in own.items()})
    return out


def files():
    own = shapes(); old = {n: (v * 1000, f) for n, _, v, f in glb.meshes(f'{HERE}/lumps.glb')}; path = f'{HERE}/parts.json'; was = [p for p in json.load(open(path)) if p['id'] in old and p['id'].split('-', 1)[1] not in AFTER]; new = []
    for pid in own: side, base = pid.split('-', 1); name, note, src = SAID[base]; name = name.replace('~', side); new.append(dict(id=pid, name=name[0].upper() + name[1:], systems=['skeletal'], kind=KIND.get(base, 'tendon'), status='schematic', note=note, facts=[], sources=['bodyparts3d', 'gray1918', *src]))
    json.dump(was + new, open(path, 'w'), indent=1, ensure_ascii=False); shape = {**{p['id']: old[p['id']] for p in was}, **own}
    np.savez(f'{HERE}/tmp/mesh.npz', **{f'{n}|{k}': a for n, (v, f) in shape.items() for k, a in (('v', v / 1000), ('f', f))}); subprocess.run([f'{ROOT}/tools/blender-run.sh', '-P', f'{HERE}/export.py'], cwd=ROOT, check=True, stdout=subprocess.DEVNULL); os.remove(f'{HERE}/tmp/mesh.npz')
    print(len(shape), 'parts,', sum(len(f) for _, f in shape.values()), 'triangles')


if __name__ == '__main__':
    os.makedirs(f'{HERE}/tmp/lig', exist_ok=True); asked = sys.argv[1:]
    for key, (pid, draw) in DRAWN.items():
        if asked and key not in asked: continue
        res = {}
        for name in ('left', 'right'): v, f = draw(Side(name)); res[f'{name}|v'], res[f'{name}|f'] = v, f; print(key, name, len(f), audit(v, f), flush=True)
        np.savez(f'{HERE}/tmp/lig/{key}.npz', **res)
    if not asked or 'cut' in asked:
        res = {}
        for name in ('left', 'right'):
            for pid, (v, f) in hip_cut(Side(name)).items(): print(pid, name, len(f), audit(v, f), flush=True); res[f'{name}-{pid}|v'], res[f'{name}-{pid}|f'] = v, f
        np.savez(f'{HERE}/tmp/lig/cut.npz', **res)
    if not asked or 'files' in asked: files()
