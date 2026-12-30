"""Step 8: a plug of cartilage and bone, 15 times larger than life (all numbers here are mm of the model: divide by 15).
Zones in their published shares, a quarter cut away toward the viewer. On the face at the viewer's left the collagen arches, on the right one the cells.
Everything is drawn by rule. Writes tmp/plug.npz: for each piece v, f, n and u (0 to 1, a number for its colors)."""
import numpy as np
from scipy.spatial import cKDTree
from bones import surface
from mesh import TMP, Box, blur, ease, noise, normals, unit
import sys
sys.path.append(TMP + '/../..')
from shapes import smooth_path, tube  # noqa: E402

SCALE, R = 15., 60.                                                          # the real cylinder is 8 mm across
CARTILAGE = 2.2 * SCALE                                                      # about what our medial condyle bears
SHARE = {'superficial-zone': .15, 'middle-zone': .55, 'deep-zone': .30}      # look.md: 10 to 20, 40 to 60, about 30 percent
CALCIFIED, PLATE, SPONGY = .10 * SCALE, .5 * SCALE, 2.6 * SCALE
A, B = np.radians(-45), np.radians(225)                                     # solid from here to there, counted from +x over +y; the gap faces -y
LEFT, RIGHT = np.array([np.cos(B), np.sin(B), 0]), np.array([np.cos(A), np.sin(A), 0])      # along the two cut faces, from the axis outward
OUT_LEFT, OUT_RIGHT = np.array([-LEFT[1], LEFT[0], 0]), np.array([RIGHT[1], -RIGHT[0], 0])      # out of the faces, into the gap

dome = lambda r: -2.2 * (r / R) ** 2
wave = lambda x, y, s, w, a: a * (noise(np.stack([x, y, 0 * x], -1).reshape(-1, 3), w, s) * 1.4).reshape(x.shape)
depth = np.cumsum([0, *[CARTILAGE * v for v in SHARE.values()]])
LEVEL = [lambda x, y: dome(np.hypot(x, y)),
         lambda x, y: dome(np.hypot(x, y)) - depth[1] + wave(x, y, 1, 13, .3),
         lambda x, y: .6 * dome(np.hypot(x, y)) - depth[2] + wave(x, y, 2, 15, .5),
         lambda x, y: -depth[3] + wave(x, y, 3, 6, .75) + wave(x, y, 4, 2.6, .25),                              # the tidemark
         lambda x, y: -depth[3] - CALCIFIED + wave(x, y, 5, 4, .55) + wave(x, y, 6, 1.7, .3)]                   # where it locks into the bone


def slab(top, low, nt=150, nr=36, nz=4):
    """The three quarters of a round slab between two wavy faces: v, f, n (its edges sharp), u (0 at the top, 1 below)."""
    V, F, N, U, at = [], [], [], [], 0
    def sheet(p, n, u, turn):
        nonlocal at
        a, b = p.shape[:2]
        i = np.arange(a * b).reshape(a, b) + at
        q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        V.append(p.reshape(-1, 3)); N.append(np.broadcast_to(n, p.shape).reshape(-1, 3)); U.append(np.broadcast_to(u, (a, b)).ravel()); F.append(f[:, ::-1] if turn else f)
        at += a * b
    t, r = np.linspace(A, B, nt), np.concatenate([[1e-4], np.linspace(1.5, R, nr)])
    tt, rr = np.meshgrid(t, r, indexing='ij')
    x, y = rr * np.cos(tt), rr * np.sin(tt)
    for g, sign, u in ((top, 1, 0.), (low, -1, 1.)):
        e = .25
        n = unit(np.stack([-(g(x + e, y) - g(x - e, y)) / 2 / e, -(g(x, y + e) - g(x, y - e)) / 2 / e, 0 * x + 1], -1)) * sign
        sheet(np.stack([x, y, g(x, y)], -1), n, u, sign > 0)
    k = np.linspace(0, 1, nz)[None]
    x, y = R * np.cos(t)[:, None], R * np.sin(t)[:, None]
    sheet(np.stack([x + 0 * k, y + 0 * k, top(x, y) * (1 - k) + low(x, y) * k], -1), np.concatenate([x, y, 0 * x], 1)[:, None] / R, k, True)
    for way, out, turn in ((LEFT, OUT_LEFT, True), (RIGHT, OUT_RIGHT, False)):
        r = np.concatenate([[1e-4], np.linspace(.6, R, 100)])
        x, y = r[:, None] * way[0], r[:, None] * way[1]
        sheet(np.stack([x + 0 * k, y + 0 * k, top(x, y) * (1 - k) + low(x, y) * k], -1), out, k, turn)
    v, f, n, u = np.concatenate(V), np.concatenate(F), np.concatenate(N), np.concatenate(U)
    a = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    f = f[np.linalg.norm(a, axis=1) > 1e-7]
    wrong = (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * n[f].mean(1)).sum(1) < 0
    f[wrong] = f[wrong][:, ::-1]
    return v, f, n, u


def main():
    out = {}
    def put(k, v, f, n, u):
        out.update({f'{k}|v': v.astype(np.float32), f'{k}|f': f, f'{k}|n': n.astype(np.float32), f'{k}|u': u.astype(np.float32)})
    for i, k in enumerate((*SHARE, 'calcified-cartilage')):
        put(k, *slab(LEVEL[i], LEVEL[i + 1], nt=150 if i > 1 else 90, nr=36 if i > 1 else 16, nz=5))

    # ---- bone: the plate, and below it a sponge of rods and plates with marrow spaces about 0.6 mm wide
    base = -depth[3] - CALCIFIED - PLATE - SPONGY
    G = Box((-R - 3, -R - 3, base - 3), (R + 3, R + 3, -depth[3] + 2), .8)
    x, y, z = np.broadcast_arrays(*G.grid())
    p = G.points().reshape(-1, 3)
    roof = LEVEL[4](x[:, :, 0], y[:, :, 0])[:, :, None]
    rng = np.random.default_rng(5)
    c = np.stack(np.meshgrid(np.arange(-70, 71, 9.6), np.arange(-70, 71, 9.6), np.arange(base - 14, -depth[3] + 12, 11.5), indexing='ij'), -1).reshape(-1, 3)
    c += rng.uniform(-3.4, 3.4, c.shape)
    k = cKDTree(c).query(p * [1, 1, 1], 4, workers=3)[0].astype(np.float32)
    strut = np.minimum(k[:, 2] - k[:, 0] - 1.9, k[:, 1] - k[:, 0] - .25)      # along the edges between three cells rods, here and there a thin plate
    strut = np.minimum(k[:, 2] - k[:, 0] - 2.3, np.where(noise(p, 9, 7) > .12, k[:, 1] - k[:, 0] - 1.5, 9)).reshape(G.n) * .62
    strut = blur(strut.astype(np.float32), .9, .8)
    plate = roof - PLATE + wave(x[:, :, 0], y[:, :, 0], 9, 8, 1.2)[:, :, None] - z
    d = -np.logaddexp(-strut / .6, -plate / .6) * .6                          # they grow out of the plate
    a = np.arctan2(y, x)
    r = np.hypot(x, y)
    wall = np.maximum(r - R, np.minimum(OUT_LEFT[0] * x + OUT_LEFT[1] * y, OUT_RIGHT[0] * x + OUT_RIGHT[1] * y))
    inside = np.maximum(np.maximum(wall, z - roof + .02), base - z)
    core = inside + 8.5 + noise(p, 7, 11).reshape(G.n)                       # the marrow that fills the sponge further in
    v, f = surface(G, np.maximum(np.minimum(d, core), inside).astype(np.float32), 2)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lab = connected_components(coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v), len(v))))[1]
    f = f[lab[f[:, 0]] == np.bincount(lab).argmax()]
    g, i = np.unique(f, return_inverse=True)
    v, f = v[g], i.reshape(-1, 3)
    put('subchondral-bone', v, f, normals(v, f), np.where(G.at(d, v) > .25, ease(G.at(d, v), .2, 1.2) * .5 + .5, .5 * ease(-G.at(inside.astype(np.float32), v), .3, 7)))      # u: bone 0 (cut face) to .5 (deep in a space), marrow 1

    # ---- collagen: arches on the left face, tighter packed and thicker below, flat along the surface
    V, F, at = [], [], 0
    def add(q, r, sides=6):
        nonlocal at
        v, f = tube(q, r, sides)[:2]
        V.append(v); F.append(f + at); at += len(v)
    L3 = lambda s, z, o: np.outer(s, LEFT) + np.outer(z, [0, 0, 1]) + OUT_LEFT * np.reshape(o, (-1, 1))
    h = lambda s, i: LEVEL[i](s * LEFT[0], s * LEFT[1])
    starts = np.arange(1.2, R - .5, 1.55)
    for i, s0 in enumerate(starts):
        wide = rng.uniform(9, 20)
        for side in (-1, 1):
            s = np.array([s0, s0 + rng.uniform(-.15, .15), s0 + side * .3, s0 + side * wide * .22, s0 + side * wide * .6, s0 + side * wide])
            low, mid, one = h(s0, 3) - .6, h(s0, 2), h(s0, 1)
            crown = rng.uniform(-4.3, -1.4)
            z = np.array([low, (low + mid) / 2, mid + .5, (mid + one) / 2 + 1.5, one + rng.uniform(-1.4, .6), crown])
            q = smooth_path(np.stack([s, z, 0 * z], 1), 26)[:, :2]
            keep = (q[:, 0] > .7) & (q[:, 0] < R - .5)
            keep = np.cumprod(keep).astype(bool)
            q = q[keep]
            if len(q) < 8:
                continue
            q[:, 1] = np.minimum(q[:, 1], dome(q[:, 0]) - .55)
            r = np.interp(np.linspace(0, len(q) / 26, len(q)), [0, .35, .8, 1], [.46, .44, .32, .22])
            add(L3(q[:, 0], q[:, 1], .05 + .16 * (i % 3) + .08 * (side > 0)), r)
    for z0 in np.arange(-.75, -depth[1] + .3, -.62):                          # the flat ones on top
        s = np.linspace(.8, R - .6, 60)
        add(L3(s, dome(s) + z0 + .22 * np.sin(s / 3.3 + z0 * 5), .10 + .05 * np.sin(s / 2.1 + z0 * 9)), np.full(60, .25), 5)
    v, f = np.concatenate(V), np.concatenate(F)
    put('collagen-fibers', v, f, normals(v, f), np.zeros(len(v)))

    # ---- cells on the right face, half sunk into it
    V, F, N, at = [], [], [], 0
    a, b = np.meshgrid(np.linspace(0, np.pi, 8), np.linspace(0, 2 * np.pi, 13)[:-1], indexing='ij')
    ball = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3)
    i = np.arange(8 * 12).reshape(8, 12)
    j = np.roll(i, -1, 1)
    bf = np.concatenate([np.stack([i[:-1], i[1:], j[1:]], -1).reshape(-1, 3), np.stack([i[:-1], j[1:], j[:-1]], -1).reshape(-1, 3)])
    bf = bf[np.linalg.norm(np.cross(ball[bf[:, 1]] - ball[bf[:, 0]], ball[bf[:, 2]] - ball[bf[:, 0]]), axis=1) > 1e-9]
    def cell(s, z, wide, high, lean=0., sunk=.1):
        nonlocal at
        e = unit(RIGHT + [0, 0, lean]); up = np.cross(OUT_RIGHT, e); up = up * np.sign(up[2])
        M = np.stack([e * wide / 2, OUT_RIGHT * min(wide, 2.0) / 2 * .8, up * high / 2])
        V.append(ball @ M + RIGHT * s + [0, 0, z] - OUT_RIGHT * sunk); N.append(unit(ball @ np.linalg.inv(M).T)); F.append(bf + at); at += len(ball)
    H = lambda s, i: float(LEVEL[i](np.float64(s * RIGHT[0]), np.float64(s * RIGHT[1])))
    taken = np.zeros((0, 3))
    def free(s, z, gap):
        nonlocal taken
        if len(taken) and (np.hypot((taken[:, 0] - s), (taken[:, 1] - z)) < gap + taken[:, 2]).any():
            return False
        taken = np.vstack([taken, [s, z, gap]])
        return True
    for _ in range(4000):                                                    # flat and crowded
        s, z = rng.uniform(2, R - 2), rng.uniform(-depth[1] + .6, -1.0)
        if free(s, z + 0, 0) and True:
            d = taken[:-1]
            if len(d) and ((abs(d[:, 0] - s) < 3.1) & (abs(d[:, 1] - z) < 1.15)).any():
                taken = taken[:-1]
                continue
            cell(s, z + H(s, 0), 2.6, .75, -.07 * s / R)
    taken = np.zeros((0, 3))
    for _ in range(700):                                                     # round and sparse
        s, z = rng.uniform(2.5, R - 2.5), rng.uniform(H(30, 2) + 1.6, H(30, 1) - 1.6)
        if free(s, z, 1.95):
            cell(s, z, rng.uniform(1.9, 2.2), rng.uniform(1.8, 2.1), rng.uniform(-.4, .4))
    for s in np.arange(3.2, R - 2, 5.1):                                     # in columns
        s += rng.uniform(-.7, .7)
        z, low = H(s, 2) - 1.6 - rng.uniform(0, 1.2), H(s, 3) + 1.4
        while z > low:
            cell(s + rng.uniform(-.12, .12), z, 2.1, 1.55)
            z -= rng.uniform(1.75, 1.95)
    for s in (9, 24, 41, 52):                                                # a few swollen ones in the calcified layer: left out of the tidemark's way
        cell(s, (H(s, 3) + H(s, 4)) / 2, 1.2, .9)
    v, f, n = np.concatenate(V), np.concatenate(F), np.concatenate(N)
    m = (np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * n[f].mean(1)).sum(1) < 0
    f[m] = f[m][:, ::-1]
    put('chondrocytes', v, f, n, np.zeros(len(v)))
    print({k[:-2]: len(out[k]) for k in out if k.endswith('|f')}, 'cells', len(V))
    np.savez(f'{TMP}/plug.npz', **out)


if __name__ == '__main__':
    main()
