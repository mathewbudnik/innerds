"""The end of the gut and what holds it, and the urethra: the anal canal drawn out of the rectum's own wall, one sphincter sleeve round it, the perineal body with its two bars, and a urethra of full width."""
from body import *
from net import arc, unit, closed, Curve, ring, places
from fewer import fewer
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, map_coordinates, spline_filter
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

MID = -.6                                                                       # the middle plane of this pelvis (mean of prostate, sphincter halves and urethra)
LOW = -.1                                                                       # the canal keeps to the middle between the two halves of the pelvic floor, which are mirror images


# ---------------------------------------------------------------- a skin round a field
def smin(a, b, k): h = np.clip(.5 + .5 * (b - a) / k, 0, 1); return b + (a - b) * h - k * h * (1 - h)
def smax(a, b, k): return -smin(-a, -b, k)


def one_sheet(val):
    """values on a grid, negative inside: where two inner corners of a cell's side face each other across two outer ones, the surface would touch itself there; the outer one nearer to it is filled"""
    val = val.copy(); n = val.shape
    while True:
        left = 0
        for ax in range(3):
            b, c = (ax + 1) % 3, (ax + 2) % 3
            for swap in (0, 1):
                at = []
                for db, dc in ((0, swap), (1, 1 - swap), (1, swap), (0, 1 - swap)): s = [slice(None)] * 3; s[b] = slice(db, n[b] - 1 + db); s[c] = slice(dc, n[c] - 1 + dc); at.append(val[tuple(s)])
                p, q, r, t = at; m = (p < 0) & (q < 0) & (r >= 0) & (t >= 0); left += m.sum(); low = r <= t; r[m & low] = -1e-3; t[m & ~low] = -1e-3
        if not left: return val


def skin_of(f, lo, hi, h, target, rounds=10):
    """closed mesh of the surface f = 0 (negative inside): one point per grid cell the surface passes through, drawn onto the surface and spread evenly over it, then thinned out to about target triangles"""
    lo, hi = np.array(lo, float), np.array(hi, float); n = np.ceil((hi - lo) / h).astype(int) + 1; I = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1); val = one_sheet(f(lo + I.reshape(-1, 3) * h).reshape(n)); ins = val < 0
    assert not (ins[0].any() or ins[-1].any() or ins[:, 0].any() or ins[:, -1].any() or ins[:, :, 0].any() or ins[:, :, -1].any()), 'the box is too small'
    S = np.zeros(n - 1); P = np.zeros((*(n - 1), 3)); corner = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]; cut = lambda c: tuple(slice(o, m - 1 + o) for o, m in zip(c, n))
    for a in corner:
        for ax in range(3):
            if a[ax]: continue
            b = list(a); b[ax] = 1; va, vb = val[cut(a)], val[cut(b)]; x = (va < 0) != (vb < 0); t = np.where(x, va / np.where(x, va - vb, 1), 0); P += np.where(x[..., None], np.array(a, float) + np.eye(3)[ax] * t[..., None], 0); S += x
    live = S > 0; idx = np.full(S.shape, -1); idx[live] = np.arange(live.sum()); V = lo + (np.argwhere(live) + P[live] / S[live][:, None]) * h; Q = []
    for ax in range(3):
        b, c = (ax + 1) % 3, (ax + 2) % 3; e = [0, 0, 0]; e[ax] = 1; A = ins[tuple(slice(0, m - o) for o, m in zip(e, n))]; B = ins[tuple(slice(o, m) for o, m in zip(e, n))]
        for w, turn in ((np.argwhere(A & ~B), False), (np.argwhere(~A & B), True)):
            q = []
            for db, dc in ((0, 0), (-1, 0), (-1, -1), (0, -1)): j = w.copy(); j[:, b] += db; j[:, c] += dc; q.append(idx[j[:, 0], j[:, 1], j[:, 2]])
            q = np.stack(q, 1); Q.append(q[:, ::-1] if turn else q)
    Q = np.concatenate(Q); assert (Q >= 0).all(); E = np.unique(np.sort(np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0); m = len(V)
    W = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr(); W = diags(1 / np.asarray(W.sum(1)).ravel()) @ W; pre = spline_filter(np.clip(val, -6, 6), 3); F = lambda p: map_coordinates(pre, ((p - lo) / h).T, order=3, prefilter=False, mode='nearest'); g = lambda p, e=.2: np.stack([F(p + d) - F(p - d) for d in np.eye(3) * e], 1) / (2 * e)
    for k in range(rounds):
        u = unit(g(V)); s = W @ V - V; V = V + (s - (s * u).sum(1)[:, None] * u) * .5; d = g(V); V = V - np.clip(F(V) / np.maximum((d * d).sum(1), .2), -.5, .5)[:, None] * d
    a, b = np.linalg.norm(V[Q[:, 0]] - V[Q[:, 2]], axis=1), np.linalg.norm(V[Q[:, 1]] - V[Q[:, 3]], axis=1); T = np.vstack([np.where((a <= b)[:, None], Q[:, [0, 1, 2]], Q[:, [0, 1, 3]]), np.where((a <= b)[:, None], Q[:, [0, 2, 3]], Q[:, [1, 2, 3]])])
    assert closed(T); return fewer(V, T, target)


# ---------------------------------------------------------------- the rectum's lower end and the anal canal
# front and back wall in the middle plane (y, z) and half the width from side to side, from the unchanged rectum down to the skin
OUTLINE = np.array([
    (-54.6, 797.5, -14.6, 797.5, 20.6), (-55.9, 792.5, -17.2, 793.9, 19.6), (-56.2, 787.2, -21.0, 790.6, 18.2), (-55.4, 781.8, -25.0, 789.2, 16.0), (-53.8, 777.4, -28.6, 788.5, 13.2), (-51.4, 774.7, -31.1, 786.7, 10.4), (-48.6, 772.0, -32.4, 783.9, 8.4),
    (-46.0, 768.6, -32.4, 779.6, 7.1), (-43.4, 764.7, -31.2, 774.2, 6.3), (-40.5, 760.7, -29.1, 769.3, 5.9), (-37.5, 757.5, -26.6, 765.8, 5.7), (-34.4, 755.0, -23.5, 763.0, 5.6), (-31.2, 752.9, -20.5, 760.8, 5.4), (-29.5, 751.9, -18.9, 759.6, 5.0)])


class Canal:
    """front and back outline as smooth lines over x = 0 (unchanged rectum) to 1 (skin): middle, half depth, half width, directions"""
    def __init__(s):
        o = OUTLINE; m = (o[:, :2] + o[:, 2:4]) / 2; s.x = arc(m) / arc(m)[-1]; s.o = CubicSpline(s.x, o); s.length = arc(m)[-1]
    def at(s, x):
        o = s.o(x); f, b = o[..., :2], o[..., 2:4]; d = (b - f) / 2; a = np.linalg.norm(d, axis=-1); return (f + b) / 2, a, o[..., 4], d / a[..., None]


def rectum(M=26):
    v, f = shape('FJ2571'); C = Canal(); T = field(v, f); keep = (v[f][:, :, 2] > 797.6).all(1); g = f[keep]
    e = np.vstack([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]); s = {(a, b) for a, b in e.tolist()}; nxt = {b: a for a, b in s if (b, a) not in s}; start = min(nxt, key=lambda i: v[i, 2]); loop = [start]                # border of what stays, in the direction the new faces need
    while nxt[loop[-1]] != start: loop.append(nxt[loop[-1]])
    assert len(loop) == len(nxt); a = np.arange(M) * 2 * np.pi / M; X = np.r_[np.linspace(.0, 1, 27)]; rows = []
    for x in X:
        c, A, w, d = C.at(x); o = np.array([LOW * min(1, x * 3) + -1.6 * (1 - min(1, x * 3)), *c]); e1, e2 = np.array([1., 0, 0]), np.array([0, *d]); n = 2 + .25 * np.sin(np.pi * min(1, x * 1.3)); co, si = np.cos(a), np.sin(a); k = (np.abs(co / w) ** n + np.abs(si / A) ** n) ** (-1 / n)
        dirs = co[:, None] * e1 + si[:, None] * e2; new = o + dirs * k[:, None]; mix = np.clip((x - .02) / .26, 0, 1); mix = mix * mix * (3 - 2 * mix)
        if mix < 1:                                                              # still the old wall: where rays from the middle leave it
            t = np.full(M, 8.); 
            for _ in range(60): t -= T(o + dirs * t[:, None])[0] * .9
            new = o + dirs * (t * (1 - mix) + k * mix)[:, None]
        rows.append(new)
    c, A, w, d = C.at(1.); o = np.array([LOW, *c]); e2 = np.array([0, *d]); n = np.cross([1, 0, 0], e2); n = n if n[2] < 0 else -n                     # the outlet: a rounded rim round a shallow slit from front to back
    for sx, sy, h in ((.82, .90, .75), (.48, .72, .85), (.16, .50, .25)): rows.append(o + np.cos(a)[:, None] * w * sx * np.array([1., 0, 0]) + np.sin(a)[:, None] * A * sy * e2 + n * h)
    R = np.array(rows); base = len(v); V = np.vstack([v, R.reshape(-1, 3), o - n * .9]); idx = base + np.arange(len(R) * M).reshape(-1, M); F = [g]; end = len(V) - 1
    for i in range(len(R) - 1): p, q = idx[i], idx[i + 1]; F += [np.c_[p, np.roll(p, -1), np.roll(q, -1)], np.c_[p, np.roll(q, -1), q]]
    F.append(np.c_[idx[-1], np.roll(idx[-1], -1), np.full(M, end)])
    # the strip between the border of the old mesh and the first new ring: of all ways round, the one with the least area that nowhere folds over
    m = R[0].mean(0); ang = lambda p: np.arctan2(p[:, 1] - m[1], p[:, 0] - m[0]); way = lambda x: np.sign(np.angle(np.exp(1j * np.diff(np.r_[x, x[0]]))).sum()); L = np.array(loop); L = L if way(ang(R[0])) == way(ang(v[L])) else L[::-1]; L = np.roll(L, -np.linalg.norm(v[L] - R[0, 0], axis=1).argmin()); na, nb = M, len(L)
    ia, ib = np.r_[idx[0], idx[0][0]], np.r_[L, L[0]]
    def cost(q):
        p = V[np.array(q)]; w = np.cross(p[1] - p[0], p[2] - p[0]); return np.linalg.norm(w) / 2 + (100 if w @ T(p.mean(0)[None])[1][0] * turn < .8 * np.linalg.norm(w) else 0)
    q = V[np.array([ib[0], ia[1], ia[0]])]; turn = np.sign(np.cross(q[1] - q[0], q[2] - q[0]) @ T(q.mean(0)[None])[1][0]); best, frm = np.full((na + 1, nb + 1), np.inf), {}; best[0, 0] = 0
    for i in range(na + 1):
        for j in range(nb + 1):
            for di, dj in ((1, 0), (0, 1)):
                if i + di > na or j + dj > nb: continue
                q = (ib[j], ia[i + 1], ia[i]) if di else (ib[j], ib[j + 1], ia[i]); c_ = best[i, j] + cost(q)
                if c_ < best[i + di, j + dj]: best[i + di, j + dj] = c_; frm[i + di, j + dj] = (di, dj, q)
    i, j, S = na, nb, []
    while i or j: di, dj, q = frm[i, j]; S.append(q); i -= di; j -= dj
    S = np.array(S); body = np.vstack(F[1:]); F = np.vstack([g, S, body]); used = np.unique(F); r = np.full(len(V), -1); r[used] = np.arange(len(used)); V, F = V[used], r[F]; new = np.arange(len(g), len(F))
    for flip_s in (0, 1):                                                       # both new pieces are turned to fit the old one
        for flip_b in (0, 1):
            H = F.copy(); a_, b_ = len(g), len(g) + len(S); H[a_:b_] = H[a_:b_, ::-1] if flip_s else H[a_:b_]; H[b_:] = H[b_:, ::-1] if flip_b else H[b_:]
            if closed(H): return V, H, dict(kept=len(g), strip=len(S), loop=len(L), strip_cost=float(best[na, nb]), length=float(C.length))
    raise ValueError('the canal does not close')


def make_room(v, f, behind, lo=778., hi=838., gap=.25, turns=40):
    """moves the back wall of the rectum in, softly, until what runs down in front of the sacrum and the pelvic floor no longer lies in it. behind: points on the surfaces of those neighbors"""
    v = v.copy(); start = v.copy(); q = np.vstack(behind); E = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); n = len(v); W = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); W = diags(1 / np.asarray(W.sum(1)).ravel()) @ W
    free = np.clip((hi - v[:, 2]) / 8, 0, 1) * np.clip((v[:, 2] - lo) / 5, 0, 1); q = q[(np.abs(q - v.mean(0)) < 60).all(1) & (q[:, 2] > lo) & (q[:, 2] < hi) & (q[:, 1] > -45)]
    for _ in range(turns):
        d, g = field(v, f)(q, reach=9.); k = (d < gap - .05) & (g[:, 1] > .3)
        if not k.any(): break
        t = v[f]; p, i = G.scatter(v, f, np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2, .8); i = i[cKDTree(p).query(q[k])[1]]; need = np.minimum(gap - d[k], .8); o = np.argsort(need); add, to = np.zeros(n), np.zeros((n, 3)); c = f[i[o]]; add[c.T] = need[o]; to[c.T] = -g[k][o]; s = to * add[:, None]                                     # the deepest one counts
        for _ in range(14): s = W @ s; s += to * np.maximum(add * .6 - (s * to).sum(1), 0)[:, None]
        v = v + s * free[:, None]
    return v, float(np.linalg.norm(v - start, axis=1).max())


# ---------------------------------------------------------------- the sphincter and the perineal body
def bar(p, q, ra, rb, e):
    """how far a point is from a flat strap along the line q with half-widths ra (in the direction e, square to the line) and rb; about zero on its surface, negative inside. Its cross-section lies half way between an ellipse and a plate with round edges"""
    t = unit(np.gradient(q, axis=0)); k = cKDTree(q).query(p)[1]; d = p - q[k]; l = (d * t[k]).sum(1); a = unit(e - (t @ e)[:, None] * t); b = np.cross(t, a); x, y = (d * a[k]).sum(1), (d * b[k]).sum(1); x0, y0 = ra[k], rb[k]
    z0 = np.minimum(x0, y0); beyond = np.where((k == 0) | (k == len(q) - 1), np.abs(l), 0.); r, w = [np.sqrt((x / x0 ** n) ** 2 + (y / y0 ** n) ** 2 + (beyond / z0 ** n) ** 2) + 1e-9 for n in (1, 2)]; return (r * (r - 1) / w + np.sqrt(np.maximum(np.abs(x) - (x0 - z0), 0) ** 2 + np.maximum(np.abs(y) - (y0 - z0), 0) ** 2 + beyond ** 2) - z0) / 2


def grip(g, bone, deep, k, out):
    """g, spread out over the surface of a bone where it meets it, by up to out, and cut off a little way inside. bone: distance from its surface"""
    return smax(smax(smin(g, bone + deep, k), g - out, .6), -deep - bone, .4)


def tube_line(points, step=.4): return G.spline(np.array(points, float), step)


HELD = np.array([(11.4, -32.6, 760.6), (11.9, -28.5, 761.6), (-11.8, -32.0, 760.9), (-12.9, -28.7, 762.0)])       # here the lower rectal arteries of pelvis-vessels end, in the half rings that the sleeve takes the place of


def spread(v, f, step): return G.scatter(v, f, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2, step)[0]


def sphincter(R, near, beside, skin, coccyx, target=2200):
    """one sleeve round the canal, from the bend to the skin; out of the lower half of its back a flat wedge runs up to the tip of the tailbone, wide at the sleeve and as wide as the bone above. It fills the space between the two but for the gap in which the sling of the puborectal muscle passes behind the upper half of the sleeve (there the sleeve's wall is thinner).
    R: field of the new rectum; near: fields it has to leave free, with the gap; beside: the meshes of those that lie along its sides; coccyx: field of the bone the band is tied to. The wall is a little thicker where it has to hold the end of an artery"""
    C = Canal(); xs = np.linspace(.3, 1, 300); m, A, w, d = C.at(xs); s = arc(m); s = s[-1] - s                                      # s: mm above the outlet
    tree = cKDTree(m); band = tube_line([(LOW, -22.5, 760.8), (LOW, -19.4, 766.2), (MID, -17.0, 772.0), (MID, -15.4, 778.5), (MID, -13.9, 783.8)]); u = np.linspace(0, 1, len(band)); ra, rb = np.interp(u, [0, .25, .5, .75, 1], [8.0, 6.4, 5.0, 4.0, 2.9]), np.interp(u, [0, .25, .5, .75, 1], [2.8, 3.9, 4.5, 3.8, 3.5]); swell = np.zeros(len(HELD))
    def place(p):
        """where a point lies beside the canal: the nearest place on its middle line, its side (from -1, the right, to 1) and how far behind it is (from -1, in front, to 1), mm above the outlet, distance from the middle"""
        k = tree.query(p[:, 1:])[1]; far = np.linalg.norm(p - np.c_[np.full(len(p), LOW), m[k]], axis=1); return k, (p[:, 0] - LOW) / np.maximum(far, 1e-6), ((p[:, 1:] - m[k]) * d[k]).sum(1) / np.maximum(far, 1e-6), s[k] + ((p[:, 1:] - m[k]) * np.c_[-d[k][:, 1], d[k][:, 0]]).sum(1), far
    wanted = lambda q, side, back: np.interp(q, [0, 3, 8, 14, 21, 24, 26.5, 28], [3.8, 5.6, 6.6, 6.9, 7.2, 5.5, 3.0, 1.8]) * (1 - .1 * side ** 4) - 2 * np.clip(back, 0, 1) ** 2 * np.exp(-((q - 11) / 5) ** 2)
    # how thick the wall may be on every side and at every height: as wanted, or as much as the pelvic floor and the veins leave, evened out so that they leave no creases in it
    wall = np.vstack([spread(v, f, .4) for v, f in beside]); _, a, b, q, _ = place(wall); t = R(wall)[0] - .15; k = (q > -1) & (q < 28) & (t < 11) & (t > 0); a, q, t = np.arctan2(b, a)[k], q[k], t[k]; Q, H = np.arange(0, 28.1, .5), np.arange(72) * np.pi / 36; room = np.full((len(Q), 72), 99.)
    for i, x in enumerate(Q):
        n = np.abs(q - x) < 1.8
        for j, y in enumerate(H): l = n & (np.cos(a - y) > np.cos(.28)); room[i, j] = t[l].min() if l.any() else 99.
    thick = np.minimum(wanted(Q[:, None], np.cos(H), np.sin(H)), room); thick = gaussian_filter1d(gaussian_filter1d(thick, 2.4, axis=0, mode='nearest'), 2.6, axis=1, mode='wrap'); thick = np.c_[thick, thick, thick]
    def f(p):
        k, side, back, q, far = place(p); top = 26.6 - .6 * back
        t = map_coordinates(thick, [np.clip(q, 0, 28) * 2, np.arctan2(back, side) * 36 / np.pi + 72 + 1e-6], order=1, mode='nearest') + (swell * np.exp(-((p[:, None] - HELD) ** 2).sum(2) / 18)).max(1); dist = R(p)[0]; g = smax(dist - t, -dist - .3, .5); g = smax(g, 1.0 - q, 1.6); core = 1 - np.hypot((p[:, 0] - LOW) / (.85 * w[k]), back * far / (.88 * A[k])); g = np.maximum(smax(g, q - top, 2.), core * w[k]); b = bar(p, band, ra, rb, np.array([1., 0, 0])); i = np.minimum(g, b) < 2; free = np.full(i.sum(), 9.); h = np.clip((p[i, 2] - 777.5) / 4.5, 0, 1) * (p[i, 1] > -19); less = 2.2 * h * h * (3 - 2 * h)                 # at the tip of the tailbone the two great gluteal muscles of the source meet in the middle: there the band lies in their edges
        for F, gap in near: x = F(p[i])[0] - gap + less; b[i] = smax(b[i], -x, .8); free = np.minimum(free, x)
        g = smax(smin(g, b, 4.), -dist - .3, .5); g[i] = smax(g[i], -free, .5)
        return smax(smax(g, -.8 - coccyx(p)[0], 1.2), .25 - skin(p)[0], .4)
    for _ in range(4): swell = np.maximum(swell + f(HELD) + .6, 0)                # until each of them lies 0.6 mm inside
    return skin_of(f, (-18, -58, 743), (17, -8, 790), .9, target)


def perineal(sleeve, bones, near, target=1500):
    """the perineal body, a small rounded wedge against the front of the sleeve, and a flat slip from it to the inner side of the front of each sit bone, where it spreads out along the edge of the bone. sleeve: field of the sphincter; bones: fields of the left and the right hip bone"""
    ys = np.arange(-70, -34, .1); zs = np.array([755.6, 758.0, 760.6, 763.4, 765.8]); out = np.array([2.2, 3.1, 3.2, 2.5, 1.5]); mid = []
    for z, o in zip(zs, out): d = sleeve(np.c_[np.full(len(ys), MID), ys, np.full(len(ys), z)])[0]; mid.append((MID, ys[np.flatnonzero((d > o - .3) & (ys < ys[d.argmin()]))[-1]], z))
    body = tube_line(mid, .3); wide, deep = np.interp(body[:, 2], zs, [4.8, 6.4, 6.6, 5.2, 3.2]), np.interp(body[:, 2], zs, out + .4); ends = []; rods = []; flat = unit(np.array([0, -.85, .53]))                  # the slips lie flat in the plane between the two lower edges of the hip bones
    for sx, B in zip((1, -1), bones):
        q = np.array([[sx * 32.5, -61.0, 760.0]])
        for _ in range(20): d, g = B(q); q = q - g * (d + .7)[:, None]                                                                       # its end sits 0.7 mm inside the bone
        end = q[0]; way = B(q)[1][0]; line = tube_line([(MID + sx * 1.0, -50.8, 757.6), (MID + sx * 10, -53.4, 757.2), (MID + sx * 21, -57.0, 757.5), end + unit(way * [1, .3, .35] + np.array([-sx * 1.6, .3, 0])) * 4.5, end]); u = np.linspace(0, 1, len(line)); ends.append(end)
        rods.append((line, np.interp(u, [0, .25, .55, .8, 1], [5.4, 4.6, 4.6, 5.6, 6.0]), np.interp(u, [0, .25, .55, .8, 1], [2.8, 1.7, 1.3, 1.3, 1.4])))
    def f(p):
        g = bar(p, body, wide, deep, np.array([1., 0, 0]))
        for (l, a, b), B in zip(rods, bones): g = smin(g, grip(bar(p, l, a, b, flat), B(p)[0], .9, 1.5, .3), 4.)
        i = g < 1.5
        for F, gap in near: g[i] = smax(g[i], gap - F(p[i])[0], .8)
        g[i] = smax(g[i], -.3 - sleeve(p[i])[0], .5); return g
    lo, hi = np.min(ends, 0) - 9, np.max(ends, 0) + 9; v, t = skin_of(f, (lo[0], -73, 740), (hi[0], -36, 772), .6, target); return v, t, np.array(ends)


# ---------------------------------------------------------------- the urethra
# its middle (y, z) from the neck of the bladder into the bulb, and half its width
URETHRA = np.array([(-80.9, 790.0, 3.1), (-81.5, 787.6, 3.6), (-82.3, 784.0, 4.1), (-83.6, 779.6, 3.9), (-85.4, 775.6, 3.1), (-87.6, 772.0, 2.75), (-90.2, 768.6, 2.75), (-93.6, 765.6, 2.8), (-98.2, 763.4, 3.3), (-104, 762.6, 3.8), (-110.5, 763.4, 3.9), (-117, 765.4, 3.7), (-123.5, 767.8, 3.4)])
# its last stretch: mm before the opening, half the width from side to side and from back to front, and how far its middle lies in front of the source's line
FOSSA = np.array([(18, 3.0, 3.0, 0), (15, 3.1, 3.2, 0), (12.5, 3.3, 3.75, -.15), (10, 3.4, 4.2, -.3), (7.5, 3.4, 4.25, -.45), (5.5, 3.2, 3.95, -.6), (4, 2.8, 3.65, -.55), (2.6, 2.1, 3.3, -.4), (1.2, 1.4, 3.0, -.1), (0, .9, 2.7, .35)])


def urethra(spongy, sides=12):
    """a tube along the source's own course as wide as the sources say; from the bulb on it keeps to the middle of the spongy body, whose field is given. In the glans it widens into the navicular fossa, as high as the cavernous bodies in front and the groove of the glans at the back leave it room, and opens as an upright slit"""
    old = G.resample(G.centre_line(shape('FJ3148'), a=(0, -80, 793), step=1.0, radius=True)[0], 2.0); s = arc(old); q = old[s > 66]; t = unit(np.gradient(q, axis=0)); g = np.arange(-4, 4.01, .1); left = s[-1] - s[s > 66]; move = np.zeros(len(q))
    for i in range(len(q)):                                                      # the deepest place across the spongy body, from back to front
        e = unit(np.cross(t[i], [1, 0, 0])); d = -spongy(q[i] + g[:, None] * e)[0]; w = np.clip(d - d.max() + .25, 0, None); move[i] = w @ g / w.sum()
    move = gaussian_filter1d(move, 2, mode='nearest') * np.clip((left - 2) / 10, 0, 1); q = q + move[:, None] * unit(np.cross(t, [1, 0, 0])); q[:, 0] = MID
    line = G.spline(np.vstack([np.c_[np.full(len(URETHRA), MID), URETHRA[:, :2]], q[2::3], q[-1:]]), 1.); s = arc(line); at = [s[np.linalg.norm(line - [MID, y, z], axis=1).argmin()] for y, z, _ in URETHRA]; L = s[-1]
    r = np.interp(s, [*at, at[-1] + 10], [*URETHRA[:, 2], 3.0]); c = Curve(line, gaussian_filter1d(r, 1.5, mode='nearest')); x = np.r_[places(c, 0, c.L - FOSSA[0, 0], .12, 4.5), c.L - FOSSA[1:, 0]]; P, T = c.p(x), c.tan(x); e2 = unit(np.cross(T, [1., 0, 0])); a = np.arange(sides) * 2 * np.pi / sides; R = c.r(x); W = R.copy(); n = len(FOSSA); W[-n:], R[-n:] = FOSSA[:, 1], FOSSA[:, 2]; P[-n:] += FOSSA[:, 3:] * e2[-n:]
    V = [P[i] + np.cos(a)[:, None] * W[i] * np.array([1., 0, 0]) + np.sin(a)[:, None] * R[i] * e2[i] for i in range(len(x))]; inner = lambda i, k, d: P[i] + (V[i] - P[i]) * k + T[i] * d
    V = [inner(0, .6, -.5)] + V + [inner(len(x) - 1, .62, -.7)]; n = len(V); idx = np.arange(n * sides).reshape(n, sides); F = []
    for i in range(n - 1): p, q_ = idx[i], idx[i + 1]; F += [np.c_[p, np.roll(p, -1), np.roll(q_, -1)], np.c_[p, np.roll(q_, -1), q_]]
    F += [np.c_[np.roll(idx[0], -1), idx[0], np.full(sides, n * sides)], np.c_[idx[-1], np.roll(idx[-1], -1), np.full(sides, n * sides + 1)]]; V = np.vstack([*V, P[0] - T[0] * .65, P[-1] - T[-1] * 1.1]); F = np.vstack(F); F = F if G.volume(V, F) > 0 else F[:, ::-1]
    return V, F, np.c_[P, R, W]
