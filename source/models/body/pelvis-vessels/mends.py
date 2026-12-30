"""The shapes of the source that this piece bends, leads on or presses in so that its arteries fit, written to reshaped.npz ('<shape id>|v' in metres, '<shape id>|f'), which the page takes instead of
the source's own. Called by build.py before the arteries are laid; body.py hands out the shapes as they are here.

femoral arteries (FJ2074, FJ2143)               the blind top, which lay in the vein, is bent into the line of the external iliac artery (from z 800 up) and draws in under its skin
descending aorta (FJ3427)                       the blunt end draws in under the fork that takes its place (below z 962)
inferior epigastric arteries (FJ3511, FJ3604)   a new first stretch (16 and 8 mm): the source has them begin in the old line of the external iliac artery, the left one in what is the vein
superficial epigastric arteries (FJ3529, FJ3614)    led on to the front of the femoral artery: the source has them begin in the blind end of its external iliac artery
left common, both external iliac veins (FJ3465, FJ3484, FJ3568)    pressed in where an artery passes: the median sacral one behind the first, the external iliac ones beside the others
veins that end in the first of these (FJ3469, FJ3522, FJ3523, FJ3524)    moved along with its wall
descending and sigmoid colon with two of its bands (FJ2567, FJ2568, FJ2570)    pressed in from behind where the left external iliac artery and vein pass
both piriformis muscles (FJ1428, FJ1428M)       the upper edge lowered by 2 to 3 mm where the superior gluteal artery passes over it
both superior gluteal veins (FJ3531, FJ3616)    led aside by 2 to 3 mm, out of the way of that artery and its lateral sacral branch"""
import numpy as np
from scipy.spatial import cKDTree
import body as B
from body import G
import arteries as R
import tree as T

unit = T.unit
ease = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


def finer(v, f, parts=2, much=.75):
    """a coarse shape cut finer and made as round as its shading makes it look: the page's own step (rounded in models/body/mend.py), so that what is measured on it here is what the page will show"""
    n = np.zeros_like(v); way = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); [np.add.at(n, f[:, k], way) for k in range(3)]; n = unit(n)
    grid = [(a, b, parts - a - b) for a in range(parts + 1) for b in range(parts + 1 - a)]; place, spots = {k: i for i, k in enumerate(grid)}, np.array(grid) / parts
    tiles = np.array([[place[a + 1, b, c], place[a, b + 1, c], place[a, b, c + 1]] for a, b, c in ((a, b, parts - 1 - a - b) for a in range(parts) for b in range(parts - a))] + [[place[a, b + 1, c + 1], place[a + 1, b, c + 1], place[a + 1, b + 1, c]] for a, b, c in ((a, b, parts - 2 - a - b) for a in range(parts - 1) for b in range(parts - 1 - a))])
    flat = np.einsum('sc,tcx->tsx', spots, v[f]); bent = np.zeros_like(flat)
    for c in range(3): p, m = v[f[:, c]][:, None], n[f[:, c]][:, None]; bent += spots[None, :, c, None] * (flat - ((flat - p) * m).sum(2, keepdims=True) * m)
    return B.weld(((1 - much) * flat + much * bent).reshape(-1, 3), (tiles[None] + np.arange(len(f))[:, None, None] * len(spots)).reshape(-1, 3), 1e-3)


def halved(v, f, most, where):
    """every edge longer than `most` cut in the middle, until none is left, where(middles) says so"""
    for _ in range(9):
        e, at = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0, return_inverse=True); mid = v[e].mean(1); long = (np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) > most) & where(mid)
        if not long.any(): break
        new = np.full(len(e), -1); new[long] = len(v) + np.arange(long.sum()); v = np.vstack([v, mid[long]]); m = new[at.ravel()].reshape(3, -1).T; out = [f[(m < 0).all(1)]]
        for k in range(3):
            q, w = np.roll(f, -k, 1), np.roll(m, -k, 1); a, b, c = q.T; x, y, z = w.T; one, two = (x >= 0) & (y < 0) & (z < 0), (x < 0) & (y >= 0) & (z >= 0)
            out += [np.stack(t, 1)[g] for g, ts in ((one, ((a, x, c), (x, b, c))), (two, ((a, b, y), (a, y, z), (z, y, c)))) for t in ts]
        a, b, c = f.T; x, y, z = m.T; g = (m >= 0).all(1); f = np.vstack(out + [np.stack(t, 1)[g] for t in ((a, x, z), (x, b, y), (z, y, c), (x, y, z))])
    return v, f


def bent(v, a, b, wide):
    """points of a tube taken from its old centre line a to the new one b (as many points on both), every cross-section turned with the line and widened `wide` times"""
    t, u = G.tangent(a), G.tangent(b); d, i = cKDTree(a).query(v); m = len(a) - 1; best = np.full(len(v), 1e9); X = v.copy()
    for j in (i - 1, i):
        j = np.clip(j, 0, m - 1); e = a[j + 1] - a[j]; w = np.clip(((v - a[j]) * e).sum(1) / (e * e).sum(1), 0, 1)[:, None]; mix = lambda y: y[j] * (1 - w) + y[j + 1] * w; o = v - mix(a); far = np.linalg.norm(o, axis=1)
        p, q = unit(mix(t)), unit(mix(u)); c = np.cross(p, q); k = 1 / (1 + (p * q).sum(1, keepdims=True)); turned = o + np.cross(c, o) + np.cross(c, np.cross(c, o)) * k; z = far < best; X[z], best[z] = (mix(b) + turned * mix(wide[:, None]))[z], far[z]      # the least rotation that takes the old direction to the new one
    return X


# how far the blunt ends of the source draw in under my skin (mm), by the height of the centre line
HIDE = dict(aorta=((947.5, 955, 958.8, 960.1, 960.7, 961.1, 961.5), (3.2, 3, 2.7, 2.1, 1.2, .45, 0)), groin=((822.68, 823.08, 823.48, 824.1, 825.2, 832), (0, .45, 1.2, 2.1, 2.7, 3)))


def femoral(W, side):
    """the top of the femoral artery on the line that the external iliac artery comes down on"""
    m = 1 if side == 'left' else -1; sid = 'FJ2074' if m > 0 else 'FJ2143'; v, f = halved(*finer(*G.mesh(B.ENTRY[sid]), 4), .7, lambda x: x[:, 2] > 814); q, r = R.trunk_line(W, side); q, r = q[::-1], r[::-1]
    a, ra = B.follow(v, f, (m * 49.9, -131.6, 780), (0, .1, 1), step=.5); a = G.soften(a, 2); i = int(np.abs(a[:, 2] - 799).argmin()); a, ra = a[i:], ra[i:]; s = G.arc(a); j = G.nearest(q, a[0])[0]; x = G.arc(q[j:]); b = np.stack([np.interp(s, x, q[j:, k]) for k in range(3)], 1); rb = np.interp(s, x, r[j:]); ra = np.where(s > s[-1] - 5, np.interp(s[-1] - 5, s, ra), ra)
    k = ease(s / 7)[:, None]; b = a + (b - a) * k; wide = 1 + (np.maximum(rb - np.interp(b[:, 2], *HIDE['groin']), 1.5) / ra - 1) * k[:, 0]; up = v[:, 2] > a[0, 2]; v = v.copy(); v[up] = bent(v[up], a, b, wide); return v, f


def aorta(W):
    v, f = halved(*halved(*finer(*G.mesh(B.ENTRY['FJ3427'])), 2., lambda x: x[:, 2] < 980), .8, lambda x: x[:, 2] < 965); a, _ = B.follow(v, f, (5.4, -124, 985), (0, 0, -1), step=1.); a = G.soften(a, 3); z = v[:, 2]; c = np.stack([np.interp(-z, -a[:, 2], a[:, k]) for k in range(3)], 1); c[:, 2] = z; o = v - c; far = np.linalg.norm(o, axis=1, keepdims=True)
    return np.where((z < HIDE['aorta'][0][-1])[:, None], c + o * np.maximum(1 - np.interp(z, *HIDE['aorta'])[:, None] / np.maximum(far, 1e-6), .3), v), f


def outward(v, f):
    n = np.zeros_like(v); w = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); [np.add.at(n, f[:, k], w) for k in range(3)]; return unit(n)


def pressed(v, f, near, where=lambda v: np.ones(len(v)), reach=5., turns=120, keep=.9, flat=0):
    """a wall that gives way smoothly and bulges where it is free, so that the vessel holds its volume (`keep` of it). near(points): how far each is too deep in something, and the way out;
    where: how readily each place moves (0 to 1; at 0 it stays); reach: how far a dent spreads, mm; flat: how often the dented wall itself is evened out at the end, so that an organ's folds go flat there and do not crumple"""
    x, w = v.copy(), where(v); e = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); count = np.bincount(e.ravel(), minlength=len(v))[:, None]; full = G.volume(v, f); k = np.nonzero(w)[0]
    S = np.exp(-((v[k, None] - v[None, k]) ** 2).sum(2) / 2 / reach ** 2); skin = (w[f].mean(1) * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2).sum()
    def round_about(y): m = np.zeros_like(y); np.add.at(m, e[:, 0], y[e[:, 1]]); np.add.at(m, e[:, 1], y[e[:, 0]]); return m / count
    def push():
        deep, way = near(x[k]); deep = deep.clip(0) * w[k]; bad = deep > 0
        if bad.any(): x[k] += (S[:, bad] @ (way[bad] * deep[bad, None])) / (S[:, bad].sum(1) + .25 * S[:, bad].sum(1).max())[:, None] * w[k, None]
    for turn in range(turns):
        last = turn >= turns - 15
        if not last: x = x + outward(x, f) * (w * np.clip((keep * full - G.volume(x, f)) / skin, 0, .15))[:, None]
        push()
        if not last: d = x - v; x = v + d + .5 * (round_about(d) - d) * w[:, None]      # the dent itself is evened out, not the vein, and only where it may move
    s = ease(np.linalg.norm(x - v, axis=1) / 3)[:, None]
    for _ in range(flat): x = x + .5 * (round_about(x) - x) * s; push()
    return x


def carried(p, v, x, reach=3.):
    """points moved by what the corners of a wall near them moved, v being where these were and x where they are now"""
    d, i = cKDTree(v).query(p, 12); w = np.exp(-(d / reach) ** 2 / 2) + 1e-9; return ((x - v)[i] * w[..., None]).sum(1) / w.sum(1)[:, None]


def beside(lines=(), fields=(), before=()):
    """too deep in vessels given as (points, half-widths, gap), in shapes given as (field, gap), or not in front of the vessels in `before`, with everything that lies behind them"""
    trees = [(p, r, gap, cKDTree(p)) for p, r, gap in lines]; flat = [(p, r, gap, cKDTree(p[:, ::2])) for p, r, gap in before]
    def near(x):
        deep, way = np.full(len(x), -9.), np.zeros_like(x)
        def more(a, g): m = a > deep; deep[m], way[m] = a[m], g[m]
        for p, r, gap, tree in trees: d, i = tree.query(x); more(r[i] + gap - d, unit(x - p[i]))
        for F, gap in fields: d, g = F(x, reach=16.); more(gap - d, g)
        for p, r, gap, tree in flat: d, i = tree.query(x[:, ::2]); R = r[i] + gap; more(np.where(d < 1.6 * R, x[:, 1] - p[i, 1] + R * np.sqrt((1 - (d / 1.6 / R) ** 2).clip(0)), -9.), np.tile((0., -1., 0.), (len(x), 1)))
        return deep, way
    return near


def veins(W, lines):
    """the left common iliac vein lay on and in the vertebrae: its back wall is brought forward, off the bone and in front of the median sacral artery, below the right common iliac artery; the veins it runs into come forward
    with it, less and less down to z 880, so that their walls still meet, and at the vena cava it stays where it was. The two external iliac veins give way a little beside the external iliac arteries, which had run
    through them (the left one in the place where the page shows it)"""
    ms = R.even(np.array(R.MIDLINE, float)); ms = ms[ms[:, 2] > 890]; hard = [(w.F, .3) for w in W.values() if w.kind in ('bone', 'cartilage') and w.hi[0] > -30 and w.lo[0] < 30 and w.hi[2] > 890 and w.lo[2] < 985]
    old = {sid: finer(*G.mesh(B.ENTRY[sid])) for sid in ('FJ3465', 'FJ3484', 'FJ3568', 'FJ3469', 'FJ3522', 'FJ3523', 'FJ3524')}; out = dict(old)
    beds = dict(FJ3465=(beside([(q, r, .3) for q, r in lines], hard + [(W['nerve-net:nerves-of-the-pelvis'].F, .25)], [(ms, np.full(len(ms), 1.), .85)]), (0, 1, 939, 953)), FJ3484=(beside([(*lines[0], .3)]), (806, 814, 832, 842)), FJ3568=(beside([(*lines[1], .3)]), (799, 808, 830, 840)))
    for sid, (near, (a, b, c, d)) in beds.items(): v, f = old[sid]; x = B.as_shown(sid, v); h = x[:, 2]; out[sid] = B.as_shown(sid, pressed(x, f, near, lambda x: ease((x[:, 2] - a) / (b - a)) * ease((d - x[:, 2]) / (d - c))), -1), f
    for sid in ('FJ3484', 'FJ3469', 'FJ3522', 'FJ3523', 'FJ3524'): v, f = out[sid]; out[sid] = v + carried(v, old['FJ3465'][0], out['FJ3465'][0]) * ease((v[:, 2:] - 880) / 23), f
    return out


def grooved(beds):
    """too deep in vessels (points, half-widths) that lie against an organ, which gives way to one side only, into itself, in a trough with sloping shoulders: beside() would push its wall out round a vessel whose
    middle lies inside it"""
    trees = [(p, r, u, cKDTree(p)) for p, r, u in beds]
    def near(x):
        deep, way = np.full(len(x), -9.), np.zeros_like(x)
        for p, r, u, tree in trees:
            i = tree.query(x)[1]; o = x - p[i]; h = (o * u[i]).sum(1); side = np.linalg.norm(o - h[:, None] * u[i], axis=1) / 1.6 / r[i]
            a = np.where((side < 1) & (h > -r[i] - 4), r[i] * np.sqrt((1 - side ** 2).clip(0)) - h, -9.); m = a > deep; deep[m], way[m] = a[m], u[i][m]
        return deep, way
    return near


def bed(line, F, gap, long=6.):
    """a stretch of a vessel with `gap` round it, and the way into the organ (F) it lies against, taken from that organ's wall and evened out over some `long` mm of it"""
    p, r = line; s = G.arc(p); return p, r + gap, unit(-(np.exp(-((s[:, None] - s[None]) / long) ** 2 / 2) @ F(p, reach=40.)[1]))


def colon(W, artery, vein):
    """the sigmoid colon, and its bands with it, pressed in from behind where the left external iliac artery and vein pass: they ran 7 mm deep in it (6 and 7 in the source)"""
    line = B.follow(*vein, (32, -80, 885), (.5, .3, -.8), 1.); beds = [bed((p[k], r[k]), W['FJ2567'].F, .15) for p, r in (artery, line) for k in [(p[:, 2] > 815) & (p[:, 2] < 890)]]; tree = cKDTree(np.vstack([b[0] for b in beds])); far = lambda x: tree.query(x)[0]
    v, f = halved(*finer(*G.mesh(B.ENTRY['FJ2567'])), 3., lambda x: far(x) < 28); x = pressed(v, f, grooved(beds), lambda x: ease((30 - far(x)) / 14), 5., keep=0, flat=30); out = dict(FJ2567=(x, f))
    for sid in ('FJ2568', 'FJ2569', 'FJ2570'):
        a, g = G.mesh(B.ENTRY[sid]); d = carried(a, v, x)
        if np.linalg.norm(d, axis=1).max() > .5: out[sid] = a + d, g
    return out


# the superior gluteal artery from its root to where it lies between the gluteal muscles, and the start of its lateral sacral branch, as arteries.py lays them (x, y, z, half-width)
GLUTEAL = dict(left=([(26.9, -71.1, 874.8, 1.7), (28.5, -67.5, 874.9, 3.3), (30.4, -63.9, 875.4, 3.2), (32.4, -60.5, 875.1, 3.2), (34.4, -57.5, 873.6, 3.1), (36.2, -54.8, 871.1, 3.1), (37.3, -52.8, 867.9, 3.1), (38.8, -50.6, 864.9, 3.0), (41.4, -48.8, 862.5, 3.0), (44.6, -48.4, 860.3, 3.0), (48.1, -49.5, 858.7, 3.0), (51.8, -50.9, 857.9, 2.9), (55.6, -51.8, 858.2, 2.9), (59.4, -51.5, 859.5, 2.8), (62.9, -50.2, 861.0, 2.6), (66.2, -48.6, 862.5, 2.3), (69.7, -47.2, 863.9, 2.1), (73.5, -46.5, 864.8, 2.0)],
                     [(29.4, -61.7, 874.7, 1.3), (27.8, -59.5, 873.5, 1.3), (26.0, -57.8, 871.9, 1.2), (24.5, -55.8, 870.3, 1.1), (23.6, -53.3, 869.0, 1.1), (23.2, -50.5, 868.0, 1.0), (23.2, -47.5, 867.3, 1.0), (23.3, -44.6, 866.6, 0.9)]),
               right=([(-30.8, -66.6, 871.8, 1.5), (-32.1, -63.2, 873.3, 3.3), (-33.3, -59.4, 874.0, 3.2), (-34.6, -55.7, 873.2, 3.2), (-35.9, -52.7, 871.0, 3.1), (-37.3, -50.7, 867.9, 3.1), (-39.6, -49.4, 864.8, 3.0), (-42.7, -48.9, 862.4, 3.0), (-46.0, -49.6, 860.3, 3.0), (-49.5, -50.6, 858.6, 3.0), (-53.3, -51.6, 858.0, 3.0), (-57.2, -51.7, 858.4, 2.9), (-61.0, -50.6, 859.1, 2.9), (-64.4, -48.9, 860.2, 2.7), (-67.7, -47.9, 862.2, 2.4), (-71.2, -47.0, 864.0, 2.2)],
                      [(-31.6, -57.5, 873.8, 1.3), (-28.7, -57.3, 873.9, 1.3), (-25.9, -56.3, 873.5, 1.2), (-23.5, -54.9, 872.4, 1.2), (-21.9, -53.1, 870.7, 1.1), (-21.1, -51.1, 868.6, 1.1), (-20.9, -48.7, 866.9, 1.0), (-21.1, -46.0, 865.6, 1.0)]))


def buttock(W):
    """where the superior gluteal artery leaves the pelvis, over the upper edge of piriformis: it had cut 2 to 4 mm into that edge, which is lowered as far; and the source's superior gluteal vein, which it (on the left)
    and its lateral sacral branch (on the right) had run through, is led aside by 2 to 3 mm"""
    out = {}
    for side, muscle, vein in (('left', 'FJ1428M', 'FJ3531'), ('right', 'FJ1428', 'FJ3616')):
        lines = [(q[:, :3], q[:, 3]) for l in GLUTEAL[side] for l in [np.array(l)] for s in [G.arc(l[:, :3])] for q in [np.stack([np.interp(np.arange(0, s[-1], .8), s, l[:, k]) for k in range(4)], 1)]]
        p, r = lines[0]; k = np.abs(p[:, 0]) > 46; away = cKDTree(p[k]); far = lambda x: away.query(x)[0]; v, f = halved(*finer(*G.mesh(B.ENTRY[muscle])), 2., lambda x: far(x) < 16)
        out[muscle] = pressed(v, f, grooved([bed((p[k], r[k]), W[muscle].F, .15, 4.)]), lambda x: ease((16 - far(x)) / 9), 4., keep=0, flat=10), f
        v, f = halved(*finer(*G.mesh(B.ENTRY[vein])), 1.2, lambda x: np.min([cKDTree(q).query(x)[0] for q, _ in lines], 0) < 14); F = B.field(v, f); by = [(q[k], r[k]) for q, r in lines for k in [F(q, reach=20.)[0] < r + 2] if k.sum() > 1]; round_ = cKDTree(np.vstack([q for q, _ in lines]))
        out[vein] = pressed(v, f, grooved([bed(l, F, .15, 3.) for l in by]), lambda x: ease((22 - round_.query(x)[0]) / 12), 6., keep=.97), f
    return out


def cut(v, f, p, t):
    """what a plane leaves of a closed shape on the side t points to, and the edge of the cut, run through as a ring round t"""
    s = (v - p) @ t; s = np.where(np.abs(s) < 1e-4, 1e-4, s); V, new, out, nxt = list(v), {}, [], {}
    def at(i, j):
        k = min(i, j), max(i, j)
        if k not in new: new[k] = len(V); V.append(v[i] + (v[j] - v[i]) * s[i] / (s[i] - s[j]))
        return new[k]
    for q in f.tolist():
        up = [s[i] > 0 for i in q]
        if all(up): out.append(q)
        elif any(up):
            k = next(k for k in range(3) if up[k] != up[k - 1] and up[k] != up[k - 2]); a, b, c = q[k:] + q[:k]; x, y = at(a, b), at(a, c)
            if up[k]: out.append([a, x, y]); nxt[x] = y
            else: out += [[x, b, c], [x, c, y]]; nxt[y] = x
    ring = [next(iter(nxt))]
    while nxt[ring[-1]] != ring[0]: ring.append(nxt[ring[-1]])
    assert len(ring) == len(nxt), 'the cut has more than one edge'; return np.array(V), np.array(out), np.array(ring)


# arteries of the source that lose their hold when the vessel they come from is laid anew, and how they are led on: side; the wall they rise from (a shape, or None: the external iliac artery of this piece); a point in
# their blunt end and the way out of it; how many mm of them give way; the way from the middle of that vessel to where they go on
ROOTS = dict(FJ3511=('left', None, (46.9, -111.6, 832.9), (-.2, -.6, .7), 16, [(57, -107.5, 834), (55, -111.3, 833.2), (52.2, -114.7, 833.2), (49, -118, 834.9), (46.2, -121.2, 838.2)]),
             FJ3604=('right', None, (-54, -113.9, 834.6), (.2, -.6, .5), 8, [(-55.7, -105.8, 834.5), (-55.1, -110, 834.4), (-54.2, -113.8, 835), (-53, -117.3, 836.8)]),
             FJ3529=('left', 'FJ2074', (49.8, -149.1, 812.9), (0, 0, 1), 4, [(49.5, -128, 808.6), (49.5, -133.5, 808.4), (49.5, -138, 808.4), (49.6, -142, 809.1), (49.7, -146, 810.8), (49.9, -149.4, 812.9)]),
             FJ3614=('right', 'FJ2143', (-50.3, -138.4, 809), (0, -1, .3), 5, [(-49.7, -128.2, 808.1), (-49.9, -133.5, 807.7), (-50.2, -137, 808), (-50.6, -139.6, 808.8)]))


def led_on(W, sid, lines):
    """an artery of the belly wall with a new first stretch, which rises out of the wall it comes from in a small collar"""
    side, wall, end, to, j, way = ROOTS[sid]; v, f = G.mesh(B.ENTRY[sid]); a, ra = B.follow(v, f, end, to); t = unit(a[j + 1] - a[j - 1]); V, F, ring = cut(v, f, a[j], t); trunk = T.Tube('', *lines[side], [(0., 60)], [(0., '')])
    p = R.even(np.vstack([way, a[j:j + 9:4]])); p = p[:G.nearest(p, a[j])[0] + 1]; r = np.full(len(p), ra[j:j + 4].mean())
    x = T.Tube(sid, p, r, [(0., 24)], [(0., sid)]); x.start = T.collar(x, (lambda q: W[wall].F(q, reach=16.)[:2]) if wall else lambda q: trunk.dist(q)[:2], .8 * r[0]); x.stop = x.L - 1.2, lambda S, last, frame: S.band(last, S.corners(V[ring], None), sid)
    n, g, *_ = T.build(x); return B.weld(np.vstack([V, n]), np.vstack([F, g + len(V)]), 1e-4)


def make():
    """all of them, on the source's own shapes"""
    W = B.shapes(source=True); lines = {s: R.trunk_line(W, s) for s in ('left', 'right')}; out = {}
    for sid, s in (('FJ2074', 'left'), ('FJ2143', 'right')): out[sid] = femoral(W, s); W[sid] = B.Shape(sid, *out[sid], 'artery', W[sid].name, W[sid].part)
    out['FJ3427'] = aorta(W); out.update({sid: led_on(W, sid, lines) for sid in ROOTS}); out.update(veins(W, list(lines.values())))
    v, f = out['FJ3484']; out.update(colon(W, lines['left'], (B.as_shown('FJ3484', v), f))); out.update(buttock(W)); return out


def save(out):
    d = {}
    for k, (v, f) in out.items(): used, f = np.unique(f, return_inverse=True); d[k + '|v'], d[k + '|f'] = (v[used] / 1000).astype(np.float32), f.reshape(-1, 3).astype(np.int32)      # (without the corners no face uses)
    np.savez_compressed(B.HERE + '/reshaped.npz', **d)


if __name__ == '__main__':
    out = make(); save(out)
    for k, (v, f) in out.items():
        o, g = G.mesh(B.ENTRY[k]); e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); n = np.unique(e, axis=0, return_counts=True)[1]; print(f"{k} {B.ENTRY[k]['name']:36s}{len(g):6d} -> {len(f):6d} triangles, volume {G.volume(o, g):8.0f} -> {G.volume(v, f):8.0f}, open edges {int((n != 2).sum())}, farthest from the source's wall {np.abs(B.field(o, g)(v[((v > B.LO) & (v < B.HI)).all(1)], reach=30.)[0]).max():.1f}")
