"""Where the arteries of the pelvis and buttock run, how wide they are, and how they are eased clear of what lies round them (mm, body frame, left side; the right
side takes the same way points mirrored and is then eased into its own surroundings). The letters in brackets name the source of a course or a width by its id in sources.json:

Courses: [G] gray; [II] sp-internal-iliac; [KEN] kendir, order of nerve, artery and vein in the obturator canal; [GAU] mc-course, medial circumflex femoral artery.
Widths and the order of the branches: [IIA] ii-meta, whole internal iliac; [PD] pd-cta, back division; [AD] ad-cta, front division; [SG] sg-cta, superior gluteal; [IG] ig-cta, inferior gluteal;
[OB] ob-cta, obturator; [IL] il-meta and il-cadaver, iliolumbar; [IP] ip-cta, internal pudendal; [MR] mr-cadaver and mr-review, middle rectal; [PR] pr-meta, prostatic; [SV] sv-dsa, where the
first bladder artery leaves; [MF] mc-origin and [DB] mc-deep, medial circumflex femoral; [MS] ms-cadaver, median sacral. Where no width is published, [law] murray gives what the cube of the
parent's width leaves over after the cubes of its other branches."""
import numpy as np
from scipy.interpolate import CubicSpline
import body as B
from body import G
import tree as T

A = lambda *p: np.array(p, float)
SIDES = ((4.9, 12), (3.0, 10), (1.75, 8), (0., 6))                    # number of sides by width
STIFF = dict(bone=500, cartilage=300, nerve=120, artery=100, duct=80, bladder=50, gland=50, rectum=20, colon=20, bowel=20, bowel2=20, vein=50, tendon=20, lymph=8, muscle=7)      # how hard each kind of neighbour pushes a vessel away
GAP = dict(bone=.4, nerve=.25, artery=.3, muscle=.05)                 # and the distance kept from it, mm (others .15)


def even(p, step=.5):
    """a smooth curve through close points, resampled evenly"""
    a = G.arc(p); f = CubicSpline(a, p); q = f(np.linspace(0, a[-1], max(4, int(a[-1] / .1)))); b = G.arc(q); n = max(6, int(np.ceil(b[-1] / step)) + 1); return np.stack([np.interp(np.linspace(0, b[-1], n), b, q[:, k]) for k in range(3)], 1)


def ease(p, r, times=3.3, least=9., far=1.5, hold=4):
    """opens every bend that is tighter than `times` the half-width of the vessel, or than `least` mm, as far as a shift of `far` mm allows"""
    q, n = p.copy(), len(p); most = 1 / np.maximum(times * r, least); w = np.hanning(13)[1:-1]; m = 2; fade = np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) / hold, 0, 1)
    for _ in range(150):
        k = np.zeros(n); d = (q[2 * m:] + q[:-2 * m]) / 2 - q[m:-m]; h = np.linalg.norm(q[2 * m:] - q[:-2 * m], axis=1) / 2; k[m:-m] = 2 * np.linalg.norm(d, axis=1) / np.maximum(h, 1e-6) ** 2; over = np.clip(k / most - 1, 0, 1)
        if over.max() < .03: break
        over = np.convolve(np.pad(over, 5, mode='edge'), w / w.max(), 'valid').clip(0, 1) * fade; step = np.zeros_like(q); step[m:-m] = d; q = q + .5 * over[:, None] * step; o = q - p; far0 = np.linalg.norm(o, axis=1, keepdims=True); q = p + o * np.minimum(1, far / np.maximum(far0, 1e-9))
    return q


class Net:
    """The vessels of one side (or the median sacral artery), and the body they run in."""
    def __init__(s, W, side): s.W, s.side, s.tubes, s.old, s.spec = W, side, {}, {}, []; s.wide = lambda d: next(n for a, n in SIDES if d >= a)

    def add(s, name, part, parent, at, way, d, into=(), stiff=None, cuts=(), k=None, give={}, gap={}, source=()): s.spec.append(dict(name=name, part=part, parent=parent, at=at, way=way, d=d, into=into, stiff=stiff, cuts=cuts, k=k, give=give, gap=gap, source=source))

    def near(s, r, sp, birth):
        """what presses on a line with the half-widths r: shapes of the body and the vessels laid before (not the parent near the fork)"""
        shapes = [w for w in s.W.values() if w.kind in STIFF and not any(x in w.name.lower() for x in sp['into'])]; mine = []
        for n, t in {**s.old, **s.tubes}.items():
            if n in sp['into'] or sp['name'] in s.line(t): continue                   # its own branches are laid after it and give way to it
            kin = n == sp['parent'] or (t.parent is not None and t.parent.name == sp['parent']) or (sp['parent'] and s.tubes[sp['parent']].parent is not None and s.tubes[sp['parent']].parent.name == n); mine.append((t, 4 + 2.2 * r[0] + (2 * t.r[0] if kin else 0) if kin else 0))
        def near(P):
            a = G.arc(P); out = []; lo, hi = P.min(0) - 6, P.max(0) + 6
            for w in shapes:
                if (w.lo > hi).any() or (w.hi < lo).any(): continue
                need = r + sp['gap'].get(w.kind, GAP.get(w.kind, .15)); i = np.nonzero(((P > w.lo - need.max()) & (P < w.hi + need.max())).all(1) & (a > birth))[0]
                if not len(i): continue
                sd, g = w.F(P[i], reach=16.); m = sd < need[i]
                if m.any(): out.append((i[m], (need[i] - sd)[m], g[m], np.full(m.sum(), float(sp['give'].get(w.kind, STIFF[w.kind])))))
            for t, free in mine:
                d, g, _ = t.dist(P); m = (d < r + GAP['artery']) & (a > max(free, birth))
                if m.any(): out.append((np.nonzero(m)[0], (r + GAP['artery'] - d)[m], g[m], np.full(m.sum(), 100.)))
            return tuple(np.concatenate(x) for x in zip(*out)) if out else (np.zeros(0, int), np.zeros(0), np.zeros((0, 3)), np.zeros(0))
        return near

    def clear(s, P, r, sp, birth, gap=.15):
        """the smoothed line once more out of every bone it still cuts, by a push that is itself smooth along the line"""
        bones = [w for w in s.W.values() if w.kind == 'bone' and not any(x in w.name.lower() for x in sp['into'])]; h = np.hanning(11)[1:-1]
        for _ in range(12):
            D = np.zeros_like(P); m = G.arc(P) > birth
            for w in bones:
                if (w.lo > P.max(0) + 4).any() or (w.hi < P.min(0) - 4).any(): continue
                d, g = w.F(P, reach=16.); deep = np.clip(r + gap - d, 0, None) * m; D += g * deep[:, None]
            if not D.any(): break
            P = P + np.stack([np.convolve(np.pad(D[:, k], 4, mode='edge'), h / h.max() * .45, 'valid') for k in range(3)], 1)
        return P

    def line(s, t): return [t.name] + (s.line(t.parent) if t.parent is not None else [])

    def lay(s, sp):
        if sp['parent'] is None: return s.root(sp)
        par = s.tubes[sp['parent']]; way = [A(*w) for w in sp['way']]; at = sp['at']() if callable(sp['at']) else sp['at'] if np.isscalar(sp['at']) else par.s[G.nearest(par.p, sp['at'])[0]]; c0, t0, R = par.at(at, par.p), T.unit(par.at(at, par.t)), par.at(at, par.R)
        d = T.unit(way[0] - c0); line = G.spline([c0, c0 + (d * .8 + t0 * .3 * (d @ t0 > 0)) * R * .9, *way], 1.); w = lambda n: np.interp(np.linspace(0, 1, n), [x for x, _ in sp['d']], [y / 2 for _, y in sp['d']]); r = w(len(line)); hold = [0, 1, 2, len(line) - 1]
        P = G.settle(line, sp["stiff"] or 2.8, s.near(r, sp, R * .8), hold=hold, turns=22); P = G.wire(len(P), 1.1 + .9 * r[0], [0, 1, len(P) - 1])[0](P * G.wire(len(P), 1., [0, 1, len(P) - 1])[1]); P = s.clear(P, w(len(P)), sp, R * .8); p = even(P); p = even(s.clear(ease(p, w(len(p))), w(len(p)), sp, R * .8)); a = G.arc(p); r = np.interp(a / a[-1], [x for x, _ in sp['d']], [y / 2 for _, y in sp['d']]); full = r.copy(); r = np.minimum(r, .5 * R + r * np.clip(a / (1.1 * R), 0, 1)); s.put(sp, p, r, full, par)

    def root(s, sp):
        """a branch of a vessel of the source: its first way point lies inside that one, 'at' gives how far it is held there"""
        way = [A(*w) for w in sp['way']]; line = G.spline(way, 1.); w = lambda n: np.interp(np.linspace(0, 1, n), [x for x, _ in sp['d']], [y / 2 for _, y in sp['d']]); r = w(len(line)); free = sp['at']; hold = [i for i, x in enumerate(G.arc(line)) if x < free] + [len(line) - 1]
        P = G.settle(line, sp['stiff'] or 2.8, s.near(r, sp, free), hold=hold, turns=22); P = G.wire(len(P), 1.1 + .9 * r[0], [0, 1, len(P) - 1])[0](P * G.wire(len(P), 1., [0, 1, len(P) - 1])[1]); P = s.clear(P, w(len(P)), sp, free); p = even(P); p = even(s.clear(ease(p, w(len(p))), w(len(p)), sp, free)); a = G.arc(p); r = np.interp(a / a[-1], [x for x, _ in sp['d']], [y / 2 for _, y in sp['d']]); s.put(sp, p, r, r, None)
        def wall(q): d, g = zip(*(s.W[k].F(q, reach=16.) for k in sp['source'])); d, g = np.array(d), np.array(g); i = d.argmin(0); j = np.arange(len(q)); return d[i, j], g[i, j]
        t = s.tubes[sp['name']]; t.start = T.collar(t, wall, .9 * r[0] + .3)

    def put(s, sp, p, r, full, par):
        a = G.arc(p); n = [s.wide(2 * x) for x in full]; n = np.minimum.accumulate(n); sides = [(0., int(n[0]))] + [(float(a[i]), int(n[i])) for i in range(1, len(n)) if n[i] != n[i - 1]]; cuts = [(0., sp['part'])] + [(float(q(p, a) if callable(q) else q), x) for q, x in sp['cuts']]
        s.tubes[sp['name']] = T.Tube(sp['name'], p, r, sides, cuts, par, sp['k'] or 1.1 * full[0] + .35)

    def run(s, turns=2):
        for turn in range(turns):
            s.old = dict(s.tubes); s.tubes = {}
            for sp in s.spec: sp['lay'](sp) if 'lay' in sp else s.lay(sp)
            s.old = {}
        return s


def B_on(W, key, q, off):
    """the place on the wall of an organ nearest to q, `off` mm outside it"""
    for _ in range(4): d, g = W[key].F(q[None]); q = q - g[0] * (d[0] - off)
    return q


GROIN = dict(left=(851, [(58.4, -99.2, 841), (57.5, -105.6, 835.6), (56.2, -111.7, 830.2), (54, -116.9, 825.6), (51.8, -120.8, 821.6), (50.4, -123.9, 816.8), (49.6, -126.2, 811.8)]),
             right=(845, [(-56.4, -97.6, 840), (-55.7, -103.6, 836.5), (-55.1, -109.7, 831.7), (-54.3, -115, 826.5), (-52.5, -120.2, 821.8), (-50.9, -123.8, 817), (-50, -126.5, 812)]))


def trunk_line(W, side):
    """common and external iliac artery, on the source's own centre line and width as far as the groin, and the femoral artery below it. At the top the left one takes in the last 15 mm of the aorta,
    whose own line and width it has there, and the right one branches off it, so that the fork of the aorta is one flowing surface. The source's external iliac artery ends blind in front of the
    femoral artery, and the blind top of the femoral artery lies in the vein. From the height GROIN gives to z 806 the line is laid anew, between psoas and hip bone on the outer side and the vein on
    the inner one, close enough to the old top of the femoral artery to hide the start of the deep femoral artery; the source's femoral artery is bent to it (mends.py)"""
    L = side == 'left'; m = 1 if L else -1; C, E, F = [G.mesh(B.ENTRY[i]) for i in (('FJ3464', 'FJ3466', 'FJ2074') if L else ('FJ3565', 'FJ3567', 'FJ2143'))]; leave, way = GROIN[side]
    c, rc = B.follow(*C, (5.4, -125.4, 961.5) if L else (5.1, -125.3, 961.3), (.3, .3, -1) if L else (-.5, .2, -.9)); e, re = B.follow(*E, (32.6, -94.4, 903.7) if L else (-34.8, -106.6, 905.4), (.4, .4, -.8) if L else (-.4, .5, -.7)); f, rf = B.follow(*F, (m * 49.9, -131.6, 780), (0, .1, 1))
    i, j, k = G.nearest(c, (30, -97, 908.8) if L else (-31.2, -110.3, 910.3))[0], int(np.abs(e[:, 2] - leave).argmin()), int(np.abs(f[:, 2] - 806).argmin()); every = lambda x, a, b: x[np.arange(a, b, -4 if b < a else 4)]; low = int(np.nonzero(c[:, 2] < 951)[0][0])
    top = [(5.35, -124.3, 974), (5.36, -124.3, 970), (5.38, -124.25, 966), (5.42, -124.18, 962), (5.45, -124.08, 958.5)] if L else [(5.5, -123.95, 957.5)]; rtop = [7, 6.89, 6.8, 6.71, 6.55] if L else [4.9]
    way = A(*way); a = G.arc(np.vstack([e[j], way, f[k]])); x = np.clip((a[1:-1] / a[-1] - .25) / .65, 0, 1); x = x * x * (3 - 2 * x); r0, r1 = re[j - 4:j + 1].mean(), rf[k - 6:k + 1].mean()
    p = np.vstack([top, every(c, low, i), every(e, 3, j), way, every(f, k, 0)]); r = np.concatenate([rtop, every(rc, low, i), every(re, 3, j), r0 + (r1 - r0) * x, every(rf, k, 0)]); a = G.arc(p); q = even(p); s = G.arc(q); r = np.interp(s, a * s[-1] / a[-1], r); w = np.hanning(19)[1:-1]
    q, r = G.soften(q, 2), np.convolve(np.pad(r, 8, mode='edge'), w / w.sum(), 'valid'); f, w = G.wire(len(q), 8, np.nonzero((q[:, 2] > 948) | (q[:, 2] < 812))[0]); even_out = lambda y: f(y * w); q = even_out(q) + even_out(q - even_out(q))      # (the source's line is a chain of straight pieces, which show as ripples on a finer skin: evened out, by up to .15 mm)
    return Net(W, side).clear(q, r, dict(into=()), s[np.nonzero(q[:, 2] < 846)[0][0]]), r      # (the source's own external iliac artery lies up to 1.6 mm deep in the hip bone below z 846)


def side_net(W, side):
    """all arteries of one side"""
    L = side == 'left'; N = Net(W, side); I, GL, OB, IP, PV = (f'{side}-{x}' for x in ('iliac-arteries', 'gluteal-arteries', 'obturator-artery', 'internal-pudendal-artery', 'pelvic-arteries'))
    M = (lambda *w: [A(*p) for p in w]) if L else (lambda *w: [G.mirror(A(*p)) for p in w]); P = lambda *p: M(p)[0]
    def first(sp):
        """where the trunk meets vessels of the source, its skin flows into their walls: round the end of the aorta, and over the blind upper end of the femoral artery. It passes through
        the wall of the aorta at z 962, just above the fork, and through that of the femoral artery at 821, and ends hidden inside"""
        import mends      # (it needs this file itself)
        q, r = trunk_line(W, side); q, r = q[q[:, 2] > 812], r[q[:, 2] > 812]; r = r - .7 * np.interp(q[:, 2], (959, 961.4), (0, 1)); N.put(sp, q, r, r, None)
        t = N.tubes['external']; t.dense = 1.6; at = lambda z: float(np.interp(-z, -t.p[:, 2], t.s))      # (closer rings, to follow the source's own bends and widths)
        def wall(sid, near, off, reach, like=None):
            """the wall of a vessel of the source, `off` mm (by height) farther out; like: the same wall as it was before it was drawn in to hide under mine, which mine goes on from"""
            def F(p):
                m = near(p[:, 2]); d, g = np.full(len(p), 99.), np.zeros_like(p); h = t.at(t.dist(p)[2], t.p)[:, 2]
                if m.any(): d[m], g[m] = W[sid].F(p[m], reach=16.)
                raw = d
                if like and m.any(): d = d.copy(); d[m], g[m] = like(p[m], reach=16.)
                return d - np.interp(h, *off), g, np.full(len(p), reach), raw
            return F
        whole = B.field(*mends.finer(*G.mesh(B.ENTRY['FJ3427']))) if L else None
        aorta = wall('FJ3427', lambda z: z > 950, ((950, 955, 959, 961), (-2.2, -.6, -.1, -.04)), .3, whole); groin = wall('FJ2074' if L else 'FJ2143', lambda z: z < 832, ((823, 824, 826), (.2, .4, .4)), .3)
        t.guests = [aorta, groin] if L else [groin]; t.stop = T.lip(t, lambda p: W['FJ2074' if L else 'FJ2143'].F(p, reach=16.), at(823), end=True, over=.5, up=1.4, sunk=.9)
        if L: t.start = T.lip(t, lambda p: whole(p, reach=16.), at(961), over=.5, up=1.4, sunk=.9)
    N.spec.append(dict(name='external', part=I, parent=None, cuts=(), k=None, lay=first)); add = N.add
    # internal iliac artery 6.9 wide, about 40 long [IIA]; it divides near the upper edge of the greater sciatic opening [II]; front division 5.8 [AD]; inferior gluteal 4.7, 38 beyond the division, about 69 long [IG]
    top = [(28.4, -93.5, 897.5), (27, -89.5, 889.5), (26.2, -84, 883.5), (25.9, -77, 878.5), (26.3, -70.5, 875)] if L else [(-30.5, -104.5, 899), (-29.5, -97, 890.5), (-30, -88.5, 884), (-31, -80, 879.3), (-32, -72.5, 875.5), (-32.8, -66.5, 872.3)]; fork = A(*top[-1])
    down = [(30.5, -67.8, 870.5), (34.8, -65.3, 866.5), (38.3, -63.2, 861.5), (39.7, -61, 856), (39.3, -57.8, 850.5)] if L else [(-33.4, -62, 867), (-35.2, -58.8, 861), (-38, -57.4, 855), (-39.4, -56.3, 849.8)]
    add('internal', I, 'external', A(30, -97, 908.5) if L else A(-32.5, -109, 907.8), [A(*p) for p in top + down] + M((38.3, -54.3, 845.5), (36.6, -50.4, 840.5), (33.6, -44.5, 836.3), (33.8, -37.5, 833.7), (36, -32, 832.5), (39.5, -27.8, 831), *(((43.3, -25.2, 828), (47.2, -24.2, 824.5), (51.3, -23.3, 820.4), (55.4, -22, 816.2), (58.2, -20.5, 811.4), (59.6, -19.6, 805)) if L else ((43.5, -24.8, 827.5), (47.8, -22.3, 820.5), (52, -20.4, 811.5), (57, -19.4, 801))), (60.4, -19.9, 797), (61.8, -20.7, 789), (66.2, -24.6, 777), (68.8, -28.8, 766), (69.3, -33.5, 755)),
        [(0, 6.9), (.2, 6.9), (.27, 5.8), (.42, 4.75), (.60, 4.2), (.72, 2.9), (.85, 1.9), (1, 1.1)], cuts=[(lambda p, a: a[G.nearest(p, fork)[0]] + (47 if L else 45), GL)], k=2.6)
    at = lambda mm: lambda: N.tubes['internal'].s[G.nearest(N.tubes['internal'].p, fork)[0]] + mm      # a place so many mm beyond the division
    key = lambda l, r: l if L else r; GM = key('FJ1418M', 'FJ1418'); on = lambda key, q, off=.2: B_on(W, key, P(*q), off)      # the nearest place on the wall of an organ (or, with a negative distance, under it)
    # back division 6.7, 7 to 14 mm further the iliolumbar and lateral sacral arteries, then superior gluteal 6.2 [PD]: between lumbosacral trunk and first sacral nerve, out above piriformis [G]; about 50 on it divides [SG];
    # its deep branch goes on between gluteus medius and minimus, the lower division towards the greater trochanter, the upper one along the upper edge of minimus [G]
    add('posterior', I, 'internal', at(0), ([A(28.8, -66, 875.8), A(31.8, -61.7, 876), A(34.2, -58.2, 875), A(36.2, -55.6, 872.6), A(38.2, -53.3, 869.2), A(40.2, -51, 866.2), A(42.3, -48.4, 864), A(44.8, -47, 861.8), A(48, -48.2, 859.8), A(52.5, -50.8, 858)] if L else [A(-32.8, -63.6, 875.2), A(-33.5, -60.3, 876.2), A(-34.6, -57, 875.2), A(-36.1, -54.4, 872.5), A(-38.2, -52.4, 869.1), A(-40.3, -50.4, 866.2), A(-42.8, -49, 863.2), A(-47.5, -50.2, 859.8), A(-52.5, -51.6, 858.2)]) + M((57, -51.8, 858), (61, -50.4, 860.6), (65, -47.8, 863.4), (69.4, -46.2, 865), (74, -46.4, 865.3), (79, -47.1, 864.6), (84.4, -47.4, 862.8), (91, -47.8, 860), (99, -48.3, 855.5), (107, -49.8, 850.5), (115, -52.3, 845), (122, -55.5, 838.5), (127, -58.5, 832)),
        [(0, 6.66), (.09, 6.4), (.12, 6.2), (.38, 5.8), (.46, 4.4), (.62, 3.2), (.8, 2.2), (1, 1.1)], cuts=[(24.5, GL)], k=2.8, give=dict(vein=8, muscle=20) if L else dict(muscle=20))
    add('superficial', GL, 'posterior', P(66, -46.4, 864.2), M((68.2, -41.5, 864.8), (68.6, -35, 866.6), (68, -29, 869), (67.2, -23, 872), (67.5, -15.5, 872.5), (66.9, -9.5, 877), (67.3, -5.5, 882.5), (69.5, -6, 888.5), (73.5, -8, 893.5), (78.5, -11, 897)), [(0, 4.2), (.45, 3.6), (.55, 2.6), (1, 1)], into=('gluteus maximus',))
    add('superficial outer', GL, 'superficial', P(68.2, -30.5, 868.5), M((71, -26, 868), (75, -21.8, 868.8), (80, -18.2, 870.4), (85.5, -15.4, 869.6), (90.5, -13.4, 866)) + [on(GM, (94.5, -11, 860), -.8)], [(0, 2.4), (1, .9)], into=('gluteus maximus',))
    add('superficial lower', GL, 'superficial', P(67.4, -17.5, 872.3), M((66.2, -12.4, 869.4), (65.9, -9.4, 863.6), (64.4, -7.8, 857), (61.2, -6.7, 850.4), (56.6, -5.3, 844.8), (50.8, -3.6, 841)), [(0, 2.7), (1, 1)], into=('gluteus maximus',))
    add('deep upper', GL, 'posterior', P(70, -46.4, 864.8), M((71.9, -47.7, 868.6), (74.2, -48, 872.6), (77.2, -47.6, 876.8), (81, -47.3, 882), (85.6, -48, 888), (91, -50.2, 894.5), (98.5, -55, 903), (107, -62, 911), (116, -71, 914.5), (123.5, -81.5, 913)), [(0, 3.1), (1, 1.1)])
    # branches of the inferior gluteal artery to gluteus maximus, and the one towards the coccyx [G]
    add('lower outer', GL, 'internal', P(57.2, -21, 813.4) if L else P(52.5, -20.6, 811.5), (M((60, -17.6, 815.8), (62, -15, 821)) if L else M((56.4, -17.4, 814.6), (58.8, -14.8, 820.6))) + M((65.6, -13, 826), (71, -11.6, 830)) + [on(GM, (75.5, -8.5, 837.5), -.8)], [(0, 3), (1, 1)], into=('gluteus maximus',))
    add('lower inner', GL, 'internal', P(58.5, -19.2, 796), M((62.9, -15.6, 791.6), (68, -14.2, 785), (71.9, -15, 775.4), (73, -17.5, 765)), [(0, 2.6), (1, 1)], into=('gluteus maximus',))
    add('coccygeal', GL, 'internal', P(44.5, -23.5, 821), M((40.5, -19, 816.5), *(((36.8, -13.2, 812.2), (32.4, -9.8, 808.9), (26, -9.4, 806.3)) if L else ((36.4, -14.4, 812.6), (31.4, -12.4, 808.8), (25.2, -9.8, 806.4))), (18.6, -7.8, 805.6)), [(0, 1.7), (1, .8)], into=('gluteus maximus',))
    # internal pudendal artery 2.4 at its start, 1.9 past the rectal branch, 1.5 at its last fork [IP]: over the ischial spine, back in, along obturator internus with its nerve [G]; it ends where the source's own (hidden) artery to the penis takes over
    add('pudendal', IP, 'internal', at(42 if L else 33.5), M(*(((38.8, -52.8, 838.3), (37.9, -49.8, 834.6), (36.2, -45.6, 831.7)) if L else ((39.4, -54.6, 842.2), (39.2, -51.8, 837.6), (38, -48, 834), (36.4, -44.4, 831.4))), (35, -41, 829.6), (35.2, -36.5, 828.3), (37, -32, 827.6), (39.5, -28.3, 826.8), (41.8, -25.7, 823), (43.9, -25.2, 817.5), (45.3, -26.9, 811.5), (45.7, -31, 805.8), (43.9, -37.5, 801), (41.3, -44, 797), (38.7, -51, 791.5), (36.2, -57.5, 784.5), (31.8, -63, 777), (27.5, -66.2, 771), (23.8, -69.3, 769.6)), [(0, 2.5), (.585, 2.3), (.625, 1.9), (.94, 1.5), (1, 1.1)])
    SPH, PUB = key('FJ2543', 'FJ2548'), key('FJ1458M', 'FJ2551'); floor = ('puborectalis', 'pubococcygeus', 'iliococcygeus', 'sphincter')
    add('rectal lower', IP, 'pudendal', P(43.2, -41, 799), M((40.6, -44, 794.5), (36.2, -46, 788), (30.4, -44.8, 779.8), (25.2, -41.4, 772), (21.2, -37.7, 766.2), (16.8, -34.9, 762.6)) + [on(SPH, (11.6, -32.8, 760.7), -.9)], [(0, 1.5), (1, .8)], into=floor)
    add('rectal lower front', IP, 'rectal lower', P(31, -45, 780.6), M((27.6, -48.6, 775.4), (24.4, -52.2, 770.6), (20.2, -53.8, 767)) + [on(PUB, (14.8, -52.4, 766), -.7)], [(0, 1.1), (1, .8)], into=floor)
    add('rectal lower back', IP, 'rectal lower', P(25.4, -41.6, 772.4), M((24, -37.2, 768), (21.2, -32.4, 764.6), (16.8, -28.9, 762.4)) + [on(SPH, (11.8, -28.4, 761.6), -.9)], [(0, 1), (1, .8)], into=floor)
    add('perineal', IP, 'pudendal', P(36.2, -57.5, 784.5), (M((34, -59.5, 778.5), (30.5, -63, 771.5)) if L else M((35.4, -56.9, 778.6), (32.6, -60.6, 771.2))) + M((26.5, -67.7, 765.5), (22.6, -72.9, 762), (18.4, -77.9, 759.8), (13.8, -82, 758.8)) + [on('FJ3133', (8.8, -84.6, 758.9), -.3)], [(0, 1.3), (1, .8)], into=('corpus spongiosum',))
    # obturator artery 3.5, 19 beyond the division; front branch 2.5, back branch 2.2 at about 98 [OB]; under its nerve in the canal [KEN]
    add('obturator', OB, 'internal', at(19.2), ([A(42.7, -63.6, 859.3), A(46.6, -64.4, 854.8), A(49.5, -66.5, 849)] if L else [A(-41.5, -58.2, 854.7), A(-45.6, -60.3, 851.8), A(-49.3, -64, 848.2)]) + M((50.7, -69.8, 842.5), (50.4, -74.6, 836.5), (48.2, -78.7, 830.7), (46.6, -81.2, 825.5), (44.9, -83.3, 821.6), (42.9, -85.8, 818.6), (41, -88.7, 815.8), (40.3, -91.6, 812.8), (40.9, -93.9, 810.1), (42.7, -95, 807.7), (43.7, -95.2, 804.8), (43.3, -95.2, 801.9), (41.4, -95.7, 799.2), (39, -96.7, 796.9), (36, -96.9, 794), (33.2, -94, 789.8), (31, -88.7, 784.4)), [(0, 3.5), (.8, 3.05), (.86, 2.65), (.91, 2.4), (1, 1.1)])
    add('obturator back', OB, 'obturator', P(38.2, -96.9, 795.8), M((38.6, -93.8, 793), (40.4, -89.6, 791), (42.8, -85.2, 789.8), (45, -80.6, 788.4), (48, -76.8, 785.8), (52.4, -74.8, 782.6), (57.4, -75, 779.8)), [(0, 2.2), (1, .9)])
    # umbilical artery [law], first branch, 7 beyond the division [AD, SV]: forward and down beside the bladder, giving the upper bladder arteries [II]
    dome = key('FJ3149', 'FJ3149')
    add('umbilical', PV, 'internal', at(7.2 if L else 10), ([A(35.2, -66.8, 870.6), A(39.3, -66.3, 868.4), A(43, -66.4, 864), A(44.8, -67.3, 857.5)] if L else [A(-37.4, -60.8, 863.2), A(-41.8, -61.2, 860.3), A(-45, -63, 855.8), A(-46, -66.6, 851)]) + M((45, -71.2, 847), (43.3, -77, 837), (38.8, -83, 829.3), (32.5, -88, 823.5), (26.5, -92, 822.5), (20, -95.5, 825.5)) + [on(dome, (12, -98.5, 830))], [(0, 2.8), (.45, 2.5), (.6, 1.9), (1, .9)])
    add('bladder upper back', PV, 'umbilical', P(44.2, -75, 840.5), M((40.6, -75.2, 836), (37.2, -72.9, 833.2), (33.5, -70.4, 830.9), (29.4, -68.8, 828.4)) + [on(dome, (25, -68.2, 824))] if L else M((40, -75.9, 834.6), (34.6, -76.2, 830)) + [on(dome, (27.6, -76.6, 827.4), .8), on(dome, (19, -77.2, 829), .65), on(dome, (10, -78.5, 830))], [(0, 1.7), (1, .8)])
    add('bladder upper front', PV, 'umbilical', P(36, -85.5, 826.5), M((32.4, -92.3, 822), (28, -99.3, 819.2), (22.6, -104.6, 818.6), (16.4, -107.2, 820.6)) + [on(dome, (10, -107, 824))], [(0, 1.6), (1, .8)])
    # lower bladder artery from the front division [law, PR]; middle rectal artery 1.7, into the side of the rectum about 60 above its end [MR]
    add('bladder lower', PV, 'internal', at(31 if L else 25.5), M((39, -61.2, 848), (38.4, -61.3, 843.5), (37.7, -60.7, 838.5), (36, -61.3, 830), (33.3, -64.3, 821)) + [on(dome, (32, -67.5, 812), 1.3), on(dome, (30, -72, 803.5), 1.1)] + M((23.3, -77.6, 796)) + [on('FJ3139', (18, -82, 788))], [(0, 2), (.6, 1.6), (1, .9)])
    add('bladder base', PV, 'bladder lower', P(32, -66.5, 814.5), [on(dome, (32, -72, 809), .9), on(dome, (28.5, -79.5, 803), .6), on(dome, (21, -88, 799))], [(0, 1.3), (1, .8)])
    add('rectal middle', PV, 'internal', at(36 if L else 30.5), M((36.8, -57.5, 843), (34.9, -56, 838), (32.8, -52.5, 832), (31, -48.8, 826), (28.8, -45.2, 819)) + [on('FJ2571', (25, -41.5, 812))], [(0, 1.7), (1, .9)])
    # iliolumbar artery 3.25 [PD]: up in front of the lumbosacral trunk (there is no room behind it) and of the obturator nerve [IL], behind the external iliac vessels; behind the inner edge of psoas one branch goes up, one into the iliac fossa [G]
    add('iliolumbar', PV, 'posterior', 14.5 if L else 14, ([A(33.7, -58.8, 878.6), A(33.4, -62.3, 882.8)] if L else [A(-35.7, -55, 876.4), A(-35.1, -58.8, 880.4)]) + M((35.3, -68, 888.3), (38.6, -71.6, 893.2), (42.6, -73.6, 897.6), (46.8, -73.2, 901.6), (50, -70, 905.4), (52.4, -66, 909), (56.4, -62.6, 912.4), (62.4, -60.6, 915), (70, -61.8, 916.5), (78, -65.8, 917), (85, -70.5, 917.5)), [(0, 3.25), (.13, 3.1), (.2, 2.6), (.55, 2), (1, .9)], into=('iliacus',))
    add('lumbar', PV, 'iliolumbar', P(51.4, -67.8, 907.4), M((53, -64.6, 912.6), (52.6, -63, 919), (50.2, -62.4, 927), (47, -62.8, 937)), [(0, 2), (1, .8)])
    # lateral sacral artery 2.7 [PD]: inward in front of the first sacral nerve, then down on the inner side of the openings, with a branch into each [G]
    add('lateral sacral', PV, 'posterior', 8 if L else 10.5, [A(*q) for q in ([(29, -61.4, 874.8), (26.7, -59.4, 872.8), (24.8, -56, 870.7), (23.8, -51.6, 868.9), (23.5, -46.8, 867.4), (23.4, -42, 865.8), (23.5, -36.3, 862.8), (22.8, -30, 859.3), (20.3, -25, 856.3), (16.6, -21.8, 852.3), (13.2, -18.6, 848), (11.8, -15.5, 843.5), (11.4, -13.4, 838.5), (11.4, -12.4, 831.5)] if L else
        [(-31, -58.8, 872.8), (-28.2, -58.7, 872.8), (-25.6, -57.8, 872.3), (-23.5, -55.9, 871.3), (-22.1, -53, 869.9), (-21.6, -49.4, 868.3), (-21.7, -45.2, 866.6), (-21.8, -41, 865), (-21.3, -34.5, 862), (-20.3, -28.7, 858), (-18.6, -23.5, 853), (-15.5, -18.8, 849), (-13.4, -15.9, 844), (-13.2, -14.4, 839), (-13.6, -13.4, 833), (-13.2, -13.3, 827), (-11.8, -13, 820.5), (-9.6, -12.7, 815)])], [(0, 2.68), (.12, 2.4), (.3, 1.8), (1, .9)])
    add('sacral 1', PV, 'lateral sacral', A(23.7, -48.4, 868) if L else A(-22.4, -55, 872), [A(*q) for q in ([(24.3, -45.8, 871), (24.1, -45, 875), (23.4, -44.4, 879), (22.4, -43.6, 882.5)] if L else [(-20.6, -53.4, 875), (-19.5, -51, 878.2), (-18.6, -48.4, 880.6), (-17.6, -45.5, 882.3)])], [(0, 1.6), (1, .8)])
    add('sacral 2', PV, 'lateral sacral', A(23.2, -32.5, 860.8) if L else A(-21.4, -36, 862.8), [A(*q) for q in ([(22.7, -28.5, 862.8), (21.8, -26.5, 865.3), (20.4, -25.3, 868.3)] if L else [(-20.6, -33.2, 865.3), (-20.3, -29.5, 867.6), (-20.1, -26, 869.4)])], [(0, 1.1), (1, .8)])
    add('sacral 3', PV, 'lateral sacral', A(17, -22, 852.8) if L else A(-18.9, -24.4, 853.8), [A(*q) for q in ([(17.2, -18.8, 853.6), (17.1, -15, 855.2)] if L else [(-17.9, -20.2, 854.6), (-16.9, -15.5, 855.8)])], [(0, 1), (1, .8)])
    add('sacral 4', PV, 'lateral sacral', A(11.4, -14, 840.3) if L else A(-12.8, -14.6, 840.2), [A(*q) for q in ([(12.5, -12, 841.4), (13.4, -9.6, 841.8)] if L else [(-13.4, -12.4, 841.4), (-13.9, -9.8, 842.2)])], [(0, .9), (1, .8)])
    return N


def join(left, right):
    """the right common iliac artery becomes a branch of the vessel that is the end of the aorta and the left common iliac artery; the fork itself belongs to the aorta, as in the source, and each iliac artery begins just below it"""
    a, b = left.tubes['external'], right.tubes['external']; i = G.nearest(a.p, b.p[0])[0]; b.p[0] = a.p[i]; b.parent, b.k = a, 5.; a.kids.append(b); a.parts = [(0., 'aorta'), (float(a.s[i]) + 12.8, a.parts[0][1])]; return a


def posts(*nets):
    """the small branches that belong to another part than the vessel they leave, taken off its skin: each stands in that wall by itself (tree.collar), so that the page, which thins every part to a share of its own
    thickness, thins such a branch in one piece from its root on. Returns them with the reach of the flare at the root, held small enough for the vessel it stands on"""
    out = []
    for t in [t for N in nets for t in N.tubes.values() if t.parent is not None and t.name != 'external']:
        at = t.parent.dist(t.p[:1])[2][0]
        if t.parent.part_at(at) != t.part_at(0): t.parent.kids.remove(t); r = t.at(1.2 * t.parent.at(at, t.parent.r), t.r); out.append((t, float(min(1.1 * r + .35, max(.6, (.85 * t.parent.at(at, t.parent.r) - r) / .52)))))
    return out


def circumflex(W, side):
    """medial circumflex femoral artery, from the back of the deep femoral artery [MF]: round the outer edge of pectineus, between it and iliopsoas, then between obturator externus and
    adductor brevis [G]; the deep branch goes on behind the tendon of obturator externus and in front of the gemelli to the back of the femur's neck [GAU], the superficial one between
    quadratus femoris and adductor magnus [G]. Deep branch 1.7 wide [DB], trunk [law]"""
    L = side == 'left'; N = Net(W, side); FE = f'{side}-femoral-artery'; M = lambda *w: [A(*p) if L else A(-p[0], p[1], p[2]) for p in w]; deep = 'FJ2094' if L else 'FJ2203'; own = ('perforating arteries',)
    N.add('medial circumflex', FE, None, 5., M((72.6, -129.2, 778.9), (72.6, -125.6, 779), (73.6, -121.4, 778.9), (76.4, -116.6, 778.4), (79.8, -112, 777.7), (81.8, -106.6, 776.9), (79.6, -100.8, 776), (75, -93.5, 774.6), (73, -85.5, 772.6), (74.2, -77, 769.6), (78.4, -70, 768), (83, -64.2, 768.4), (88, -58.5, 770.8), (93.5, -54.6, 775), (98.5, -53.3, 780.5), (102, -54, 786.5), (104.2, -56.9, 792), (104.8, -60.6, 796.8), (104, -63, 801)),
        [(0, 2.4), (.5, 2.2), (.58, 1.75), (1, .9)], into=own, source=(deep,))
    N.add('superficial circumflex', FE, 'medial circumflex', M((79.5, -68.5, 768))[0], M((80.6, -65.3, 761.5), (81.8, -61.5, 752.5), (83.2, -55.5, 744.5), (85, -49, 740.5), (87.3, -43.8, 739)), [(0, 1.6), (1, .8)])
    return N


MIDLINE = [(5.4, -121.6, 972), (5.4, -118.4, 969.2), (5.6, -115.9, 964.6), (5.8, -113.3, 958.8), (5.5, -110.2, 952.6), (4.6, -107, 947), (3.6, -104.7, 942.4), (2.7, -103.5, 938.4), (1.9, -102.4, 935), (1.2, -100.3, 930.8), (.5, -98.1, 926.6), (0, -97.1, 922.6), (-.3, -96.6, 918), (-.5, -95.5, 912.5), (-.6, -94, 907),
           (-.5, -92.4, 900), (-.1, -85.8, 894), (.4, -77, 889.3), (.8, -67, 884.8), (1, -57.5, 880.4), (.8, -47.5, 875.4), (.2, -36.7, 870.4), (-.6, -27.8, 863.5), (-1.1, -20.9, 855.8), (-1.1, -16.6, 848.5), (-.6, -13.7, 841), (.2, -12.9, 833), (.7, -12.4, 827), (.8, -12.6, 820), (.4, -13.4, 814), (-.2, -13.8, 808), (-.6, -14.4, 802), (-.9, -16.3, 796), (-1, -19, 791), (-.8, -21, 787.5)]


def median(W):
    """median sacral artery, from the back of the aorta just above its fork, behind the left common iliac vein and down the midline to the coccyx [G]; 2 wide [MS]"""
    N = Net(W, 'left')
    N.add('median sacral', 'small-aorta-branches', None, 9., MIDLINE,
        [(0, 2.1), (.27, 1.99), (.9, 1), (1, .8)], into=('descending aorta', 'rectum'), source=('FJ3427', 'end of the aorta'), give=dict(vein=25, nerve=8), gap=dict(bone=.1))      # (mends.py brings that vein forward, off the vertebrae, to make room for it; the source's rectum lies on the lower sacrum and does not count here: the one of models/body/belly, which the page shows, leaves 2.5 to 4.5 mm)
    return N
