"""Where the arteries and veins of the small bowel run: a plan drawn on the unfolded mesentery (u along the bowel, h from the bowel towards the root, both in mm), laid into the body."""
from body import *
from net import Net, arc, unit
from scipy.ndimage import gaussian_filter1d


class Sheet:
    """the source's mesentery as a smooth surface: at(u, h) is the point h mm away from the bowel's border at the place u"""
    def __init__(s, g):
        s.g = g; s.U, s.K = g.shape[:2]; s.D = gaussian_filter1d(np.linalg.norm(np.diff(g, axis=1), axis=2).sum(1), 3); n = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1))
        n = gaussian_filter1d(n, 3, axis=0, mode='nearest'); n = gaussian_filter1d(n, 2, axis=1, mode='nearest'); s.n = unit(n); s.end = (s.U - 1) * 2.
    def depth(s, u): return np.interp(np.asarray(u) / 2, np.arange(s.U), s.D)
    def _get(s, a, u, h):
        u, h = np.broadcast_arrays(np.atleast_1d(np.asarray(u, float)), np.atleast_1d(np.asarray(h, float))); i = np.clip(u / 2, 0, s.U - 1.001); k = np.clip(1 - h / s.depth(u), 0, 1) * (s.K - 1.001); a0, b0 = i.astype(int), k.astype(int); x, y = (i - a0)[:, None], (k - b0)[:, None]
        return (a[a0, b0] * (1 - x) + a[a0 + 1, b0] * x) * (1 - y) + (a[a0, b0 + 1] * (1 - x) + a[a0 + 1, b0 + 1] * x) * y
    def normal(s, u, h): return unit(s._get(s.n, u, h))
    def at(s, u, h, off=0.): return s._get(s.g, u, h) + s.normal(u, h) * np.reshape(off, (-1, 1))
    def width(s, a, b, h): return float(np.linalg.norm(np.diff(s.at(np.linspace(a, b, 24), h), axis=0), axis=1).sum())


# height of the rows of arches above the bowel's border, row 1 next to it, for cells with one to four rows: in mm, and at most this share of the mesentery's depth
HIGH = {1: [42], 2: [20, 36], 3: [11, 20.5, 31], 4: [9, 17.5, 26, 36]}
SHARE = {1: [.52], 2: [.33, .63], 3: [.20, .42, .64], 4: [.15, .32, .49, .68]}


def plan(sh, forks, rows, off, r, straight, start, rise=0., seed=1, high=None, share=None, blocked=None):
    """forks: places u where the main vessels fork; rows: number of rows in the cells between them; off: distance from the middle of the sheet; r: half-widths; straight: places u of the straight vessels; start: the place u on the bowel where the net begins.
    Returns the net and the nodes of the forks."""
    high = high or [HIGH[n] for n in rows]; share = share or [SHARE[n] for n in rows]; net = Net(); rng = np.random.default_rng(seed); mid = np.array([(a + b) / 2 for a, b in zip(forks[:-1], forks[1:])]); D = sh.depth; J = max(rows); chains = {j: [] for j in range(1, J + 1)}
    def crown(j):
        c = [k for k, n in enumerate(rows) if n >= j]; a, b = np.array([high[k][j - 1] for k in c], float), np.array([share[k][j - 1] for k in c]); return lambda u: np.minimum(np.interp(u, mid[c], a), np.interp(u, mid[c], b) * D(u)) + rise
    crown = {j: crown(j) for j in range(1, J + 1)}
    node = lambda u, h, room: net.add_node(sh.at(u, h, off)[0], room=room)
    def line(a, b, u, h, ra, rb, **tag): n = len(u); return net.add(a, b, sh.at(u, h, off), np.linspace(ra, rb, n), u=np.array(u, float), h=np.array(h, float), **tag)
    def arch(j, a, ua, ha, b, ub, hb, rr, n=61):
        t = np.linspace(0, 1, n); u = ua + (ub - ua) * t; w = np.abs(1 - 2 * t) ** 2.2; f = crown[j]; h = f(u) + np.where(t < .5, ha - f(ua), hb - f(ub)) * w; chains[j].append([line(a, b, u, h, rr, rr, kind='arch', row=j, chain=len(net.edge))])
    def tee(chain, u, room, far=12., low=0.):
        """a new fork on an arch, given as the list of its pieces, near the place u, where the forks on both sides leave it room and it runs at least low mm above the bowel"""
        best = None
        for k, e in enumerate(chain):
            E = net.edge[e]; v, s = E['u'], arc(E['q']); i = np.nonzero((s > net.room[E['a']] + room) & (s[-1] - s > net.room[E['b']] + room) & (E['h'] >= low))[0]
            if len(i): i = int(i[np.abs(v[i] - u).argmin()]); best = min(best, (abs(v[i] - u), k, i)) if best else (abs(v[i] - u), k, i)
        if not best or best[0] > far: return None
        _, k, i = best; n, f = net.split(chain[k], i, room); chain.insert(k + 1, f); E = net.edge[chain[k]]; return n, float(E['u'][-1]), float(E['h'][-1])
    # main forks and the uppermost arch of every cell
    top = []
    for k, u in enumerate(forks):
        j = [rows[c] for c in (k - 1, k) if 0 <= c < len(rows)]; h = max(float(crown[x](u)) for x in j); w = min(sh.width(forks[c], forks[c + 1], h) for c in (k - 1, k) if 0 <= c < len(rows)); h = min(h + np.clip(.14 * w, 3.5, 9), D(u) - 5.5); top.append((node(u, h, r['room'][0]), u, h))
    for c, n in enumerate(rows): (a, ua, ha), (b, ub, hb) = top[c], top[c + 1]; arch(n, a, ua, ha, b, ub, hb, r['top'])
    # the two ends of the net run down to the bowel
    ends = []
    for (a, ua, ha), ub in ((top[0], start), (top[-1], sh.end - 4)):
        t = np.linspace(0, 1, 41); b = net.add_node(sh.at(ub, 0, 0)[0], True); u = ua + (ub - ua) * t; h = ha * (1 - t) ** 1.4; ends.append([line(a, b, u, h, r['top'], r['tip'], kind='arch', row=1, chain=len(net.edge))])
    # lower rows: each arch sends feeders on, which fork and join their neighbours
    for j in range(J - 1, 0, -1):
        c = 0
        while c < len(rows):
            if rows[c] <= j: c += 1; continue
            c0 = c
            while c < len(rows) and rows[c] > j: c += 1
            lo, hi = forks[c0], forks[c]; got = []
            for ch in [x for x in chains[j + 1] if lo - 1 <= (net.edge[x[0]]['u'][0] + net.edge[x[-1]]['u'][-1]) / 2 <= hi + 1]:
                ua, ub = net.edge[ch[0]]['u'][0], net.edge[ch[-1]]['u'][-1]; w = sh.width(ua, ub, float(crown[j + 1]((ua + ub) / 2)))
                for f in {1: [.5], 2: [.29, .71], 3: [.2, .5, .8]}[1 if w < 24 else 2 if w < 62 else 3]:
                    p = tee(ch, ua + (ub - ua) * (f + rng.uniform(-.03, .03)), r['room'][1])
                    if p: got.append(p)
            got.sort(key=lambda p: p[1]); at = []
            for n, u, h in got:
                b = np.clip((h - float(crown[j](u))) * .45, 1.5, 5); u2 = u + rng.uniform(-1.5, 1.5); h2 = float(crown[j](u2)) + b; m = node(u2, h2, r['room'][1]); t = np.linspace(0, 1, 15); line(n, m, u + (u2 - u) * t, h + (h2 - h) * t, r['feed'], r['feed'], kind='feeder', row=j); at.append((m, u2, h2))
            for (a, ua, ha), (b, ub, hb) in zip(at[:-1], at[1:]): arch(j, a, ua, ha, b, ub, hb, r['row'][j - 1])
            # the ends of the row join the uppermost arch of the next cell, or the end of the net
            for side, m in ((-1, c0 - 1), (1, c)):
                a, ua, ha = at[0 if side < 0 else -1]
                if 0 <= m < len(rows): ch = [x for x in chains[rows[m]] if abs((net.edge[x[0]]['u'][0] + net.edge[x[-1]]['u'][-1]) / 2 - mid[m]) < 1][0]; edge = forks[m + 1] if side < 0 else forks[m]; far = edge + side * .17 * (forks[m + 1] - forks[m])
                else: ch = ends[0 if side < 0 else 1]; e = net.edge[ch[0]]['u'][0], net.edge[ch[-1]]['u'][-1]; far = e[0] + .45 * (e[1] - e[0])
                p = tee(ch, far, r['room'][1], far=60.)
                if p: b, ub, hb = p; arch(j, a, ua, ha, b, ub, hb, r['row'][j - 1])
    # straight vessels from the lowest arch to the bowel
    low = [x for j in chains for x in chains[j]] + ends
    for k, u in enumerate(straight):
        best = None
        for x in low:
            for e in x:
                v, h = net.edge[e]['u'], net.edge[e]['h']; o = np.argsort(v)
                if v[o[0]] <= u <= v[o[-1]]: y = float(np.interp(u, v[o], h[o])); best = min(best, (y, id(x), x), key=lambda q: q[0]) if best else (y, id(x), x)
        if not best or best[0] <= 4 or (blocked and blocked(sh.at(u, 0, 0))): continue
        p = tee(best[2], u, r['room'][2], far=5., low=5.)
        if p:           # each one bends in its own way, and they run in turn to the one and the other side of the bowel's border
            n, ua, h = p; w = u / sh.end; way = 1 if k % 2 else -1; t = np.linspace(0, 1, 15); bow, sway = h * rng.uniform(.09, .16) * rng.choice([-1, 1]), h * rng.uniform(-.06, .06); ub = u + rng.uniform(-2, 2)
            q = sh.at(ua + (ub - ua) * t + bow * np.sin(np.pi * t) + sway * np.sin(2 * np.pi * t), h * (1 - t), off + way * 1.2 * t * t); b = net.add_node(q[-1], True); thin = r['straight'][0] + (r['straight'][1] - r['straight'][0]) * w; net.add(n, b, q, np.linspace(thin, thin * .76, 15), kind='straight', row=0)
    return net, top


def places(sh, first, every, seed=3):
    """places along the bowel for the straight vessels, unevenly spread; every: how far apart they are at the first and at the last loop"""
    rng = np.random.default_rng(seed); u, out = first, []
    while u < sh.end - 9: out.append(u); u += (every[0] + (every[1] - every[0]) * u / sh.end) * rng.uniform(.75, 1.25)
    return np.array(out)


EVERY = (25.5, 14.5)       # mm between the straight arteries at the first and at the last loop: they stand closer in the ileum (conley2010)


def ease(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- the great vessels and the ways to them
def trunk(key, a):
    p, r = G.centre_line(shape(key), a=a, step=1.0, radius=True); return G.resample(p, 1.0)


class Trunk:
    """a vessel of the source by its middle line: at(s) gives the middle, the half-width and the direction s mm from its start"""
    def __init__(s, key, start):
        s.v, s.f = shape(key); s.F = field(s.v, s.f); s.p = trunk(key, start); s.s = arc(s.p); s.t = gaussian_filter1d(G.tangent(s.p), 3, axis=0, mode='nearest'); s.t = unit(s.t); s.r = gaussian_filter1d(-s.F(s.p)[0], 3)
    def at(s, x): i = int(np.clip(np.searchsorted(s.s, x), 0, len(s.p) - 1)); return s.p[i], float(s.r[i]), s.t[i]
    def side(s, x, clock):
        """the direction square to the trunk at x that points to the side clock, in degrees: 0 the body's left, 90 the front"""
        t = s.at(x)[2]; left = unit(np.array([1., 0, 0]) - t[0] * t); front = np.cross(t, left); front *= -np.sign(front[1]); a = np.radians(clock); return np.cos(a) * left + np.sin(a) * front
    def beside(s, x, clock, far): return s.at(x)[0] + far * s.side(x, clock)
    def branch(s, net, node, x, e, r, lean, points, end, **tag):
        """adds a branch that leaves at x in the direction e, leaning down the trunk, and runs through the points to the node; its half-width goes from r to end"""
        p, R, t = s.at(x); d = unit(e + lean * t); foot = seat(s.F, p, e, d, r); q = way([foot, foot + d * (R + 1.2), *points]); net.add(net.add_node(foot, True), node, q, np.linspace(r, end, len(q)), kind='main', along=t, wide=R, **tag)


def seat(F, p, e, d, r, low=.35):
    """the outermost place on the way from the middle p of a vessel along e where the end of a branch of half-width r with the direction d is covered all round by at least low mm of the vessel; None if there is none"""
    u = unit(np.cross(d, [.31, .77, .55])); a = np.arange(16) * np.pi / 8; rim = r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * np.cross(d, u)); x = np.arange(0, 4, .05); s = F((p + x[:, None] * e)[:, None].repeat(16, 1).reshape(-1, 3) + np.tile(rim, (len(x), 1)))[0].reshape(-1, 16).max(1); k = np.flatnonzero(s > -low); n = k[0] if len(k) else len(x); return p + e * x[n - 1] if n else None


FORKS = [60, 187, 314, 441, 568, 695, 822, 949, 1076, 1203, 1330, 1457, 1584, 1711, 1838]
ROWS = [1, 1, 1, 2, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]          # one less in the fifth and the eighth cell, where the mesentery is only 17 to 40 mm deep
# where the arteries leave the superior mesenteric artery, in the order of the loops they serve: mm along it, the side (degrees, 0 the body's left, 90 the front), and the places they pass, given in the same way with the distance from the middle of the trunk.
# All leave on the left; those whose loops lie to the right turn forward over the trunk
FROM = [(57, 30), (62, 25), (67, 20), (73, 12), (79, 8, (87, 0, 7), (95, 28, 9), (103, 56, 11)), (85.5, 30, (83.5, 46, 8.2), (80.5, 76, 7.8)), (92, 20, (96.5, 58, 5), (102, 96, 6.4), (108, 118, 10)), (99.5, 20, (104.5, 60, 5), (111, 100, 6.4), (119, 118, 11)), (107, 20, (112, 60, 4.8), (119, 98, 6.4), (130, 105, 8), (142, 100, 8.5)),
        (115, 5), (121, 5), (128, 10, (140, 35, 6.5), (150, 55, 9)), (137, 0), (147, 0), (190, None)]


def way(points, step=1.2): return G.spline(np.array(points), step)


def arteries(sh, sma, blocked=None):
    net, top = plan(sh, FORKS, ROWS, 1.0, dict(top=.85, row=[.55, .62, .70], feed=.60, straight=(.37, .29), tip=.27, room=(3.4, 2.4, 1.5)), places(sh, 27, EVERY), 20, blocked=blocked)
    for k, ((n, u, h), (x, clock, *by)) in enumerate(zip(top, FROM)):
        D = float(sh.depth(u)); hs = np.linspace(max(.72 * D, h + 2), h, 6) if .72 * D > h + 6 else np.array([h]); S = sh.at(u, hs, 1.4 if k < 14 else -.6); p, R, t = sma.at(x)
        e = sma.side(x, clock) if clock is not None else unit((S[0] - p) - ((S[0] - p) @ t) * t)                        # the last one comes from behind the end of the net
        r0 = min(1.30 - .25 * k / 14, .72 * R, R - .42); sma.branch(net, n, x, e, r0, .2 if k == 5 else .45, [*(sma.beside(*b) for b in by), *S], max(r0 * .8, min(r0, .8)), k=k, root='FJ3644')
    return net


# veins: the places their forks have on the bowel (of) and the point where they join one another (at), the points they pass on their way (by, in mm), the place on the superior mesenteric vein they end in (to) and the side (as above: 0 left, 90 front).
# Those of the left loops come from the left, behind the artery; those of the loops to the right come over the front of the vein, close beside the artery that lies there on its left
VEINS = {
    'a': dict(of=[0, 1], at=(12, -141, 980)), 'b': dict(of=[2, 3], at=(8, -139.5, 957)), 'j': dict(of=['a', 'b'], at=(0, -136.5, 969), by=[(-6, -135.2, 974)], to=91, side=-6),
    5: dict(by=[(-13, -140.5, 968)], to=103, side=78), 'd': dict(of=[6, 7], at=(-24, -138, 953.5), by=[(-14.5, -138.5, 959)], to=110.5, side=78), 4: dict(by=[(-11, -139.5, 951.5)], to=116.5, side=78), 8: dict(by=[(-29, -131.8, 931), (-22, -134.8, 939.5)], to=125.5, side=80),
    9: dict(by=[(-2, -135, 936), (-6, -131.6, 948)], to=121, side=0), 10: dict(by=[(-8, -132, 922), (-13.5, -127.5, 936)], to=130.5, side=-5), 'c': dict(of=[11, 12], at=(-24, -130, 903), by=[(-22, -125, 917)], to=141, side=-5), 13: dict(by=[(-30, -118.5, 908)], to=152, side=-25), 14: dict(by=[(-54, -115, 906)], to=183, side=None)}


def veins(sh, smv, blocked=None):
    rows = [min(n, 2) for n in ROWS]; high = [[HIGH[n][0], HIGH[n][-1]][-m:] for n, m in zip(ROWS, rows)]; share = [[SHARE[n][0], SHARE[n][-1]][-m:] for n, m in zip(ROWS, rows)]           # never more than the lowest and the uppermost row
    beside = places(sh, 27, EVERY)[1::2] + 3.5         # a straight vein beside every second straight artery
    net, top = plan(sh, [u + 11 for u in FORKS[:-1]] + [FORKS[-1] + 6], rows, -1.5, dict(top=.95, row=[.68], feed=.70, straight=(.43, .34), tip=.31, room=(4.2, 2.8, 1.6)), beside, 24, rise=2.2, seed=2, high=high, share=share, blocked=blocked)
    joined = {k: name for name, v in VEINS.items() for k in v.get('of', [])}; size = {}; hub = {name: net.add_node(v['at']) for name, v in VEINS.items() if 'at' in v}
    def lead(name, points, node):
        v = VEINS[name]; _, R, t = smv.at(v['to']); e = smv.side(v['to'], v['side']) if v['side'] is not None else np.array([0, 0, -1.]) + t[2] * t; size[name] = min(1.55 if name == 'j' else 1.15, .72 * R, R - .42); smv.branch(net, node, v['to'], unit(e), size[name], .6, [*v['by'][::-1], *points], size[name] * .92, k=name, root='FJ3647')
    for name, v in VEINS.items():
        if 'to' in v and 'at' in v: lead(name, [v['at']], hub[name])
    for name in ('a', 'b'): q = way([VEINS['j']['at'], VEINS[name]['at']], 1.); size[name] = 1.2; net.add(hub['j'], hub[name], q, np.full(len(q), 1.2), kind='main', k=name)
    for k, (n, u, h) in enumerate(top):
        D = float(sh.depth(u)); hs = np.linspace(max(.74 * D, h + 2), h, 6) if .74 * D > h + 6 else np.array([h]); S = sh.at(u, hs, -1.8)
        if k in VEINS: lead(k, S, n)
        else: q = way([VEINS[joined[k]]['at'], *S]); r0 = min(1.1, size[joined[k]] * .85); net.add(hub[joined[k]], n, q, np.linspace(r0, max(r0 * .85, min(r0, .95)), len(q)), kind='main', k=k)
    return net
