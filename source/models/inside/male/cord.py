"""The sperm ducts, and the two cords: artery, net of veins, and the loops of the cremaster round them. The right cord is the left one's mirror image."""
import functools
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import testis
from forms import CORES, Box, Kit, along, carried, curve, join, length, least, mesh_field, noise, normals, skin, smooth, tube, unit
from frame import AROUND, AXES, CORD, CORD_WAY, DUCT, EGG, LEFT, PROSTATE, RIGHT_SIDE, TESTIS, egg, own, place, right, turned

STEP = .8
mid = curve(CORD_WAY, step=.5)                                               # the middle of the cord, and the two ways across it: outward and to the front
_t = along(mid)
FRONT = unit(np.array([0, -1., 0]) - _t * (_t @ [0, -1., 0])[:, None])
OUT = np.cross(_t, FRONT)
_mid = cKDTree(mid)
RING = int(np.argmin(np.linalg.norm(mid - [30.2, -146.8, 806.5], axis=1)))    # where the cord leaves the canal, and where it entered it
INNER = int(np.argmin(np.linalg.norm(mid - [70, -121.6, 838], axis=1)))


def section(p):
    """For points near the cord: how far along it, and outward and to the front from its middle."""
    i = _mid.query(p, workers=CORES)[1]
    d = p - mid[i]
    return i, np.einsum('ij,ij->i', d, OUT[i]), np.einsum('ij,ij->i', d, FRONT[i])


# ------------------------------------------------------------------ the duct
def duct_course():
    """From the tail of the epididymis: a coiled start, the climb beside the testis and in the cord, the canal, the pelvis, the wide end part.
    The points of its path, and how far along its course (mm, windings not counted) each of them lies."""
    start = place(np.array([(-1.3, .4, -24.4), (-2.7, 3.2, -24.9), (-3.5, 7.2, -23.4), (-4.2, 11.4, -19.6)]))
    p = curve(np.concatenate([start, DUCT]), step=.5)
    s = np.arange(len(p)) * .5
    u, w = carried(p, AXES[0])
    sway = smooth(s, 25, 40) * (1 - smooth(s, s[-1] - 60, s[-1] - 40))
    p = p + sway[:, None] * .45 * np.stack([noise(s, 0 * s, 0 * s + k, 14, 51) for k in (0, 40, 80)], 1)
    # the windings swing like those of a river, so that no bend is tighter than the tube is thick
    q = np.arange(0, 110, .4)
    swing = 1.8 * (1 + .10 * noise(q, 0 * q, 0 * q, 9, 54)) * smooth(q, 0, 7)
    for _ in range(2):                                                       # they die out toward 27 mm of the course
        turn = swing * np.sin(np.cumsum(.4 / (1.08 * swing.clip(1.2))))
        on = np.cumsum(.4 * np.cos(turn))
        swing = swing * (1 - smooth(on, 17, 27)) if _ == 0 else swing
    aside = np.cumsum(.4 * np.sin(turn))
    aside -= ndimage.gaussian_filter1d(aside, 14, mode='nearest')
    q = q[on < 29]
    get = lambda x: np.stack([np.interp(on[:len(q)], s, x[:, k]) for k in range(3)], 1)
    roll = .6 + .7 * noise(q, 0 * q, 0 * q + 20, 16, 55)
    wound = get(p) + (aside[:len(q)] * smooth(q, 0, 9) * (1 - smooth(on[:len(q)], 21, 29)))[:, None] * (np.cos(roll)[:, None] * get(u) + np.sin(roll)[:, None] * get(w))
    rest = s > on[len(q) - 1] + .25
    way, course = np.concatenate([wound, p[rest]]), np.append(on[:len(q)], s[rest])
    even = ndimage.gaussian_filter1d(way, 2.0, axis=0, mode='nearest')
    return way + (even - way) * (1 - smooth(course, 29, 34))[:, None], course


duct_path = lambda: duct_course()[0]


def duct():
    p, course = duct_course()
    s = np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    left = s[-1] - s
    wide = smooth(-left, -38, -27) * (1 - smooth(-left, -13, 0))             # the end part: 36 long, 7 across, 5 thick, narrow again where it meets the vesicle's duct
    r = np.interp(course, [0, 6, 20, 42], [.72, .8, .85, 1.25]) * (1 - .38 * smooth(-left, -9, 0))
    t = along(p)
    flat = carried(p[::-1], [0, 1, 0])[0][::-1]                              # its flat side faces the bladder
    side = np.cross(t, flat)
    k = np.arange(20) / 20 * 2 * np.pi
    hump = 1 + wide[:, None] * (.26 * noise(left[:, None], 3.5 * np.cos(k)[None], 3.5 * np.sin(k)[None], 3.4, 52) + .15 * noise(left[:, None], 3.5 * np.cos(k)[None], 3.5 * np.sin(k)[None], 1.8, 53))
    a, b = r + wide * 2.05, r + wide * 1.1
    g = p[:, None] + (a[:, None] * np.cos(k) * hump)[..., None] * side[:, None] + (b[:, None] * np.sin(k) * hump)[..., None] * flat[:, None]
    v, f, n, uv = skin(g)
    return p, r, v, f, n, np.repeat(t, 21, 0), len(p)


def mouth(ring, way, hole):
    """The cut end of a thick tube, whose last points are `ring`: its wall cut across, and the beginning of its bore. way: out of the end."""
    mid, r = ring.mean(0), np.linalg.norm(ring - ring.mean(0), axis=1).mean()
    v, f, n, _ = skin(np.stack([mid + (ring - mid) * k + way * r * d for k, d in ((.97, -.04), (.90, .06), (hole * 1.3, .06), (hole, -.04), (hole * .9, -1.8), (.01, -1.8))]), False)
    return (v, f, n) if n[21:42].sum(0) @ way > 0 else (v, f[:, ::-1], -n)


# ------------------------------------------------------------------ artery and veins
VEINS = [  # start on the back edge of the testis (a, c), place in the cord (outward, front), radius below and above, and where it ends in another (which, how far along the cord in mm; None: goes on to the top)
    ((1.6, 15.0), (2.1, 1.5), 1.28, None), ((-1.4, 14.0), (-2.2, 1.2), 1.10, (0, 128)), ((1.8, 8.5), (1.7, -2.1), 1.18, None), ((-.6, 9.5), (-1.0, -2.2), .82, (2, 112)),
    ((2.6, 11.5), (4.4, -.6), .72, (2, 88)), ((-1.8, 4.5), (-4.5, .2), .62, (3, 42)), ((.2, 17.0), (0, 3.1), .80, (0, 107)), ((1.0, 18.2), (3.5, 3.2), .56, (0, 62)),
    ((-1.4, 17.8), (-3.4, 3.1), .56, (1, 50)), ((2.4, 3.0), (3.9, -3.1), .50, (2, 36)), ((.5, 1.0), (.7, -4.1), .45, (2, 70))]
BRANCHES = ((-1.6, 8.0), (-1.1, .2), 15), ((1.2, 6.5), (1.0, -.5), 18), ((-.6, 16.6), (-.2, 1.0), 12)      # the artery parts into these, which enter at the back edge: start, place, and how far up they leave it
FRONT_VEINS = 0, 1, 6, 7, 8                                                  # these make a tree of their own and lift off to the front; the others stay. The two trees join above the piece shown


def on_coat(a, c, off=0.0):
    p = np.array([a, EGG[1], c], float)
    p[1] = EGG[1] * np.sqrt(max(1 - (a / EGG[0]) ** 2 - (c / EGG[2]) ** 2, .02))
    return p + off * egg(p)[1]


def in_cord(at, out, front):
    """Points beside the middle of the cord; `at` in mm along it."""
    i = np.clip(np.asarray(at) / .5, 0, len(mid) - 1)
    get = lambda x: np.stack([np.interp(i, np.arange(len(x)), x[:, k]) for k in range(3)], 1)
    return get(mid) + np.asarray(out)[:, None] * get(OUT) + np.asarray(front)[:, None] * get(FRONT)


def vessel(a, c, spot, turn, end, seed, sway, bend=8.5):
    """One vessel from the back edge of the testis up through the cord. It winds `sway` to and fro, about `bend` mm for each turn, less so in the canal."""
    first = [place(on_coat(a, c - 5.5, -1.5)), place(on_coat(a, c - 2.6, -.1)), place(on_coat(a, c + .4, 1.1))]      # it comes out of the coat aslant
    s = np.arange(6, end + .1, STEP)
    o, f = spot
    spin = turn * np.sin(s / 30 + seed)
    draw = 1 - .30 * smooth(s, 85, 110) - .25 * smooth(s, 110, 135)            # closer together in the canal and above it
    x, y = (o * np.cos(spin) - f * np.sin(spin)) * draw, (o * np.sin(spin) + f * np.cos(spin)) * draw
    sway = sway * (1 - .65 * smooth(s, 72, 92))
    x, y = x + sway * noise(s, 0 * s, 0 * s, bend, 60 + seed), y + sway * noise(s, 0 * s, 0 * s + 30, bend, 60 + seed)
    p = np.concatenate([first, in_cord(s, x, y)])
    way = np.append(0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    at = np.linspace(0, way[-1], int(way[-1] / STEP) + 1)
    p = np.stack([np.interp(at, way, p[:, k]) for k in range(3)], 1)
    gap = way[len(first)]                                                    # a round bend where it joins the others in the cord
    return p + (ndimage.gaussian_filter1d(p, 5, axis=0, mode='nearest') - p) * (smooth(at, 1, 8) * (1 - smooth(at, gap + 3, gap + 11)))[:, None]


def settle(ways, radii, joins, fixed, fixed_r, rounds=320, gap=.24):
    """Move vessels aside until none runs through another, through the duct, the testis or the epididymis."""
    rest = [w.copy() for w in ways]
    move = [np.zeros_like(w) for w in ways]
    size = [len(w) for w in ways]
    who = np.repeat(np.arange(len(ways)), size)
    place_in = np.concatenate([np.arange(n) for n in size])
    r = np.concatenate(radii)
    tree_fixed = cKDTree(fixed)
    ends = np.repeat(size, size)
    hold = np.concatenate([np.minimum(1, smooth(np.arange(n), 3, 11)) * (1 if j is None else smooth(n - 1 - np.arange(n), 0, 6)) for n, j in zip(size, joins)])
    goal = np.array([-1 if j is None else j[0] for j in joins])[who]
    for step in range(rounds):
        p = np.concatenate([a + b for a, b in zip(rest, move)])
        push, count = np.zeros_like(p), np.full(len(p), 1e-9)
        i, j = cKDTree(p).query_pairs(2 * r.max() + gap, output_type='ndarray').T
        ok = (who[i] != who[j]) & ~((goal[i] == who[j]) & (ends[i] - place_in[i] < 12)) & ~((goal[j] == who[i]) & (ends[j] - place_in[j] < 12)) & ((place_in[i] > 9) | (place_in[j] > 9))
        i, j = i[ok], j[ok]
        d = p[i] - p[j]
        far = np.linalg.norm(d, axis=1).clip(1e-6)
        more = r[i] + r[j] + gap - far
        m = more > 0
        i, j, d = i[m], j[m], d[m] / far[m, None] * more[m, None] * .5
        for k, q, s in ((i, d, 1), (j, d, -1)):
            np.add.at(push, k, s * q)
            np.add.at(count, k, 1)
        near = tree_fixed.query_ball_point(p, r + fixed_r.max() + gap)
        k = np.repeat(np.arange(len(p)), [len(n) for n in near])
        if len(k):
            j = np.concatenate([np.array(n, int) for n in near if len(n)])
            d = p[k] - fixed[j]
            far = np.linalg.norm(d, axis=1).clip(1e-6)
            more = r[k] + fixed_r[j] + gap - far
            m = more > 0
            np.add.at(push, k[m], d[m] / far[m, None] * more[m, None])
            np.add.at(count, k[m], 1)
        far, way = egg(own(p))
        more = np.maximum(r + .1 - far, 0) * (place_in > 9)
        push += more[:, None] * (way @ AXES)
        count += more > 0
        i, o, f = section(p)                                                 # and stay within the loops of the cremaster
        wide = 1 + 1.2 * (1 - smooth(i, 8, 44))                              # where they come together from the testis there is no limit yet
        lim_o, lim_f = (6.5 - r) * wide, (5.1 - r) * wide
        out = np.hypot(o / lim_o, f / lim_f)
        m = (out > 1) & (i > 8) & (i < len(mid) - 5)
        back = (1 / out - 1).clip(-.5, 0)[:, None] * (o[:, None] * OUT[i] + f[:, None] * FRONT[i])
        push[m] += back[m]
        count[m] += 1
        push = push / count.clip(1)[:, None] * hold[:, None]
        at = 0
        for k, n in enumerate(size):
            u = move[k] + .8 * push[at:at + n]
            for _ in range(2):
                u[1:-1] += .25 * (u[:-2] + u[2:] - 2 * u[1:-1])
            move[k] = u * hold[at:at + n, None]
            at += n
    return [a + b for a, b in zip(rest, move)]


def clearance(ways, radii, joins):
    """The smallest gap between any two vessels, where they do not join (negative: one runs through the other)."""
    worst = {}
    for i in range(len(ways)):
        for j in range(i):
            a, b = (ways[i], radii[i], joins[i], j), (ways[j], radii[j], joins[j], i)
            cut = [np.arange(len(w)) < (len(w) - 12 if k is not None and k[0] == other else len(w)) for w, _, k, other in (a, b)]
            cut = [c & (np.arange(len(c)) > 9) for c in cut]
            d, k = cKDTree(b[0][cut[1]]).query(a[0][cut[0]])
            sisters = joins[i] and joins[j] and joins[i][0] == joins[j][0]
            free = (np.arange(len(d)) < len(ways[i]) - 17) if sisters else np.full(len(d), True)      # two that end side by side in the same vessel meet there
            worst[i, j] = float((d - a[1][cut[0]] - b[1][cut[1]][k])[free].min(initial=9))
    return worst


def vessels():
    top = (len(mid) - 1) * .5
    path = duct_path()
    ways, radii, joins = [], [], []
    for k, ((a, c), spot, r, end) in enumerate(VEINS):
        w = vessel(a, c, spot, .8, top if end is None else end[1], k, 3.2, 6.6)
        ways.append(w)
        joins.append(end)
        n = len(w)
        s = np.arange(n) * STEP
        radii.append(r * np.interp(s, [0, 5, 13, s[-1]], [.45, .7, 1, 1]) * (1 + .26 * noise(s, 0 * s, 0 * s, 5.5, 90 + k)) * (1 + (.15 if end is None else 0) * smooth(s, 125, 150)))
    artery = vessel(-.3, 12.6, (.1, .1), 0, top, 30, 4.4, 4.6)
    ways.append(artery)
    radii.append(np.full(len(artery), .55))
    joins.append(None)
    for k, ((a, c), spot, up) in enumerate(BRANCHES):
        ways.append(vessel(a, c, spot, 0, up, 40 + k, .2))
        radii.append(np.full(len(ways[-1]), .36))
        joins.append((len(VEINS), up))
    q = curve(testis.EPI, step=.8)
    fixed = np.concatenate([path[::2], place(q[:, :3])])
    fixed_r = np.concatenate([np.full(len(path[::2]), 1.25), q[:, 3:].max(1) + .1])
    for _ in range(2):                                                       # the ends of those that join follow the vessel they run into
        for k, end in enumerate(joins):
            if end is not None:
                goal, w = ways[end[0]], ways[k]
                spot = goal[np.argmin(np.linalg.norm(goal - w[-1], axis=1))]
                w += smooth(np.arange(len(w)), len(w) - 16, len(w) - 1)[:, None] * (spot - w[-1])
        ways = settle(ways, radii, joins, fixed, fixed_r)
    for k, end in enumerate(joins):
        if end is not None:
            goal, w = ways[end[0]], ways[k]
            spot = goal[np.argmin(np.linalg.norm(goal - w[-1], axis=1))]
            w += smooth(np.arange(len(w)), len(w) - 9, len(w) - 1)[:, None] * (spot - w[-1])
            radii[k] = radii[k] * (1 + .25 * smooth(np.arange(len(w)), len(w) - 7, len(w) - 2))
    c = clearance(ways, radii, joins)
    links = net(ways, radii)
    m = (ways[len(VEINS)][:, 2] < 800) & (ways[len(VEINS)][:, 2] > 722)
    print('artery below the canal', round(length(ways[len(VEINS)][m]) / (length(mid[(mid[:, 2] < 800) & (mid[:, 2] > 722)]) or 1), 2), 'times as long as the cord;', len(links), 'links between the veins')
    k = min(c, key=c.get)
    print('vessels of the cord: smallest gap', round(c[k], 2), 'mm between', k, '; pairs that touch', {p: round(x, 2) for p, x in c.items() if x < 0})
    return ways, radii, joins, links


def net(ways, radii):
    """Short veins that link the others, where two of the same tree lie side by side and nothing is between: (tree, path, radius). G 1240: they form a net."""
    who = np.repeat(np.arange(len(ways)), [len(w) for w in ways])
    r = np.concatenate(radii)
    tree = cKDTree(np.concatenate(ways))
    out, taken = [], []
    for s in np.arange(16, 150, 1.5):
        found = []
        for i in range(len(VEINS)):
            for j in range(len(VEINS)):
                a, b = int(s / STEP), None
                if i == j or (i in FRONT_VEINS) != (j in FRONT_VEINS) or a > len(ways[i]) - 16:
                    continue
                b = int(np.argmin(np.linalg.norm(ways[j] - ways[i][a] - 4.2 * along(ways[i])[a], axis=1)))
                if b < 16 or b > len(ways[j]) - 16:
                    continue
                p, q, t, u = ways[i][a], ways[j][b], along(ways[i])[a], along(ways[j])[b]
                size = .62 * min(radii[i][a], radii[j][b])
                way = curve([p, p + 1.3 * t + .22 * (q - p), q - 1.3 * u - .22 * (q - p), q], step=.4)
                d, k = tree.query(way, k=40)
                free = np.where((who[k] == i) | (who[k] == j), 9, d - r[k] - size).min()
                if free > .03 and length(way) < 8.5 and all(np.linalg.norm(way[len(way) // 2] - x) > 6.6 for x in taken):
                    found.append((free, i, way, size))
        if found:
            free, i, way, size = max(found, key=lambda x: x[0])
            out.append((i in FRONT_VEINS, way, size))
            taken.append(way[len(way) // 2])
    return out


# ------------------------------------------------------------------ the cremaster
_duct = cKDTree(duct_path())


@functools.lru_cache(1)
def wrap():
    """How far everything near it is from the left testis with its epididymis, on a grid: drawn over smoothly, and as they are."""
    box = Box(LEFT - [34, 36, 38], LEFT + [34, 36, 42], 1.0)
    p = box.points()
    ball = egg(own(p))[0].reshape(box.shape).astype(np.float32)
    v, f, *_ = skin(testis.epididymis()[0])
    tail = mesh_field(place(v), f, box, 12, .7)
    return box, box.soften(least(ball - .9, tail - .9, 5.0), 1.6), np.minimum(ball, tail)


def envelope(p):
    """How far points are from the outside of the cord, the testis and the epididymis, taken together."""
    over = wrap()
    i, o, f = section(p)
    k = np.stack([o / 7.0, f / 5.7], 1)
    r = np.linalg.norm(k, axis=1).clip(1e-6)
    t = np.einsum('ij,ij->i', p - mid[i], _t[i]) * (i == 0)                   # below its lower end
    cord = np.hypot((r - 1).clip(0) * 6.2, np.minimum(t, 0)) + np.minimum(r - 1, 0) * 6.2
    cord = least(cord, _duct.query(p, workers=CORES)[0] - 1.6, 2.0)            # the duct stands out a little at the back
    return least(over[0].at(over[1], p), cord, 8.0)


def onto(p):
    """Points drawn onto that surface, and the way out there."""
    g = lambda p: unit(np.stack([envelope(p + .5 * e) - envelope(p - .5 * e) for e in np.eye(3)], 1))
    for _ in range(14):
        p = p - .8 * envelope(p)[:, None] * g(p)
    return p, g(p)


def sac(ways, radii):
    """The clear sac round the testis and the epididymis, a hair below the loops of the cremaster. It closes: behind, where the vessels and the sperm
    duct come in, its edge turns in and meets the testis and the back of the epididymis (T 850, 852)."""
    box, over, bare = wrap()
    t, rows, cols = np.arange(84) / 84 * 2 * np.pi, 32, 84
    ray = lambda r, t: unit(np.stack([np.sin(r) * np.cos(t), -np.cos(r) + 0 * t, np.sin(r) * np.sin(t)], -1) * (EGG + .6))
    path, course = duct_course()
    things = np.concatenate([path[course > 5], *ways])
    size = np.concatenate([np.full((course > 5).sum(), 1.2), *radii])

    def reach(way, field, level):
        """How far out along each ray a field passes a level for the last time."""
        far = np.arange(44, 6, -.5)
        value = np.stack([box.at(field, place(way.reshape(-1, 3) * k)) for k in far]) - level
        i = np.argmax(value < 0, 0).clip(1)
        a, b = (value[j, np.arange(value.shape[1])] for j in (i - 1, i))
        return (far[i] + .5 * b / (b - a)).reshape(way.shape[:-1])
    turn = np.radians(np.arange(96, 170, 2))[:, None]
    way = ray(turn, t[None])
    spot = place((way * reach(way, bare, .05)[..., None]).reshape(-1, 3))
    d, k = cKDTree(things).query(spot)
    free = (d - size[k] > .9).reshape(len(turn), cols)
    end = turn[np.where(free.all(0), len(turn), np.argmin(free, 0)).clip(1) - 1, 0]
    end = np.minimum(end, ndimage.gaussian_filter1d(ndimage.minimum_filter1d(end, 5, mode='wrap'), 2.2, mode='wrap'))
    way = ray(np.linspace(0, 1, rows)[1:, None] * end, t[None])
    low = reach(way, bare, .30)
    out = np.maximum(reach(way, over, -.12), low)
    g = way * (out + (low - out) * np.interp(np.arange(rows - 1), [rows - 6, rows - 4, rows - 3, rows - 2], [0, .25, .65, 1])[:, None])[..., None]
    i = np.arange((rows - 1) * cols).reshape(rows - 1, cols)
    j = np.roll(i, -1, 1)
    v = np.concatenate([g.reshape(-1, 3), [[0, g[0, :, 1].mean(), 0]]])
    f = np.concatenate([np.stack([i[:-1].ravel(), i[1:].ravel(), j[1:].ravel()], 1), np.stack([i[:-1].ravel(), j[1:].ravel(), j[:-1].ravel()], 1), np.stack([np.full(cols, i.size), i[0], j[0]], 1)])
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    f = f if np.einsum('ij,ij->', c, v[f].mean(1)) > 0 else f[:, ::-1]
    print('clear sac: goes back to', np.degrees(end).min().round(), 'to', np.degrees(end).max().round(), 'degrees from the front')
    return v, f, normals(v, f)                                               # a skin only: clear stuff shows its front side alone


AXIS = np.concatenate([[LEFT - 20 * AXES[2], LEFT, LEFT + 14 * AXES[2]], mid[10::20]])      # testis and cord have one line through them


def loops():
    """Flat bundles of uneven width that come down the outer and the inner side, side by side at first, then part, fork and fan out over the testis. Some
    meet in front (or behind) as loops, the others thin out and fade into the coat: for each limb the grid of a flat strand, the way it runs, and how
    pale it is. Drawn by rule after T 846."""
    axis = curve(AXIS, step=.5)
    t = along(axis)
    front = unit(np.array([0, -1., 0]) - t * (t @ [0, -1., 0])[:, None])
    out = np.cross(t, front)
    height = axis[:, 2]
    top = float(np.interp(30.2, axis[:, 0][height > 780], np.arange(len(axis))[height > 780])) + 22
    at_z = lambda z: float(np.interp(z, height[:int(top)], np.arange(int(top))))
    rng = np.random.default_rng(6)
    u = np.linspace(0, 1, 100)
    plan = [dict(low=low + rng.uniform(-2, 2), lane=27 + 6.8 * k + rng.uniform(-2, 2), broad=rng.uniform(.28, .90), closed=low > 727 and k % 3 != 1, back=False) for k, low in enumerate(np.linspace(789, 688, 14))]
    plan += [dict(low=low, lane=123 + 9 * q, broad=rng.uniform(.3, .5), closed=q % 2 == 0, back=True) for q, low in enumerate((780, 764, 748, 732))]
    plan += [dict(low=plan[k]['low'] - rng.uniform(6, 13), lane=plan[k]['lane'] + rng.uniform(9, 17), broad=rng.uniform(.18, .42), closed=False, back=False, off=k, at=rng.uniform(.30, .55)) for k in (4, 6, 7, 8, 9, 10, 11, 12, 13)]      # these leave another one on the way

    def course(k, side):
        """How far down, and at what angle round the cord, along one limb."""
        q = plan[k]
        low, lane = q['low'], np.radians(q['lane'] + rng.uniform(-1.5, 1.5)) * side
        a, b = top - rng.uniform(0, 7), at_z(max(low, 679))
        goal = np.pi * side if q['back'] else 0
        round_ = (1 if q['closed'] else rng.uniform(.35, .92)) * np.clip((u - .34) / .66, 0, 1) ** 1.7      # down in its lane, then round to the middle in front (or behind)
        turn = lane + (goal - lane) * round_ + .15 * noise(u * 60, 0 * u + 7 * k, 0 * u + 9 * side, 14, 71) * np.sin(np.pi * u) ** .5
        return a + (b - a) * (1 - (1 - u) ** 2.4), turn
    got = []
    for side in (1, -1):
        ways = [course(k, side) for k in range(len(plan))]
        for k, q in enumerate(plan):
            (i, turn), first = ways[k], 0
            if 'off' in q:
                w = smooth(u, q['at'], q['at'] + .4)
                i, turn = (x * (1 - w) + y * w for x, y in zip(ways[q['off']], (i, turn)))
                first = int(q['at'] * 100)
            p0, f0, o0 = (np.stack([np.interp(i[first:], np.arange(len(x)), x[:, m]) for m in range(3)], 1) for x in (axis, front, out))
            p = p0 + 9 * (np.cos(turn[first:])[:, None] * f0 + np.sin(turn[first:])[:, None] * o0)
            p, n = onto(p)
            q2 = curve(np.concatenate([p, n], 1), step=1.1)
            p, n = onto(q2[:, :3])
            s = np.linspace(0, 1, len(p))
            p = p + (ndimage.gaussian_filter1d(p, 2.4, axis=0, mode='nearest') - p) * (smooth(s, 0, .05) * (1 - smooth(s, .85, .95)))[:, None]
            q3, n = onto(p)
            p = p + np.einsum('ij,ij->i', q3 - p, n).clip(0)[:, None] * n      # it bridges a hollow, but dives into nothing
            r = along(p)
            n = unit(n - r * np.einsum('ij,ij->i', n, r)[:, None])
            across = np.cross(r, n)
            thin = np.interp(s, [0, .04, .45, .8, 1], [.45, 1, 1, .72, .62] if q['closed'] else [.6, 1, .85, .5, .05])
            w = q['broad'] * thin * (1 + .45 * noise(s * 90, 0 * s + 5 * k, 0 * s + 9 * side, 9, 72) * smooth(1 - s, 0, .1))
            c, d = np.array([1, 0, -1, 0]), np.array([0, 1, 0, -1])
            g = p[:, None] + (w[:, None] * c)[..., None] * across[:, None] + (.05 * (k % 3) + (.06 + .16 * q['broad']) * np.sqrt(thin)[:, None] * (1 + .95 * d[None]))[..., None] * n[:, None]
            got.append((side, g, np.repeat(r, 5, 0), np.repeat(smooth(s, .5, 1) * (.35 if q['closed'] else .9), 5)))
    return got


# ------------------------------------------------------------------ all of it
def build():
    kit = Kit()
    for_right = lambda v, f, n: (right(v), f[:, ::-1], n * [-1, 1, 1])
    p, r, v, f, n, t, rows = duct()
    print('sperm duct', round(length(p)), 'mm as it lies,', round(length(curve(DUCT, step=.5))), 'without its coiled start; end part', np.ptp(v[p[np.repeat(np.arange(rows), 21), 2].shape[0] - 21 * 60:rows * 21], axis=0).round(1))
    run = np.concatenate([t, t[:1], t[-1:]])
    # it is in two pieces, so that what lies in the pelvis can stay when the testis and the cord clear away
    cut, row = int(np.argmin(np.linalg.norm(p - [42, -82.5, 851.7], axis=1))), np.append(np.repeat(np.arange(rows), 21), [0, rows - 1])
    ring, way = v[row == cut][:20], along(p)[cut]
    for tail, more, left_group, right_group, keep, face in (('', '', TESTIS, RIGHT_SIDE, row <= cut, mouth(ring, way, .23)), ('-end', ', pelvis', PROSTATE, PROSTATE, row >= cut, mouth(ring, -way, .23))):
        used, back = np.unique(f[keep[f].all(1)], return_inverse=True)
        v1, f1, n1 = join((v[used], back.reshape(-1, 3), n[used]), face)
        run1 = np.concatenate([run[used], np.repeat(way[None], len(face[0]), 0)])
        kit.put('left-sperm-duct' + tail, 'Left sperm duct' + more, left_group, 'duct', v1, f1, n1, second=np.zeros(len(v1)), fibre=run1)
        kit.put('right-sperm-duct' + tail, 'Right sperm duct' + more, right_group, 'duct', *for_right(v1, f1, n1), second=np.zeros(len(v1)), fibre=run1 * [-1, 1, 1])

    ways, radii, joins, links = vessels()
    tubes = [tube(w, r, 10 if r.mean() > .7 else 7, 'open' if j is None else None)[:3] for w, r, j in zip(ways, radii, joins)]
    veins, artery = tubes[:len(VEINS)], join(*tubes[len(VEINS):])
    front, back = (join(*[x for k, x in enumerate(veins) if (k in FRONT_VEINS) == ahead], *[tube(w, r, 6)[:3] for a, w, r in links if a == ahead]) for ahead in (True, False))
    kit.put('left-testicular-veins', 'Left testicular veins, back', CORD, 'vein', *back)
    kit.put('left-testicular-veins-front', 'Left testicular veins', CORD, 'vein', *front)
    kit.put('left-testicular-artery', 'Left testicular artery', CORD, 'artery', *artery)
    kit.put('right-testicular-veins', 'Right testicular veins', RIGHT_SIDE, 'vein', *for_right(*join(front, back)))
    kit.put('right-testicular-artery', 'Right testicular artery', RIGHT_SIDE, 'artery', *for_right(*artery))

    v, f, n = sac(ways, radii)
    for side, word in ((1, 'Left'), (-1, 'Right')):
        kit.put(f'{word.lower()}-testis-sac', f'{word} clear sac', AROUND, 'sac', place(v, side), f if side > 0 else f[:, ::-1], turned(n, side))

    limbs = loops()
    strands = lambda limbs: join(*[skin(g)[:3] + tuple(np.concatenate([x, x[:1], x[-1:]]) for x in (t, pale)) for _, g, t, pale in limbs])
    for side, part, name in ((1, 'left-cremaster', 'Left cremaster muscle'), (-1, 'left-cremaster-inner', 'Left cremaster, inner half')):
        v, f, n, t, pale = strands([x for x in limbs if x[0] == side])
        kit.put(part, name, CORD, 'cremaster', v, f, n, second=pale, fibre=t)
    v, f, n, t, pale = strands(limbs)
    w = smooth(v[:, 2:], 727, 755)                                           # round the testis it follows the right one, which is a little larger
    kit.put('right-cremaster', 'Right cremaster muscle', RIGHT_SIDE, 'cremaster', place(own(v), -1) * (1 - w) + right(v) * w, f[:, ::-1], n * [-1, 1, 1], second=pale, fibre=t * [-1, 1, 1])
    return kit
