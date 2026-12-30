"""One sarcomere, 58,000 times as long and 580,000 times as wide as in life, at rest: filaments, Z discs, M line, titin; and the heads twice, at rest and at work. Middle at z 0, seen from -y."""
from common import *
from scipy.optimize import linear_sum_assignment

ALONG, ACROSS = 58., .58                                                    # mm in the file for a micrometer along, for a nanometer across
Z_REST, Z_WORK = 3.58 * ALONG / 2, 2.60 * ALONG / 2                         # from the M line to the middle of a Z disc
THICK, THIN, BARE = 1.66 * ALONG / 2, 1.30 * ALONG, .154 * ALONG / 2        # half a thick filament, a thin one, half the bare middle
Z_THICK, M_THICK = .095 * ALONG, .089 * ALONG
A = 42.4 * ACROSS                                                           # thick to thick
R_SHAFT, R_THIN, R_HEADS = 8 * ACROSS, 5 * ACROSS, 15 * ACROSS
SLIDE = Z_REST - Z_WORK - .15                                               # the thin ends stop a hair before they touch
rng = np.random.default_rng(4)

hexagon = np.array([[A * (i + j / 2), A * j * np.sqrt(3) / 2] for i in range(-2, 3) for j in range(-2, 3) if abs(i + j) <= 2])
around = np.array([[np.cos(a), np.sin(a)] for a in np.radians(np.arange(30, 390, 60))]) * A / np.sqrt(3)
thin = np.unique(np.round((hexagon[:, None] + around[None]).reshape(-1, 2), 3), axis=0)
SQUARE = np.sqrt(A * A * np.sqrt(3) / 2 / 2)                                # as many thin filaments to the area in the net as in the hexagon
g = np.array([[i, j] for i in range(-7, 8) for j in range(-7, 8)]) * SQUARE
net = (g + SQUARE / 2) @ np.array([[np.cos(.35), np.sin(.35)], [-np.sin(.35), np.cos(.35)]])
net = net[np.argsort(np.linalg.norm(net, axis=1))[:len(thin)]]
i, j = linear_sum_assignment(np.linalg.norm(thin[:, None] - net[None], axis=-1) ** 2)
net = net[j]                                                                # which place in the square net each thin filament goes to


def sweep(line, across, tangent=None):
    """A closed skin round a line: across is [row, point, (side, front)] around it; both ends closed to a point."""
    t = unit(np.gradient(line, axis=0)) if tangent is None else tangent
    a, n = np.array([0, -1., 0]) if abs(t[0, 1]) < .9 else np.array([1., 0, 0]), []
    for k in range(len(line)):
        a = unit(a - t[k] * (a @ t[k])); n.append(a)
    n = np.array(n); b = np.cross(t, n)
    p = line[:, None] + across[..., :1] * b[:, None] + across[..., 1:] * n[:, None]
    m, k = p.shape[1], p.shape[0] * p.shape[1]
    v = np.vstack([p.reshape(-1, 3), line[0], line[-1]])
    i, j = np.arange(m), (np.arange(m) + 1) % m
    f = np.concatenate([rings(p), np.stack([j, i, np.full(m, k)], 1), np.stack([i + k - m, j + k - m, np.full(m, k + 1)], 1)])
    w = np.concatenate([np.repeat(t, m, 0), t[:1], t[-1:]])
    if np.einsum('ij,ij->', v[f[:, 0]] - line[0], np.cross(v[f[:, 1]] - line[0], v[f[:, 2]] - line[0])) < 0:
        f = f[:, ::-1]
    return v, f, w


def rod(a, b, r):
    """Four sides from a to b, no ends: they are inside something else."""
    v, f, w = sweep(np.array([a, b]), circle(4)[None] * r * np.ones((2, 1, 1)), np.repeat(unit(b - a)[None], 2, 0))
    return v[:8], f[(f < 8).all(1)], w[:8]


PEAR = np.array([[0, .42], [.30, .62], [.62, 1.0], [.86, .80]])                # a head: thin where it leaves its filament, thick and round toward its end: share of its length, share of its width


LYING = np.array([[.10, .55], [.45, .96], [.86, .72]])                      # the same at rest, drawn in and blunt


def pear(line, wide, sides, at=PEAR):
    """A head as a bent pear along a line of three points or more, closed at both ends. Gives its normals too, those of the round shape."""
    way = smooth_path(np.array(line, float), 24)
    s = run(way) / run(way)[-1]
    if sides < 4:                                                           # those deep inside: two points and a waist
        at = np.array([[.62, 1.]])
    on = lambda u: np.stack([np.interp(u, s, way[:, k]) for k in range(3)], -1)
    t = unit(np.array([on(min(u + .08, 1)) - on(max(u - .08, 0)) for u in at[:, 0]]))
    a = unit(np.cross(t, [.31, .2, 1.] if abs(unit(way[-1] - way[0])[2]) < .7 else [1., .3, .1])); b = np.cross(t, a)
    q = np.arange(sides) / sides * 2 * np.pi
    round_ = np.cos(q)[None, :, None] * a[:, None] + np.sin(q)[None, :, None] * b[:, None]
    p = on(at[:, 0])[:, None] + round_ * (at[:, 1] * wide)[:, None, None]
    tilt = -np.gradient(at[:, 1] * wide, at[:, 0] * run(way)[-1]) if len(at) > 1 else np.zeros(1)
    if len(at) > 1:
        tilt[-1] += .55
        tilt[0] -= .4
    n, k = sides, len(at) * sides
    v = np.vstack([p.reshape(-1, 3), way[0], way[-1]])
    out = np.vstack([unit(round_ + tilt[:, None, None] * t[:, None]).reshape(-1, 3), -t[0], t[-1]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    f = [np.stack([j, i, np.full(n, k)], 1), np.stack([i + k - n, j + k - n, np.full(n, k + 1)], 1)] + ([rings(p)] if len(at) > 1 else [])
    f = np.concatenate(f)
    m = v[:k].mean(0)
    if np.einsum('ij,ij->', v[f[:, 0]] - m, np.cross(v[f[:, 1]] - m, v[f[:, 2]] - m)) < 0:
        f = f[:, ::-1]
    return v, f, out


circle = lambda n, turn=0.: np.stack([np.cos(np.arange(n) / n * 2 * np.pi + turn), np.sin(np.arange(n) / n * 2 * np.pi + turn)], 1)
gather = lambda l: (lambda vf: (vf[0], vf[1], np.concatenate([x[2] for x in l])))(join(*[(a, b) for a, b, *_ in l]))


TWIST = 13.                                                                 # mm in which the two strings of a thin filament go half way round each other


def wrapped(line, across, along_):
    """As sweep, with a picture wound round it: its first column twice, u once round, v as given."""
    v, f, w = sweep(line, np.concatenate([across, across[:, :1]], 1))
    m = across.shape[1] + 1
    f = f[(np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1) > 1e-7) & (np.linalg.norm(v[f[:, 1]] - v[f[:, 2]], axis=1) > 1e-7) & (np.linalg.norm(v[f[:, 0]] - v[f[:, 2]], axis=1) > 1e-7)]
    uv = np.stack([np.tile(np.linspace(0, 1, m), len(line)), np.repeat(along_, m)], 1)
    return v, f, w, np.vstack([uv, [.5, along_[0]], [.5, along_[-1]]])


def seamless(v, f):
    """Normals as if points in one place were one point, so that the seam of the picture does not show."""
    _, first, back = np.unique(np.round(v / 1e-4).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return normals(v[first], back.reshape(-1)[f])[back.reshape(-1)]


def build(store, REST='One sarcomere', WORK='At work', HEADS_REST='Heads at rest', HEADS_WORK='Heads at work'):
    outer = np.linalg.norm(hexagon, axis=1) > 1.5 * A
    # thick filaments: a shaft of bundled tails, bare and a little thicker in the middle, thinner to the ends
    l = []
    for (x, y), out in zip(hexagon, outer):
        h = np.array([-1, -.985, -.94, -.8, -.6, -.4, -.2, -.09, 0, .09, .2, .4, .6, .8, .94, .985, 1]) * THICK
        r = np.interp(np.abs(h) / THICK, [0, .085, .11, .8, .94, .985, 1], [1.03, 1.03, 1, 1, .84, .55, .30]) * R_SHAFT
        c = circle(12 if out else 8)
        v, f, w = sweep(np.stack([np.full(len(h), x), np.full(len(h), y), h], 1), c[None] * r[:, None, None])
        l.append((v, f, unit(w + .22 * np.cross(w, unit(v - [x, y, 0] + 1e-6) * [1, 1, 0]))))
    v, f, w = gather(l)
    store.add('thick-filaments', REST, 'thick', v, f, 0., w, thin=.04, bend=.15)

    # heads: nine rows on each half, three pairs to a row, each row turned by 40 degrees
    rest, work = [], []

    def strand(x, y, d, ang, far):
        """How thick a thin filament is, as built below, so far from its Z disc and on this side: from its middle to the flat between two of its corners."""
        n, m = (22, 7) if far else (8, 6)
        rows_ = np.linspace(-Z_THICK * .22, THIN, n)
        i = int(np.clip(np.searchsorted(rows_, d) - 1, 0, n - 2))
        step, out = 2 * np.pi / m, []
        j = np.floor(ang / step)
        for k in (i, i + 1):
            r0, r1 = (R_THIN * (.82 + .18 * np.cos(2 * (q * step - rows_[k] / TWIST * np.pi - (x * .7 + y)))) if far else R_THIN * .92 for q in (j, j + 1))
            p, q = r0 * np.array([1, 0.]), r1 * np.array([np.cos(step), np.sin(step)])
            w = np.array([np.cos(ang - j * step), np.sin(ang - j * step)])
            out.append((p[0] * q[1] - p[1] * q[0]) / (w[0] * (q - p)[1] - w[1] * (q - p)[0]) * (.55 if k == n - 1 else 1))
        return mix(*out, (d - rows_[i]) / (rows_[i + 1] - rows_[i]))
    rows = np.linspace(BARE + 2.6, THICK - 3.2, 9)
    angles = np.radians(np.arange(30, 390, 60))
    for (x, y), out in zip(hexagon, outer):
        away = np.arctan2(y, x)
        for side in (1, -1):
            for i, h in enumerate(rows):
                for j in range(3):
                    a = np.radians(40 * i * side + 120 * j + 10)
                    for q in (-1, 1):
                        # at rest they lie back along the shaft, toward the middle
                        b = a + q * .36
                        o = np.array([np.cos(b), np.sin(b), 0])
                        seen = out and np.cos(b - away) > .1              # one looks at these from outside: rounder
                        glimpsed = .5 * A < np.hypot(x, y) and np.cos(b - away) > .33          # and at these between the outer ones
                        lie = np.array([[x, y, 0] + o * r + [0, 0, side * (h + z)] for r, z in ((R_SHAFT - .1, 2.9), (R_SHAFT + .9, 1.3), (R_SHAFT + 1.6, -1.0), (R_SHAFT + 1.5, -2.35))])
                        rest.append(pear(lie, 1.9, 5 if seen else 4 if glimpsed else 3, LYING if seen else LYING[::2]))
                        # at work they reach the nearest thin filament and hold on to it
                        t = angles[np.argmin(np.abs((angles - a + np.pi) % (2 * np.pi) - np.pi))]
                        o, k = np.array([np.cos(t), np.sin(t), 0]), np.array([-np.sin(t), np.cos(t), 0])
                        root = np.array([np.cos(mix(0, ((a - t + np.pi) % (2 * np.pi) - np.pi), .55) + t), np.sin(mix(0, ((a - t + np.pi) % (2 * np.pi) - np.pi), .55) + t), 0])
                        tx, ty = x + o[0] * A / np.sqrt(3), y + o[1] * A / np.sqrt(3)
                        z1 = side * (h + 1.0 + q * 1.35)                    # where it holds on, once the thin filaments have moved in
                        aim = np.array([-o[0], -o[1]]) * 3 + k[:2] * q * 1.0        # the two of a pair sit side by side on the thin filament
                        aim = aim / np.linalg.norm(aim)
                        ang = np.arctan2(-aim[1], -side * aim[0])
                        hold = np.array([tx, ty, z1]) + np.append(aim, 0) * (strand(tx, ty, Z_REST - SLIDE - abs(z1), ang, np.hypot(tx, ty) > 1.6 * A) - .25)
                        knee = np.array([x, y, 0]) + mix(root, o, .5) * (R_SHAFT + 1.7) + k * q * .9 + [0, 0, side * (h - 1.3 + q * 1.0)]
                        reach = np.array([np.array([x, y, 0]) + root * (R_SHAFT - .4) + [0, 0, side * (h - 1.6 + q * .8)], knee, hold + np.append(aim, 0) * 2.6 + [0, 0, side * -.5], hold])
                        work.append(pear(reach, 1.75, 6 if seen else 4 if glimpsed else 3, PEAR if seen else PEAR[1::2]))
    for name, group, l in (('heads-rest', HEADS_REST, rest), ('heads-work', HEADS_WORK, work)):
        v, f, w = gather(l)
        store.add(name, group, 'heads', v, f, None, None, normal=w)

    # thin filaments: two strings of beads wound about each other; from the square net at the Z disc into the hexagon
    for side, name in ((1, 'thin-filaments'), (-1, 'thin-filaments-lower')):
        l = []
        for (x, y), (nx, ny) in zip(thin, net):
            far = np.hypot(x, y) > 1.6 * A
            n, m = (22, 7) if far else (8, 6)
            d = np.linspace(-Z_THICK * .22, THIN, n)                          # it ends inside its cap in the Z disc
            t = ease(d, Z_THICK / 2, .4 * ALONG)
            line = np.stack([mix(nx, x, t), mix(ny, y, t), side * (Z_REST - d)], 1)
            ang = np.arange(m) / m * 2 * np.pi
            start = x * .7 + y
            lobes = R_THIN * (.82 + .18 * np.cos(2 * (ang[None] - d[:, None] / TWIST * np.pi - start))) if far else np.full((n, m), R_THIN * .92)
            lobes = lobes * np.where(np.arange(n) == n - 1, .55, 1)[:, None]
            v, f, w, uv = wrapped(line, np.stack([np.cos(ang)[None] * lobes, np.sin(ang)[None] * lobes], -1), d / TWIST + start / np.pi)
            l.append((v, f, w, uv))
        v, f, w = gather(l)
        store.add(name, WORK, 'thin', v, f, 0., w, np.concatenate([x[3] for x in l]), seamless(v, f), thin=.09, bend=.12)

    # Z discs: no plates, but where the thin filaments of two sarcomeres pass one another in a square net, tied by short slanting rods
    turn = np.array([[np.cos(.35), np.sin(.35)], [-np.sin(.35), np.cos(.35)]])
    other = (g @ turn)
    other = other[np.argsort(np.linalg.norm(other, axis=1))[:52]]
    for side, name in ((1, 'z-discs'), (-1, 'z-discs-lower')):
        l = []
        for x, y in other:
            h = np.array([-.62, -.5, 1.7, 1.78]) * Z_THICK
            v, f, w = sweep(np.stack([np.full(4, x), np.full(4, y), side * (Z_REST + h)], 1), circle(9 if np.hypot(x, y) > 1.45 * A else 6)[None] * (np.array([.72, 1, 1, .72]) * R_THIN * .88)[:, None, None])
            l.append((v, f, w))
        for x, y in net:
            for ox, oy in other[np.linalg.norm(other - [x, y], axis=1) < SQUARE * .75]:
                a, b = np.array([x, y, side * (Z_REST - .34 * Z_THICK)]), np.array([ox, oy, side * (Z_REST + .30 * Z_THICK)])
                if (rng.random() < .5):
                    a[2], b[2] = b[2], a[2]
                l.append(rod(a, b, .95))
                                                                            # a collar of the disc round every thin end
            l.append(sweep(np.array([[x, y, side * (Z_REST + k)] for k in np.array([-.52, -.44, .44, .52]) * Z_THICK]), circle(9 if np.hypot(x, y) > 1.45 * A else 7)[None] * (np.array([.86, 1.15, 1.15, .86]) * R_THIN)[:, None, None]))
        v, f, w = gather(l)
        store.add(name, WORK, 'zdisc', v, f, None, None, thin=.02)

    # M line: five levels of fine rods, the inner three stronger, from shaft to shaft
    l = []
    for a in range(len(hexagon)):
        for b in range(a):
            if np.linalg.norm(hexagon[a] - hexagon[b]) < 1.05 * A:
                for k in range(5):
                    p, q = np.append(hexagon[a], 0), np.append(hexagon[b], 0)
                    d = unit(q - p)
                    line = np.array([p + d * (R_SHAFT - .1), q - d * (R_SHAFT - .1)]) + [0, 0, (k - 2) * (M_THICK - 1.0) / 4]
                    r = .56 if k in (1, 2, 3) else .40
                    l.append(rod(*line, r))
    for x, y in hexagon:
        for k in range(5):
            l.append(sweep(np.array([[x, y, (k - 2) * (M_THICK - 1.0) / 4 + d] for d in (-.36, .36)]), circle(9)[None] * R_SHAFT * 1.10 * np.ones((2, 1, 1))))
    v, f, w = gather(l)
    store.add('m-line', REST, 'mline', v, f, None, None, thin=.08, bend=.08)

    # titin: a spring from the Z disc to the tip of the thick filament, then straight along it to the M line; six to a half on the middle one, one on the others
    springs, straight = {1: [], -1: []}, []
    top = Z_REST - Z_THICK / 2 - .1
    for (x, y) in hexagon:
        middle = np.hypot(x, y) < 1
        for side in (1, -1):
            for k in range(6 if middle else 1):
                a = np.radians(60 * k + 30) if middle else np.arctan2(y, x) + (.35 if side > 0 else -.35)
                o = np.array([np.cos(a), np.sin(a), 0])
                turns = 7
                u = np.linspace(0, 1, turns * 9 + 1)
                h = THICK - .2 + u * (top - THICK + .2)
                r = 1.75 * ease(u, 0, .05) * (1 - ease(u, .95, 1))
                at = np.array([x, y, 0]) + o * mix(R_SHAFT * .30 + .9, 5.2, ease(u, 0, .12))[:, None]
                line = at + np.stack([r * np.cos(u * turns * 2 * np.pi), r * np.sin(u * turns * 2 * np.pi), side * h], 1)
                springs[side].append(sweep(line, circle(3)[None] * .52 * np.ones((len(u), 1, 1))))
                z = np.array([THICK, THICK * .97, THICK * .9, THICK * .8, THICK * .5, BARE, 1.0])
                d = np.array([R_SHAFT * .30 + .9, R_SHAFT * .7, R_SHAFT * .95, R_SHAFT + .12, R_SHAFT + .12, R_SHAFT + .2, R_SHAFT + .3])
                straight.append(sweep(np.array([x, y, 0]) + o * d[:, None] + np.stack([0 * z, 0 * z, side * z], 1), circle(4)[None] * .55 * np.ones((len(z), 1, 1))))
    for name, group, l in (('titin-upper', WORK, springs[1]), ('titin-lower', WORK, springs[-1]), ('titin', REST, straight)):
        v, f, w = gather(l)
        store.add(name, group, 'titin', v, f, None, None)
    return {'foot': THICK - .2, 'share': (top - THICK + .2 - SLIDE) / (top - THICK + .2)}


if __name__ == '__main__':
    s = Store()
    print(build(s), 'thin', len(thin), 'thick', len(hexagon), 'slide', round(SLIDE, 2))
    s.save('sarcomere')
