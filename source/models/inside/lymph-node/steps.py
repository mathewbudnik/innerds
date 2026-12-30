"""The two enlarged steps, in millimeters of the page: one follicle cut open, and a stretch of a lymph vessel with its valve, open and shut.

    python3 models/inside/lymph-node/steps.py       writes tmp/shape-steps.npz

The follicle is about 215 times as large as in life (.55 mm wide), but its cells are drawn two to three times too large beside it, or no one would see them;
the vessel is 1 = .25 mm wide in life."""
import json, sys
import numpy as np
from mesh import TMP, ease, facing, march, noise, run, smooth_line, thin, tube, unit
from shape import Shapes, crumbs
import valve
sys.path.insert(0, __file__.rsplit('/', 2)[0])
from shapes import layer

R = np.random.default_rng(3)
WIDE, TALL = 59., 66.                                                        # half of 118 by 132: .55 by .61 mm
C, CW, CT = np.array([0, 0, -5.]), 33., 40.                                  # the germinal center: .31 by .37 mm; mantle .14 thick above, .10 below


def outer(p):
    z = p[..., 2] / TALL
    w = WIDE * (1 + .10 * z - .05 * z * z) * (1 + .02 * noise(p, 40, 1))
    s = np.hypot(p[..., 0], p[..., 1])
    q = np.hypot(s / w, z)
    return q * (q - 1) / np.hypot(s / w / w, z / TALL).clip(1e-3)


def center(p):
    d = p - C
    s = np.hypot(d[..., 0], d[..., 1])
    q = np.hypot(s / CW, d[..., 2] / CT)
    return q * (q - 1) / np.hypot(s / CW ** 2, d[..., 2] / CT ** 2).clip(1e-3) + 1.2 * noise(p, 14, 2)


border = lambda p: p[..., 2] - C[2] - 1.0 + .004 * (p[..., 0] ** 2 + p[..., 1] ** 2) - 2.2 * noise(p, 18, 3)     # above 0 the light zone
SUNK = {'mantle-zone': 1.4, 'dark-zone': 1.8, 'light-zone': 6.5}


def zone_of(p):
    return np.where(outer(p) > 0, '', np.where(center(p) > 0, 'mantle-zone', np.where(border(p) > 0, 'light-zone', 'dark-zone')))


def ball(c, r, up, sides=8, rings=2):
    """A cell: the part of a small ball that looks toward `up`."""
    e1 = unit(np.cross(up, [.3, .9, .2]))
    e2 = np.cross(up, e1)
    a = np.arange(sides) / sides * 2 * np.pi
    t = np.linspace(np.radians(100), 0, rings + 1)[:-1]
    n = [np.cos(x) * up + np.sin(x) * (np.cos(b) * e1 + np.sin(b) * e2) for i, x in enumerate(t) for b in a + i * np.pi / sides] + [up]
    n = np.array(n)
    f = [t for i in range(rings - 1) for j in range(sides) for t in ((i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + j), (i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j))]
    f += [((rings - 1) * sides + j, (rings - 1) * sides + (j + 1) % sides, rings * sides) for j in range(sides)]
    return c + n * r, np.array(f), n


def pour(cells, sides=8, rings=2):
    vs, fs, ns, at = [], [], [], 0
    for c, r, up in cells:
        v, f, n = ball(np.asarray(c, float), r, up, sides, rings)
        a, b, d = v[f[0]]
        if np.cross(b - a, d - a) @ n[f[0]].mean(0) < 0:
            f = f[:, ::-1]
        vs.append(v); fs.append(f + at); ns.append(n); at += len(v)
    return tuple(map(np.concatenate, (vs, fs, ns)))


def scatter(sample, gap, tries=30000):
    """Spots at least `gap` apart; sample gives candidates."""
    out = np.empty((0, 3))
    for p in sample(tries):
        if len(out) == 0 or ((out - p) ** 2).sum(1).min() > gap * gap:
            out = np.concatenate([out, p[None]])
    return out


def follicle(out):
    h = .8
    lo = np.array([-64., 0, -70])
    n = np.array([162, 81, 176])
    g = lo + h * np.stack(np.meshgrid(*map(np.arange, n), indexing='ij'), -1)
    o, c, b = outer(g), center(g), border(g)
    bodies = {'mantle-zone': np.maximum(o, -c), 'dark-zone': np.maximum(c - .3, b), 'light-zone': np.maximum(c - .3, -b)}
    for part, tissue in (('mantle-zone', 'mantle'), ('dark-zone', 'dark zone'), ('light-zone', 'light zone')):
        a = np.maximum(bodies[part], SUNK[part] - g[..., 1]).astype(np.float32)
        a = np.concatenate([np.full((n[0], 1, n[2]), 9, np.float32), a], 1)
        v, f = march(a)
        v[:, 1] -= 1
        v = lo + h * v
        m = facing(v, f)
        v, f, m = thin(v, f, m, .2, .5)
        out.add(part, tissue, v, f, m)
    # ---- cells on the cut
    up = np.array([0, -1., 0])
    plane = lambda k: np.stack([R.uniform(-63, 63, k), np.zeros(k), R.uniform(-68, 68, k)], 1)
    for part, tissue, gap, size, depth, k in (('mantle-zone', 'mantle cell', 3.35, (1.5, 1.85), 1.0, 40000), ('dark-zone', 'dark cell', 4.1, (1.95, 2.4), 1.2, 16000), ('light-zone', 'light cell', 6.4, (2.1, 2.7), 5.2, 9000)):
        p = scatter(plane, gap, k)
        inside = zone_of(p) == part
        p = p[inside]
        edge = np.minimum(-outer(p), abs(center(p)))
        p = p[edge > (.6 if part == 'mantle-zone' else 1.4)]
        r = R.uniform(*size, len(p))
        p[:, 1] = depth + R.uniform(-.5, .7, len(p)) + (R.uniform(-1.5, 1.5, len(p)) if part == 'light-zone' else 0)
        out.add(part, tissue, *pour([(q, s, up) for q, s in zip(p, r)], *((10, 2) if part == 'mantle-zone' else (14, 3))))
        print(part, len(p), 'cells on the cut')
    # ---- and on the outside, as far back as one sees
    def rim(k):
        a, t = R.uniform(0, 2 * np.pi, k), R.uniform(0, .36, k)
        d = np.stack([np.cos(a) * np.cos(t), np.sin(t), np.sin(a) * np.cos(t)], 1) * [WIDE, WIDE, TALL]
        for _ in range(8):
            e = np.stack([outer(d + x) - outer(d - x) for x in np.eye(3) * .5], -1)
            d = d - outer(d)[:, None] * e / (e ** 2).sum(-1, keepdims=True)
        return d[d[:, 1] > 1.2]
    p = scatter(rim, 4.0, 14000)
    e = unit(np.stack([outer(p + x) - outer(p - x) for x in np.eye(3) * .5], -1))
    out.add('mantle-zone', 'mantle cell', *pour([(q - m * .5, s, m) for q, s, m in zip(p, R.uniform(1.5, 1.85, len(p)), e)], 6))
    print('cells on the outside', len(p))
    # ---- the net of follicular dendritic cells in the light zone
    spots = scatter(lambda k: np.stack([R.uniform(-30, 30, k), R.uniform(.5, 4.5, k), R.uniform(-4, 36, k)], 1), 10.5, 4000)
    spots = spots[(zone_of(spots * [1, 0, 1]) == 'light-zone') & (center(spots * [1, 0, 1]) < -3.2)]
    dist = np.linalg.norm(spots[:, None] - spots[None], axis=2)
    vs, fs, ns, at = [], [], [], 0

    def put(v, f, m):
        nonlocal at
        vs.append(v); fs.append(f + at); ns.append(m); at += len(v)

    arm = lambda a, b, r0, r1, bow, thick: put(*tube(smooth_line([a, (a + b) / 2 + bow, b], 1.6), np.interp(np.linspace(0, 1, len(smooth_line([a, (a + b) / 2 + bow, b], 1.6))), [0, .15, .5, .85, 1], np.array([r0, .62, .34, .62, r1]) * thick), 6))
    for i in range(len(spots)):
        for j in np.argsort(dist[i])[1:6]:
            if (i < j or i not in np.argsort(dist[j])[1:6]) and dist[i, j] < 19:
                arm(spots[i], spots[j], 1.2, 1.2, R.normal(size=3) * [1.9, .8, 1.9], R.uniform(.55, 1.25))
        for _ in range(5):                                                   # free twigs that fork off
            d = unit(R.normal(size=3) * [1, .25, 1])
            q = spots[i] + d * R.uniform(5, 8)
            if zone_of((q * [1, 0, 1])[None])[0] == 'light-zone' and .2 < q[1] < 6:
                w = smooth_line([spots[i], (spots[i] + q) / 2 + R.normal(size=3) * 1.3, q], .9)
                put(*tube(w, np.interp(np.linspace(0, 1, len(w)), [0, .3, 1], [.75, .36, .05]), 5, caps=(False, True)))
        t = np.linspace(-1, 1, 7)
        axis = unit(R.normal(size=3) * [1, .2, 1])
        put(*tube(spots[i] + axis * t[:, None] * 2.5, 1.7 * np.sqrt(1.02 - t ** 2), 8))
    out.add('dendritic-cells', 'net', *map(np.concatenate, (vs, fs, ns)))
    print('dendritic cells', len(spots))


def valves(out, W=24., apart=33.):
    """The wall is whole behind; in front it is cut away above the line where the front cusp grows into it, so that one looks onto both cusps and the slot between them."""
    thick = .10
    t = np.concatenate([np.linspace(-.75, 0, 5)[:-1], np.linspace(0, valve.LONG, 29), np.linspace(valve.LONG, 6.45, 5)[1:]])
    a = np.linspace(0, np.pi, 23)
    edge = valve.FIXED * (1 - np.sin(a) ** .75) + .10                        # how high the wall in front still stands
    mid = (t[0] + t[-1]) / 2
    quad = lambda i: np.concatenate([np.stack([i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()], 1), np.stack([i[:-1, :-1].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()], 1)])
    for side, slot, cusps in ((-1, valve.SLOT, 'valve-cusps'), (1, .02, 'valve-cusps-shut')):
        place = lambda x, y, z: np.stack([x * W + side * apart, y * W, (z - mid) * W], -1)
        back = np.repeat(t[:, None], len(a), 1)
        front = t[0] + (edge - t[0]) * np.linspace(0, 1, 11)[:, None]
        for rows, way in ((back, 1), (front, -1)):
            r = valve.wall(rows)
            inner, outer_ = (place((r + e) * np.cos(a), way * (r + e) * np.sin(a), rows) for e in (0, thick))
            f = quad(np.arange(rows.size).reshape(rows.shape))
            axis = place(0 * rows, 0 * rows, rows).reshape(-1, 3)
            for p, tissue, sign in ((inner, 'lining', -1), (outer_, 'vessel wall', 1)):
                v = p.reshape(-1, 3)
                m = facing(v, f)
                turn = np.sign((m * (v - axis)).sum(1).mean()) != sign
                fibre = np.stack([-np.sin(a) + 0 * r, way * np.cos(a) + 0 * r, 0 * r], -1).reshape(-1, 3)
                out.add('valve-wall', tissue, v, f[:, ::-1] if turn else f, -m if turn else m, second=None if tissue == 'lining' else np.zeros(len(v)), fibre=None if tissue == 'lining' else fibre)
            cuts = [(inner[0], outer_[0], [0, 0, -1])]                       # the cut edges: the two ends, and round the window in front
            if way > 0:
                up = t >= edge[0] - .22
                cuts += [(inner[-1], outer_[-1], [0, 0, 1]), (inner[up, 0], outer_[up, 0], [0, -1, 0]), (inner[up, -1], outer_[up, -1], [0, -1, 0])]
            else:
                cuts += [(inner[-1], outer_[-1], [0, 0, 1])]
            for p, q, to in cuts:
                v = np.stack([p, q]).reshape(-1, 3)
                g = quad(np.arange(len(v)).reshape(2, -1))
                m = facing(v, g)
                if (m @ np.array(to)).mean() < 0:
                    g, m = g[:, ::-1], -m
                out.add('valve-wall', 'wall cut', v, g, m)
        for k in (-1, 1):
            g = valve.cusp(slot, 13, 29)
            p = place(g[..., 0], k * g[..., 1], g[..., 2])
            idx = quad(np.arange(13 * 29).reshape(13, 29))
            m = facing(p.reshape(-1, 3), idx)
            e = .014 * W
            b = layer(idx, p.reshape(-1, 3) + m * e, p.reshape(-1, 3) - m * e)
            out.add(cusps, 'cusp', b['v'], b['f'], b['normal'])


if __name__ == '__main__':
    s = Shapes('steps')
    follicle(s)
    valves(s)
    s.save()
