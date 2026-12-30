"""One bundle of fibers, 190 times enlarged, cut like a rope: fibers of unequal width, their sheath turned down in front, capillaries, a muscle spindle. Middle at z 0, seen from -y."""
from common import *
from cells import rounded, tiles
from sarcomere import circle, gather, sweep

MAG = 190.
R, LOW, HIGH = 1.2 * MAG / 2, -115., 115.                                   # radius with its sheath
SHEATH, CAP = 7.5e-3 * MAG, 1.18                                            # thickness of the sheath, radius of a capillary as drawn (0.57 would be true)
SPINDLE, R_SPIN = np.array([54., -73.]), .15 * MAG / 2
rng = np.random.default_rng(11)
front = lambda a: .5 + .5 * np.cos(a + np.pi / 2)
FOLD = lambda a: 88 - 128 * front(a) ** 2.1 + 5 * np.sin(3 * a + 1) + 2 * np.sin(7 * a)     # how high the sheath still stands
ROUND = lambda a: R * (.985 + .012 * np.cos(4 * a + 1) + .018 * np.cos(3 * a))


def build(store, group='The bundle, enlarged', fine=True):
    """fine: False for the small copy beside the next step."""
    a = np.linspace(0, 2 * np.pi, 181)[:-1]
    rim = np.stack([np.cos(a), np.sin(a)], 1) * (ROUND(a) - SHEATH - .8)[:, None]
    cells, spots = tiles(rim, 146, 21, .82, 1.18, (.42, .5, .8), 10.6, 14, [(*SPINDLE, R_SPIN + 1.6)])
    reach = np.linalg.norm(spots, axis=1)
    near = np.linalg.norm(spots - SPINDLE, axis=1)
    TOP = {}
    l, ends = [], []
    for i, (c, _, _) in enumerate(cells):
        o = rounded(c, 2) if fine else c
        m, n = o.mean(0), len(o)
        ang = np.arctan2(m[1], m[0])
        out = reach[i] > R - 33 or near[i] < R_SPIN + 14
        top = 84 + 12 * noise(m[None], 60, 9)[0] + rng.uniform(-9, 11) + (rng.uniform(6, 20) if rng.random() < .2 else 0) - (26 * ease(-m[1], 55, 100) * ease(np.abs(m[0] + 34), 60, 10) if m[1] < 0 else 0)
        TOP[i] = top = min(top, 114)
        low = LOW if out else top - 60
        h = np.append(np.arange(low, top - 6, 21 if out else 30) if fine else [low], [top - 1.2])
        s = 1 + .035 * noise(np.stack([h / 40, 0 * h + i * 2.7], 1), 1, 4)
        bow = np.stack([.9 * noise(np.stack([h / 60, 0 * h + i * 3.3], 1), 1, 5), .9 * noise(np.stack([h / 60, 0 * h + i * 1.9], 1), 1, 6)], 1) * ease(h, LOW, LOW + 30)[:, None]
        p = np.concatenate([(m + bow)[:, None] + (o - m)[None] * s[:, None, None], np.repeat(h[:, None, None], n, 1)], -1)
        slope = rng.normal(0, .10, 2)
        p[-1, :, 2] += (o - m) @ slope
        k = len(h) * n
        l.append((p.reshape(-1, 3), rings(p), np.tile([[0, 0, 1.]], (k, 1))))
        q = p[-1]
        k = 3 if fine else 1
        e = np.vstack([q, mix(q, q.mean(0), .13) + [0, 0, 1.0], mix(q, q.mean(0), .55) + [0, 0, 1.55]][:k] + [[q.mean(0) + [0, 0, 1.7]]])
        x, y = np.arange(n), (np.arange(n) + 1) % n
        t = np.concatenate([rings(e[:k * n].reshape(k, n, 3)), np.stack([x + (k - 1) * n, y + (k - 1) * n, np.full(n, k * n)], 1)])
        ends.append((e, t, np.tile([[0, 0, 1.]], (len(e), 1))))
    v, f, w = gather(l)
    store.add('fascicles', group, 'fibers', v, f, .13 + .12 * noise(v / [1, 1, 5], 6, 2), w, thin=.16, bend=.10)
    v, f, w = gather(ends)
    store.add('fascicles', group, 'fibercut', v, f, .14 + .14 * noise(v, 5, 3), w, thin=.10, bend=.10)
    n = 80
    a = np.arange(n) / n * 2 * np.pi
    d = np.stack([np.cos(a), np.sin(a)], 1) * (ROUND(a) - 1)[:, None]
    v = np.vstack([np.c_[d, np.full(n, LOW + .4)], [[0, 0, LOW + .4]]])
    store.add('fascicles', group, 'fibercut', v, np.stack([(np.arange(n) + 1) % n, np.arange(n), np.full(n, n)], 1), .6, np.array([0, 0, 1.]))

    sheath(store, group)
    if not fine:
        line = np.array([[*SPINDLE, h] for h in (LOW, LOW + 1, 93, 94)])
        store.add('muscle-spindle', group, 'capsule', *sweep(line, circle(14)[None] * R_SPIN * np.array([.95, 1, 1, .9])[:, None, None])[:2])
        return cells, TOP

    # capillaries: long lines in the furrows between the fibers one sees, with short links across
    ring = []
    for i in range(len(cells)):
        if reach[i] > R - 26:
            ring.append((np.arctan2(spots[i][1], spots[i][0]), i))
    ring.sort()
    lines, l = [], []
    dense = np.concatenate([even_line(rounded(cells[i][0], 2)) for _, i in ring])
    seen = np.degrees(np.arctan2(dense[:, 1], dense[:, 0]))

    def skin_at(deg_, extra=0.):
        """How far out the fibers reach in this direction."""
        d = np.array([np.cos(np.radians(deg_)), np.sin(np.radians(deg_))])
        s = dense @ d
        side = np.abs(dense @ np.array([-d[1], d[0]]))
        return np.max(np.where(side < CAP * .9, s + np.sqrt(np.maximum(CAP ** 2 - side ** 2, 0)), 0)) + extra
    for q in range(len(ring)):
        a0, a1 = ring[q][0], ring[(q + 1) % len(ring)][0]
        if a1 < a0:
            continue
        mid_ = np.degrees((a0 + a1) / 2)
        cand = np.arange(mid_ - 6, mid_ + 6, .5)
        best = cand[np.argmin([skin_at(c) for c in cand])]                  # the furrow
        if -168 < best < -12 and not -66 < best < -40 and all(abs(best - d) > 5 for d in lines):
            lines.append(best)
    top_at = lambda d: min(TOP[i] for _, i in sorted(ring, key=lambda x: abs(np.degrees(x[0]) - d))[:2])
    for d in lines:
        low = FOLD(np.radians(d)) - 20
        h = np.linspace(max(low, LOW), top_at(d) - 3, 26)
        swing = 1.5 * noise(np.stack([h / 17, 0 * h + d], 1), 1, 12)
        line = np.array([[np.cos(np.radians(d + s)) * skin_at(d + s, .1), np.sin(np.radians(d + s)) * skin_at(d + s, .1), z] for s, z in zip(swing, h)])
        line[:, :2] = smoothed(line[:, :2], 1)
        l.append((*sweep(line, circle(7)[None] * CAP * np.ones((26, 1, 1))), h))
    for d0, d1 in zip(lines, lines[1:]):
        if d1 - d0 > 17:
            continue
        lo, hi = max(FOLD(np.radians(d0)), FOLD(np.radians(d1)), LOW) - 5, min(top_at(d0), top_at(d1)) - 12
        for z in np.arange(lo + rng.uniform(4, 20), hi, rng.uniform(30, 46)):
            dz = rng.uniform(-13, 13)
            t = np.linspace(0, 1, 13)
            s0, s1 = (1.5 * noise(np.array([[z / 17, d0], [(z + dz) / 17, d1]]), 1, 12))
            e = mix(d0 + s0, d1 + s1, t)
            line = np.array([[np.cos(np.radians(x)) * skin_at(x, .25), np.sin(np.radians(x)) * skin_at(x, .25), z + dz * ease(y, 0, 1) + 2.0 * np.sin(np.pi * y)] for x, y in zip(e, t)])
            line[:, :2] = smoothed(line[:, :2], .8)
            l.append((*sweep(line, circle(7)[None] * CAP * .92 * np.ones((13, 1, 1))), line[:, 2]))
    v, f, w = gather(l)
    store.add('muscle-capillaries', group, 'capillary', v, f, np.clip(.5 + v[:, 2] / 130, 0, 1), w, thin=.10, bend=.12)

    spindle(store, group)
    return cells, TOP


def spindle(store, group):
    """A capsule in layers like an onion, opened in front; clear space; ten thin fibers of very unequal width; nerve endings wound unevenly round the two thickest."""
    c0, o = np.r_[SPINDLE, 0], unit(np.r_[SPINDLE, 0])
    face = np.arctan2(SPINDLE[1], SPINDLE[0])
    for k in range(4):
        r, half, top, bot, end = R_SPIN - .15 - k * 1.05, np.radians(66 - 9 * k), 66 - 5 * k, -42 + 9 * k, 97 - 6 * k      # each layer is opened a little less than the one outside it

        def at(p):
            """Angle from the front and height -> where that is, and how far inside the window (above 0) it lies."""
            t, h = p[:, 0], p[:, 1]
            q = 1 - (t / half) ** 2 - np.where(h > 12, (h - 12) / (top - 12), (h - 12) / (bot - 12)) ** 2
            rr = r * (1 + .03 * np.sin(3 * t + k) + .025 * noise(np.stack([h / 34, 0 * h + k], 1), 1, 3)) + 1.5 * np.exp(-(np.minimum(q, 0) / .55) ** 2)     # its rim stands off a little
            return np.stack([c0[0] + rr * np.cos(t + face), c0[1] + rr * np.sin(t + face), h], 1), q
        h = np.unique(np.concatenate([np.linspace(LOW, bot - 8, 5), np.linspace(bot - 8, top + 8, 40), np.linspace(top + 8, end, 5)]))
        t = np.linspace(-np.pi, np.pi, 73)
        P = np.stack(np.meshgrid(t, h), -1).reshape(-1, 2)
        v, f = window(P, rings(np.zeros((len(h), 73, 1)), wrap=False), at, .62)
        store.add('muscle-spindle', group, 'capsule', v, f, None, None, thin=.10, bend=.12)
    widths = np.array([4.7, 4.0, 3.5, 3.0, 2.6, 2.3, 2.0, 1.8, 1.6, 1.5])
    side = np.array([-o[1], o[0], 0])                                       # across, as one looks into the window
    spots = np.array([(-3.7, 2.4), (3.6, 2.6), (-5.6, -2.5), (-1.5, -2.0), (2.0, -1.8), (5.4, -1.7), (.1, -5.0), (-3.4, -5.6), (3.4, -4.9), (0, 1.2)])     # across, out
    lines = []
    for i, ((x, y), w) in enumerate(zip(spots, widths)):
        h = np.linspace(LOW + .5, [101, 97, 103, 95, 99, 104, 96, 100, 94, 98][i], 26)
        line = c0 + x * side + y * o + np.stack([.25 * np.sin(h / 23 + i), .25 * np.sin(h / 19 + 2 * i), h], 1)
        lines.append(line)
    fat = lambda h: 1 + .22 * np.exp(-((h - 12) / 17) ** 2)                 # a little thicker where the nerve holds them
    v, f, w = gather([sweep(l, circle(9)[None] * (d / 2 * (fat(l[:, 2]) if i < 2 else 1 + 0 * l[:, 2]))[:, None, None]) for i, (l, d) in enumerate(zip(lines, widths))])
    store.add('muscle-spindle', group, 'thinfiber', v, f, .15, w, thin=.05, bend=.25)
    l = []
    for i, (h0, h1, turns) in enumerate(((-11, 36, 6.5), (-6, 33, 5.2))):
        u = np.linspace(0, 1, 130)
        h = mix(h0, h1, u) + 1.3 * np.sin(u * 17 + 2 * i)                   # uneven, as in people
        ang = u * turns * 2 * np.pi + .5 * np.sin(u * 23 + i)
        thick = .46 + .20 * np.maximum(np.sin(u * 41 + 3 * i), 0) ** 3 + .10 * np.sin(u * 11)
        hub = np.array([np.interp(h, lines[i][:, 2], lines[i][:, j]) for j in (0, 1)]).T
        r = widths[i] / 2 * fat(h) + thick * .8
        coil = np.stack([hub[:, 0] + r * np.cos(ang), hub[:, 1] + r * np.sin(ang), h], 1)
        l.append(sweep(coil, circle(6)[None] * thick[:, None, None]))
        front = np.argmin(np.abs(u - (.55 if i else .62)) - ((coil - c0) @ o) * .05)
        l.append(sweep(smooth_path(np.array([coil[front], coil[front] + o * 3.4 + [0, 0, 1.5], c0 + o * 13 + side * (.5 - i) + [0, 0, 27 + 2 * i], c0 + o * 19 + side * 3 + [0, 0, 31]]), 24), circle(7)[None] * np.linspace(.5, .85, 24)[:, None, None]))
    l.append(sweep(smooth_path(np.array([c0 + o * 18 + side * 2.4 + [0, 0, 30.4], c0 + o * 23 + side * 7 + [0, 0, 34], c0 + o * 27 + side * 17 + [0, 0, 41], c0 + o * 27 + side * 30 + [0, 0, 52]]), 30), circle(8)[None] * np.linspace(1.0, 1.25, 30)[:, None, None]))
    v, f, w = gather(l)
    store.add('muscle-spindle', group, 'nerve', v, f, None, None, thin=.05, bend=.2)


def window(P, f, at, thick):
    """A sheet given over a flat grid (P), without the part where at(P)[1] > 0: a closed skin, `thick` strong."""
    q = at(P)[1]
    pts, cut, out = list(P), {}, []

    def edge(a, b):
        k = (min(a, b), max(a, b))
        if k not in cut:
            cut[k] = len(pts); pts.append(mix(P[a], P[b], q[a] / (q[a] - q[b])))
        return cut[k]
    for t in f:
        on = [q[i] <= 0 for i in t]
        poly = []
        for i in range(3):
            j = (i + 1) % 3
            if on[i]:
                poly.append(t[i])
            if on[i] != on[j]:
                poly.append(edge(t[i], t[j]))
        out += [(poly[0], poly[i], poly[i + 1]) for i in range(1, len(poly) - 1)]
    v, f = at(np.array(pts))[0], np.array(out)
    _, first, back = np.unique(np.round(v / 1e-5).astype(np.int64), axis=0, return_index=True, return_inverse=True)     # the seam at its back
    v, f = v[first], back.reshape(-1)[f]
    n = normals(v, f)
    k = len(v)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    rim = e[~np.isin(e[:, 1] * k + e[:, 0], e[:, 0] * k + e[:, 1])]
    out = n[:, :2] @ unit(SPINDLE) * ((v[:, :2] - SPINDLE) @ unit(SPINDLE))
    turn = out[np.abs(out) > 1].mean() < 0
    v = np.concatenate([v, v - n * thick * (-1 if turn else 1)])
    f = np.concatenate([f, f[:, ::-1] + k, np.stack([rim[:, 1], rim[:, 0], rim[:, 0] + k], 1), np.stack([rim[:, 1], rim[:, 0] + k, rim[:, 1] + k], 1)])
    f = f[:, ::-1] if turn else f
    use, back = np.unique(f, return_inverse=True)
    return v[use], back.reshape(-1, 3)


def sheath(store, group):
    """A sleeve, slit in front and turned down there like a collar."""
    n = 170
    a = np.arange(n) / n * 2 * np.pi
    fold, r0 = FOLD(a), ROUND(a)
    turn = ease(front(a), .30, .62)                                         # how much of it is turned over: behind it just ends
    rows = []
    for t in np.linspace(0, 1, 26):
        z = mix(LOW, fold - 3, t)
        rows.append((r0 + .8 * noise(np.stack([np.cos(a) * 60, np.sin(a) * 60, z / 2], 1), 17, 3), z))
    for s in np.linspace(.35, np.pi, 7):
        rows.append((r0 + 4.2 * (1 - np.cos(s)) * turn, fold - 3 + 3.4 * np.sin(s)))
    long_ = (34 + 7 * np.sin(5 * a + .4) + 4 * np.sin(11 * a)) * turn
    for t in np.linspace(.12, 1, 8):
        rows.append((r0 + turn * (8.4 + 5.5 * t + 2.6 * np.sin(9 * a + 1) * t), fold - 3 - long_ * t))
    P = np.array([np.stack([np.cos(a) * r, np.sin(a) * r, z], 1) for r, z in rows])
    P[:, :, 2] = np.maximum(P[:, :, 2], LOW)
    m = normals(P.reshape(-1, 3), rings(P)).reshape(P.shape)
    m = m if (m[3, :, :2] * P[3, :, :2]).sum() > 0 else -m
    m = smoothed(smoothed(m, 1, 0), 1, 1, wrap=True); m = unit(m)
    Q = P - m * SHEATH
    v = np.concatenate([P.reshape(-1, 3), Q.reshape(-1, 3)])
    f = rings(P)
    f = f if np.einsum('ij,ij->', np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), m.reshape(-1, 3)[f[:, 0]]) > 0 else f[:, ::-1]
    k = P.shape[0] * n
    i, j = np.arange(n), (np.arange(n) + 1) % n
    e = k - n
    f = np.concatenate([f, f[:, ::-1] + k, np.stack([j, i, i + k], 1), np.stack([j, i + k, j + k], 1), np.stack([i + e, j + e, j + e + k], 1), np.stack([i + e, j + e + k, i + e + k], 1)])
    w = np.gradient(P, axis=0).reshape(-1, 3)
    w = unit(w + 1e-6)
    store.add('fascicles', group, 'perimysium', v, f, .26 + .20 * noise(v, 22, 5), np.concatenate([w, w]), thin=.24, bend=.08)


def even_line(p, n=40):
    q = np.vstack([p, p[:1]])
    s = run(q)
    return np.stack([np.interp(np.arange(n) / n * s[-1], s, q[:, k]) for k in (0, 1)], 1)


if __name__ == '__main__':
    s = Store()
    build(s)
    s.save('bundle')
