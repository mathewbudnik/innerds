"""One muscle fiber, 2,300 times enlarged: the membrane turned back like a sleeve, nuclei just under it, end plates with their nerve fiber, and inside it the rods. Middle at z 0, seen from -y."""
from common import *
from cells import rounded, tiles
from sarcomere import circle, gather, seamless, sweep, wrapped

UM = 2300 / 1000.
R, STRIPE = 87 * UM / 2, 3.58 * UM                                          # radius of the fiber, height of one stripe
LOW, HIGH = -112., 116.
rng = np.random.default_rng(2)
deg = np.radians


def girth(a):
    """The fiber's section: round with a hint of five sides (a in radians, -90 degrees in front)."""
    return R * (.985 + .022 * np.cos(5 * a + .6) + .012 * np.cos(3 * a + 2))


front = lambda a: .5 + .5 * np.cos(a + np.pi / 2)                           # 1 in front, 0 behind
FOLD = lambda a: 44 - 46 * front(a) ** .8 + 3.5 * np.sin(4 * a + 1)         # where the membrane is turned back
NUCLEI = [(-127, 60), (-97, 34), (-67, 46), (-36, 26), (-4, 68), (-156, 74), (24, 54), (-75, -96), (-22, -36), (-152, -30), (54, 16), (92, 70), (130, 8), (165, 56), (112, -66)]     # angle, height; 15 on 0.1 mm of fiber
PLATES = [(-110, -62), (-96, -80), (-88, -56), (-72, -72)]                  # the whole group 83 mm = 36 micrometers across


def coin(p, h, seed):
    """One patch of the end plate, 8 micrometers across: the nerve's end as a flat button of soft lobes on the membrane. p, h: where, as angle and height."""
    r = np.random.default_rng(seed + 20)
    n = 6
    a = np.arange(n) / n * 2 * np.pi + r.uniform(0, 1) + r.normal(0, .12, n)
    c = np.vstack([[0, 0], np.stack([np.cos(a), np.sin(a)], 1) * r.uniform(4.6, 5.8, n)[:, None]])
    big = np.append(4.2, r.uniform(2.9, 3.6, n))
    lump = lambda q: .16 * np.log(np.exp((1 - ((q[..., None, :] - c) ** 2).sum(-1) / big ** 2) / .16).sum(-1))
    t = np.arange(36) / 36 * 2 * np.pi
    way = np.stack([np.cos(t), np.sin(t)], 1)
    reach = np.linspace(0, 12, 240)
    rim = np.array([reach[np.argmax(lump(reach[:, None] * w) < 0)] for w in way])
    s = np.array([1.05, 1.0, .97, .9, .78, .6, .4, .2])
    q = (s[:, None] * rim)[..., None] * way
    up = np.sqrt(np.clip(lump(q), 0, None)) * 2.1 + np.where(s > 1, -1.4, -.55)[:, None]
    q, up = np.vstack([q.reshape(-1, 2), [[0, 0]]]), np.append(up.reshape(-1), np.sqrt(lump(np.zeros(2))) * 2.1 - .55)
    b = deg(p) + q[:, 0] / R
    rr = girth(b) + up
    v = np.stack([np.cos(b) * rr, np.sin(b) * rr, h + q[:, 1]], 1)
    i, j, k = np.arange(36), (np.arange(36) + 1) % 36, 7 * 36
    return v, np.concatenate([rings(np.zeros((8, 36, 1))), np.stack([i + k, j + k, np.full(36, k + 36)], 1)])


def build(store, group='One fiber', fine=True):
    """fine: False for the small copy beside the next step."""
    a = np.linspace(0, 2 * np.pi, 181)[:-1]
    rim = np.stack([np.cos(a), np.sin(a)], 1) * (girth(a) - 4.6)[:, None]
    cells, spots = tiles(rim, 236, 3, 1., 1.25, (.32, .4, .55), 7.6, 12)
    # rods
    l, ends = [], []
    reach = np.linalg.norm(spots, axis=1)
    for i, (c, _, _) in enumerate(cells):
        o = rounded(c, 2) if fine else c
        m = o.mean(0)
        ang = np.arctan2(m[1], m[0])
        top = 88 + 9 * noise(m[None], 40, 5)[0] + rng.uniform(-6, 7) + (rng.uniform(8, 19) if rng.random() < .16 else 0) - 30 * ease(front(ang) * reach[i] / R, .70, .98) * ease(np.cos(ang - deg(-62)), .6, 1)
        out = reach[i] > R - 24
        h = np.array([LOW if out else top - 46, *([mix(LOW, top, .33), mix(LOW, top, .66)] if out and fine else []), top])
        bow = 1.2 * noise(np.stack([h / 50, 0 * h + i * 3.1], 1), 1, 8)
        line = np.stack([m[0] + bow, m[1] + 0 * h, h], 1)
        v, f, w, uv = wrapped(line, np.repeat((o - m)[None], len(h), 0), h / STRIPE / 4)        # the picture holds four sarcomeres
        k = len(o) + 1
        l.append((v, f[(f < len(h) * k).all(1)], w, uv * [2, 1]))
        ring = v[(len(h) - 1) * k:len(h) * k - 1]
        e = np.vstack([ring, mix(ring, line[-1], .22) + [0, 0, .7], line[-1:] + [0, 0, 1.1]])
        n = len(ring)
        p, q = np.arange(n), (np.arange(n) + 1) % n
        t = np.concatenate([np.stack([p, q, q + n], 1), np.stack([p, q + n, p + n], 1), np.stack([p + n, q + n, np.full(n, 2 * n)], 1)])
        ends.append((e, t, np.tile([[0, 0, 1.]], (len(e), 1))))
    v, f, w = gather(l)
    store.add('fiber', group, 'stripes', v, f, 0., w, np.concatenate([x[3] for x in l]), seamless(v, f), thin=.1, bend=.09)
    v, f, w = gather(ends)
    store.add('fiber', group, 'rodcut', v, f, None, None, thin=.2, bend=.06)
    # its lower end: one level cut
    n = 90
    a = np.arange(n) / n * 2 * np.pi
    d = np.stack([np.cos(a), np.sin(a)], 1) * (girth(a) - 1)[:, None]
    v = np.vstack([np.c_[d, np.full(n, LOW + .4)], [[0, 0, LOW + .4]]])
    store.add('fiber', group, 'rodcut', v, np.stack([(np.arange(n) + 1) % n, np.arange(n), np.full(n, n)], 1), None, None)

    # membrane: up the outside, over the fold, and down again as a cuff
    n = 150
    a = np.arange(n) / n * 2 * np.pi
    fold, r0 = FOLD(a), girth(a)
    bulge = lambda a, z: sum(1.9 * np.exp(-(((a - deg(p) + np.pi) % (2 * np.pi) - np.pi) * R / 6.5) ** 2 - ((z - h) / 13.) ** 2) for p, h in NUCLEI)
    dent = lambda a, z: sum(1.3 * np.exp(-((((a - deg(p) + np.pi) % (2 * np.pi) - np.pi) * R / 9.5) ** 2 + ((z - h) / 9.5) ** 2) ** 2) for p, h in PLATES)
    cuff = 25 + 5 * np.sin(3 * a + .5) + 2.5 * np.sin(8 * a + 2)
    out, back, T = [], [], 1.1
    for t in np.linspace(0, 1, 34):
        z = mix(LOW, fold - 3.2, t)
        out.append((r0 + bulge(a, z) - dent(a, z) + .35 * noise(np.stack([np.cos(a) * 40, np.sin(a) * 40, z], 1), 14, 3), z))
    lip = [(r0 + 3.0 * (1 - np.cos(s)), fold - 3.2 + 3.2 * np.sin(s)) for s in np.linspace(.35, np.pi, 7)]
    down = [(r0 + 6.0 + 1.6 * t + 1.3 * np.sin(7 * a + 1) * t + .8 * np.sin(12 * a) * t, fold - 3.2 - cuff * t) for t in np.linspace(.12, 1, 9)]
    prof = out + lip + down                                                 # the side one sees from outside; the other lies T further in
    P = np.array([np.stack([np.cos(a) * r, np.sin(a) * r, z], 1) for r, z in prof])
    m = normals(P.reshape(-1, 3), rings(P)).reshape(P.shape)
    m = m if (m[3, :, :2] * P[3, :, :2]).sum() > 0 else -m
    Q = P - m * T
    v = np.concatenate([P.reshape(-1, 3), Q.reshape(-1, 3)])
    f = rings(P)
    f = f if np.einsum('ij,ij->', np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), m.reshape(-1, 3)[f[:, 0]]) > 0 else f[:, ::-1]
    k = P.shape[0] * n
    i, j = np.arange(n), (np.arange(n) + 1) % n
    e = k - n
    f = np.concatenate([f, f[:, ::-1] + k, np.stack([j, i, i + k], 1), np.stack([j, i + k, j + k], 1), np.stack([i + e, j + e, j + e + k], 1), np.stack([i + e, j + e + k, i + e + k], 1)])
    store.add('fiber', group, 'membrane', v, f, None, None, thin=.18, bend=.10)

    # nuclei: long flat ovals between rods and membrane
    l = []
    for p, h in NUCLEI:
        c = circle(12)
        s = np.sin(np.linspace(.18, np.pi - .18, 9))
        u = -np.cos(np.linspace(.18, np.pi - .18, 9))
        L, W, H = rng.uniform(11.8, 14.6), rng.uniform(4.5, 5.4), 1.75
        t = deg(rng.uniform(-9, 9))
        spine = np.stack([deg(p) + u * L * np.sin(t) / R, h + u * L * np.cos(t)], 1)
        rr = girth(spine[:, 0]) - 2.95
        rows = []
        for (b, z), r, q in zip(spine, rr, s):
            g = b + c[:, 0] * W * q / R
            rows.append(np.stack([np.cos(g) * (r + c[:, 1] * H * q), np.sin(g) * (r + c[:, 1] * H * q), np.full(12, z)], 1))
        rows = np.array(rows)
        v = np.vstack([rows.reshape(-1, 3), rows[0].mean(0), rows[-1].mean(0)])
        i, j = np.arange(12), (np.arange(12) + 1) % 12
        f = np.concatenate([rings(rows), np.stack([j, i, np.full(12, 108)], 1), np.stack([i + 96, j + 96, np.full(12, 109)], 1)])
        q = v.mean(0)
        f = f if np.einsum('ij,ij->', v[f[:, 0]] - q, np.cross(v[f[:, 1]] - q, v[f[:, 2]] - q)) > 0 else f[:, ::-1]
        l.append((v, f, np.zeros((len(v), 3))))
    v, f, w = gather(l)
    store.add('fiber-nuclei', group, 'nucleus', v, f, None, None, thin=.08, bend=.12)

    if not fine:
        return cells
    # end plates: four round patches in a loose group, each a rosette of small swellings, fed by one nerve fiber
    on = lambda p, h, up: np.array([np.cos(deg(p)) * (girth(deg(p)) + up), np.sin(deg(p)) * (girth(deg(p)) + up), h])
    l = []
    per = 180 / np.pi / R
    trunk = smooth_path(np.array([[-170, 30, 30], [-157, 6, 18], [-143, -13, 13], [-130, -27, 10.5], [-120, -37, 6], [-111, -46, 2.6], [-100, -60, 1.6], [-92, -68, 1.6], [-81, -71, 1.8]]), 60)
    way = trunk
    trunk = np.array([on(*x) for x in way])
    l.append(sweep(trunk, circle(9)[None] * (np.linspace(1.1, .8, 60) * (1 + .08 * np.sin(np.arange(60) * .9)))[:, None, None]))
    plates = []
    for n, ((p, h), start) in enumerate(zip(PLATES, (-114, -98, -104, -81))):
        start = np.argmin(np.abs(way[:, 0] - start))                         # leaves the nerve fiber where that stands at this angle
        twig = smooth_path(np.array([way[start], [mix(way[start][0], p, .5), mix(way[start][1], h, .32), 1.7], [mix(way[start][0], p, .84), mix(way[start][1], h, .74), 2.7], [p, h, .8]]), 18)
        l.append(sweep(np.array([on(*x) for x in twig]), circle(7)[None] * np.linspace(.75, .8, 18)[:, None, None]))
        plates.append(coin(p, h, n))
    v, f = join(*plates)
    store.add('motor-end-plate', group, 'plate', v, f)
    v, f, w = gather(l)
    store.add('motor-end-plate', group, 'nerve', v, f, None, None, thin=.04, bend=.6)
    return cells


if __name__ == '__main__':
    s = Store()
    build(s)
    s.save('fiber')
