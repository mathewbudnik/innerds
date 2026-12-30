"""Step 5: ligaments and tendons, each laid along its course as a band whose width and thickness are given place by place, pushed clear of what it
passes and sunk a little into the bone at its feet. Sizes: look.md, sections 2 and 4. Writes tmp/ligaments.npz."""
import numpy as np
from bones import H, JOINT, TIP
from mesh import TMP, Box, ease, even_out, run, unit
import menisci
import sys
sys.path.append(TMP + '/../..')
from shapes import along, smooth_path  # noqa: E402

at = lambda k, xs, ys: np.interp(k, xs, ys)


class Things:
    """The bones and what lies on them, as distances one can ask for at any place."""

    def __init__(self):
        Z, J, M = np.load(f'{TMP}/bones.npz'), np.load(f'{TMP}/joint.npz'), np.load(f'{TMP}/menisci.npz')
        from menisci import BOX
        pb = Box(Z['plo'], Z['phi'], H)
        self.b = {'femur': (JOINT, J['femur']), 'tibia': (JOINT, J['tibia']), 'fibula': (JOINT, Z['fibula']), 'patella': (pb, J['patella']), 'femur bone': (JOINT, Z['femur']), 'tibia bone': (JOINT, Z['tibia']), 'patella bone': (pb, Z['patella']),
                  'medial-meniscus': (BOX, M['medial|block']), 'lateral-meniscus': (BOX, M['lateral|block'])}
        self.b = {k: (b, d.astype(np.float32)) for k, (b, d) in self.b.items()}

    def d(self, p, names):
        out = np.full(len(p), 99.)
        for k in names:
            box, a = self.b[k]
            hi = box.lo + box.h * (np.array(box.n) - 1)
            gap = np.linalg.norm(np.maximum(np.maximum(box.lo - p, p - hi), 0), axis=1)     # outside its block a thing is at least so far away
            out = np.minimum(out, box.at(a, p) + gap)
        return out

    def slope(self, p, names, e=.4):
        return unit(np.stack([self.d(p + s, names) - self.d(p - s, names) for s in np.eye(3) * e], -1))

    def push(self, p, names, clear, rounds=12, step=.7):
        for _ in range(rounds):
            d = self.d(p, names)
            m = d < clear
            if not m.any():
                break
            p = p.copy()
            c = np.broadcast_to(clear, len(p))
            p[m] += self.slope(p[m], names) * ((c - d)[m] * step)[:, None]
        return p


def band(path, up, wide, thick, sides=40, power=2.4, curl=None):
    """A closed band: grid of points [along, around]. `up`: which way its flat side faces."""
    t = along(path)
    up = unit(up - t * (up * t).sum(1)[:, None])
    across = np.cross(up, t)
    a = np.arange(sides) / sides * 2 * np.pi
    x, y = (np.sign(g) * abs(g) ** (2 / power) for g in (np.cos(a), np.sin(a)))
    p = path[:, None] + across[:, None] * (x[None] * wide[:, None] / 2)[..., None] + up[:, None] * (y[None] * thick[:, None] / 2)[..., None]
    return p, across, up


CAP = (.86, .68, .48, .28, .1)                                               # the rings that close an end


def skin(p, dome=(0, 0)):
    """Triangles of a closed band, its ends closed with rings that run to the middle, and which way it runs at every point."""
    n, m = p.shape[:2]
    caps = []
    for ring, out, high in ((p[0], p[0].mean(0) - p[2].mean(0), dome[0]), (p[-1], p[-1].mean(0) - p[-3].mean(0), dome[1])):
        mid, out = ring.mean(0), unit(out)
        high = ((ring - mid) @ out).max() * 1.25 + high if high else 0       # a torn end is a low mound, not a cup
        caps.append(np.stack([mid + (ring - mid) * s + out * high * (1 - s * s) for s in CAP]))
    q = np.concatenate([caps[0][::-1], p, caps[1]])
    i = np.arange(len(q) * m).reshape(-1, m)
    j = np.roll(i, -1, 1)
    a, b, c, d = i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel(), i[1:].ravel()
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1), np.stack([i[0], np.roll(i[0], 1), np.full(m, q.size // 3)], 1)[:, [0, 1, 2]], np.stack([np.roll(i[-1], 1), i[-1], np.full(m, q.size // 3 + 1)], 1)])
    v = np.concatenate([q.reshape(-1, 3), q[0].mean(0)[None], q[-1].mean(0)[None]])      # the rings' own middles
    way = np.gradient(p, axis=0)
    way = np.concatenate([np.repeat(way[:1], len(CAP), 0), way, np.repeat(way[-1:], len(CAP), 0)]).reshape(-1, 3)
    way = unit(np.concatenate([way, way[:1], way[-1:]]))
    s = np.linspace(0, 1, n)
    s = np.concatenate([np.repeat(np.concatenate([[0] * len(CAP), s, [1] * len(CAP)]), m), [0, 1]])
    vol = np.einsum('ij,ij->', v[f[:, 0]] - v.mean(0), np.cross(v[f[:, 1]] - v.mean(0), v[f[:, 2]] - v.mean(0)))
    return v, (f if vol > 0 else f[:, ::-1]), way, s


def even(p, rounds, keep=0):
    """Take the kinks out of a grid of points, along it and around it."""
    for _ in range(rounds):
        q = p.copy()
        q[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        q = (np.roll(q, 1, 1) + 2 * q + np.roll(q, -1, 1)) / 4 * .5 + q * .5
        q[:keep], q[len(p) - keep:] = p[:keep], p[len(p) - keep:]
        p = q
    return p


def foot(T, p, bone, rows, end=-1, deep=1.2):
    """Let the last rows of a band run on (or stop short) until every strand is `deep` mm in the bone, so that the end follows its surface."""
    q = p[::-1].copy() if end == 0 else p.copy()
    i = len(q) - rows
    way = q[i:] - q[i - 1]
    t = np.full(q.shape[1], 1.25)
    for k in np.arange(1.25, .7, -.02):                                      # the first place where a strand is deep enough
        t = np.where(T.d(q[i - 1] + way[-1] * k, [bone]) < -deep, k, t)
    for _ in range(3):
        t = np.convolve(np.concatenate([t[-4:], t, t[:4]]), np.ones(9) / 9, 'valid')
    grow = (np.arange(1, rows + 1) / rows)[:, None]
    q[i:] = q[i - 1] + way * (1 + (t[None] - 1) * grow)[..., None]
    return q[::-1] if end == 0 else q


def rounded(s, r):
    """How wide a band is `s` mm from its end, as a share of its width, if that end is rounded over r mm."""
    return np.sqrt(1 - (1 - np.clip(s / r, .02, 1)) ** 2)


def lay(T, path, up, wide, thick, names, clear, foot, sides, power=2.4, rounds=60, beside=None):
    """A band of even width: whole rows are moved, never single points, until they stand `clear` mm from things; where `foot` is 1 they are drawn onto them too."""
    n = len(path)
    for i in range(rounds):
        p, *_ = band(path, up, wide, thick, sides, power)
        q = p.reshape(-1, 3)
        d = T.d(q, names).reshape(n, sides)
        worst = q[np.arange(n) * sides + d.argmin(1)]
        lack = clear - d.min(1)
        lack = np.where(lack > 0, lack, lack * foot)
        step = T.slope(worst, names, .8) * (lack * .6).clip(-1, 1)[:, None]
        if beside is not None:
            step = step + beside(p)
        for _ in range(12):                                                  # neighboring rows go along, so that no kink comes
            step[1:-1] = (step[:-2] + 2 * step[1:-1] + step[2:]) / 4
        path = even((path + step)[:, None], 4, 1)[:, 0]
    return band(path, up, wide, thick, sides, power)[0]


def drape(T, p, bone, weight, low, high, rounds=14, thin=0):
    """Lay a band on a bone: its under side `low` mm from the surface, its upper side `high` mm, as far as `weight` says (one number for each row).
    `thin`: how far its two edges run out onto the bone (0 to 1 for each row)."""
    m = p.shape[1]
    y = np.sin(np.arange(m) / m * 2 * np.pi)
    y = np.sign(y) * abs(y) ** .5
    x = abs(np.cos(np.arange(m) / m * 2 * np.pi))
    high = high[:, None] * (1 - np.broadcast_to(thin, len(p))[:, None] * x[None] ** 1.6)
    goal = low[:, None] + (high - low[:, None]) * (y[None] + 1) / 2
    for _ in range(rounds):
        q = p.reshape(-1, 3)
        d = T.d(q, [bone])
        move = (goal.ravel() - d) * np.repeat(weight, m) * (1 - ease(d, 5, 9)) * .6
        p = even((q + T.slope(q, [bone], .8) * move.clip(-1.5, 1.5)[:, None]).reshape(p.shape), 1)
    return p


def main():
    T = Things()
    out = {}
    say = lambda *a: print(*[np.round(x, 1).tolist() if isinstance(x, (np.ndarray, float)) else x for x in a])

    def keep(name, p, piece='', dome=(0, 0)):
        v, f, way, s = skin(p, dome)
        out.update({f'{name}{piece}|v': v, f'{name}{piece}|f': f, f'{name}{piece}|way': way, f'{name}{piece}|s': s})
        out[f'{name}{piece}|grid'] = p

    def wall(p, way, name, deep=0.):
        """From p along `way` until the bone is reached."""
        way = unit(np.array(way, float))
        for k in np.arange(0, 80, .1):
            if T.d((p + way * k)[None], [name])[0] < -deep:
                return p + way * k
        raise ValueError(name)

    notch = ['femur', 'tibia', 'medial-meniscus', 'lateral-meniscus']
    # ---- anterior cruciate: from the front of the tibia up, back and lateral
    low = np.array([-70.2, -88.8, 0]); low[2] = 369.0
    top = wall(np.array([-74., -67.0, 392.5]), (-1, 0, 0), 'femur bone', 0)
    n = 90
    u = np.linspace(0, 1, n)
    dirn = unit(top - low)
    path = smooth_path([low - [0, 0, 1.], low + dirn * 7 + [0, .2, .6], low + (top - low) * .5 + [.9, 0, 0], top - dirn * 6 + [1.4, 0, -.4], top], n)
    up = unit(np.array([1., -.35, .35]) * (1 - u[:, None]) + np.array([1., .10, .45]) * u[:, None])
    p, across, _ = band(path, up, at(u, [0, .06, .22, .5, .8, .95, 1], [14.5, 14, 11.5, 10, 10.4, 13, 14]), at(u, [0, .06, .22, .5, .8, .95, 1], [10.5, 9.5, 6.2, 4.7, 5.0, 7, 7.5]), 48)
    p = foot(T, foot(T, p, 'tibia bone', 9, 0), 'femur bone', 9)
    clear = np.repeat(at(np.minimum(u, 1 - u), [0, .02, .12], [-9, -1.4, .15]), 48)      # sinks into the bone little by little, without a ledge
    p = T.push(p.reshape(-1, 3), notch, clear).reshape(p.shape)
    acl = p = even(p, 5, 2)
    keep('anterior-cruciate', p, dome=(0, 1.6))
    say('anterior cruciate', float(np.linalg.norm(top - low)), 'long; from the side', float(np.degrees(np.arctan2(top[2] - low[2], top[1] - low[1]))), 'from the front', float(np.degrees(np.arctan2(top[2] - low[2], low[0] - top[0]))), 'ends', low, top)

    # ---- posterior cruciate: from behind and below the plateau up, front and medial
    top = wall(np.array([-72., -72.0, 387.0]), (1, 0, .1), 'femur bone', 0)
    low = wall(np.array([-73.0, -50., 355.5]), (0, -1, 0), 'tibia bone', 0)
    dirn = unit(top - low)
    path = smooth_path([low + [0, 0, -1.5], low + [0, 1.6, 2.4], low + (top - low) * .30 + [0, 1.6, .8], low + (top - low) * .62 + [-.9, 1.2, .6], top - dirn * 5 + [-1.5, 0, 0], top], n)
    up = unit(np.array([.15, 1., .15]) * (1 - u[:, None]) + np.array([-.75, .65, -.55]) * u[:, None])
    p, *_ = band(path, up, at(u, [0, .1, .3, .55, .85, 1], [13, 13.5, 12.0, 11.4, 14, 16]), at(u, [0, .1, .3, .55, .85, 1], [6.5, 5.6, 5.2, 5.4, 6.5, 8]), 48)
    p = foot(T, p, 'femur bone', 9)
    p[:9] += (p[8] - p[8].mean(0))[None] * 0 + np.array([0, -2.2, 0]) * (1 - u[:9, None, None] / u[8])     # its lower foot lies flat on the back of the tibia
    from scipy.spatial import cKDTree
    q = p.reshape(-1, 3)
    tree, core = cKDTree(acl.reshape(-1, 3)), acl.mean(1)
    for _ in range(6):                                                       # it passes behind the anterior one without touching it
        q = T.push(q, notch, clear)
        d, j = tree.query(q)
        i = j // acl.shape[1]
        away = unit(q - core[i])
        deep = np.linalg.norm(acl.reshape(-1, 3)[j] - core[i], axis=1) + .3 - np.linalg.norm(q - core[i], axis=1)
        m = (deep > 0) & (d < 4) & np.repeat((u > .1) & (u < .95), 48)
        q[m] += away[m] * deep[m, None]
        q = even(q.reshape(p.shape), 1, 6).reshape(-1, 3)
    pcl = p = even(q.reshape(p.shape), 3, 6)
    keep('posterior-cruciate', p, dome=(0, .8))
    say('posterior cruciate', float(np.linalg.norm(top - low)), 'long; along its course', float(run(p.mean(1))[-1]), 'from the side', float(np.degrees(np.arctan2(top[2] - low[2], low[1] - top[1]))), 'ends', low, top)
    say('apart', float(cKDTree(acl.reshape(-1, 3)).query(pcl.reshape(-1, 3))[0].min()))

    # ---- posterior meniscofemoral ligament: from the back horn of the lateral meniscus up behind the posterior cruciate
    top2 = wall(np.array([-70., -69.0, 389.]), (1, .1, 0), 'femur bone', 0)
    start = np.array([-83., -65.2, 372.5])
    path = smooth_path([start, [-78., -62.6, 375.8], [-71.5, -61.5, 380.0], [-66.5, -64.5, 385.0], top2 + [.5, 0, 0]], 70)
    k = np.linspace(0, 1, 70)
    p, *_ = band(path, np.tile([.1, 1., .1], (70, 1)), at(k, [0, .12, .5, .88, 1], [6.5, 4.6, 3.8, 4.4, 6.5]), at(k, [0, .12, .5, .9, 1], [2.6, 2.3, 2.2, 2.2, 1.8]), 24)
    q = p.reshape(-1, 3)
    cp, tp = pcl.mean(1), cKDTree(pcl.reshape(-1, 3))
    for _ in range(8):
        d, j = tp.query(q)
        i = j // pcl.shape[1]
        deep = np.linalg.norm(pcl.reshape(-1, 3)[j] - cp[i], axis=1) + .3 - np.linalg.norm(q - cp[i], axis=1)
        m = (deep > 0) & (d < 6)
        q[m] += unit(q[m] - cp[i][m] + [0, 3, 0]) * deep[m, None]
        f2 = np.repeat(np.minimum(k, 1 - k), 24)
        q = T.push(q, ['femur', 'lateral-meniscus'], np.where(f2 < .1, -1., .12))
        q = even(q.reshape(p.shape), 1, 2).reshape(-1, 3)
    keep('meniscofemoral-ligament', q.reshape(p.shape))
    say('meniscofemoral', float(run(q.reshape(p.shape).mean(1))[-1]), 'long')

    # ---- transverse ligament: between the two front horns
    path = smooth_path([[-57.5, -103.2, 373.6], [-63.5, -106.4, 373.8], [-72, -106.0, 373.2], [-80., -101.6, 373.2], [-87., -97.0, 374.2]], 60)
    k = np.linspace(0, 1, 60)
    p, *_ = band(path, np.tile([0, -.5, 1.], (60, 1)), at(k, [0, .22, .5, .78, 1], [4.8, 3.4, 2.7, 3.4, 4.8]), at(k, [0, .22, .5, .78, 1], [.25, 1.9, 2.1, 1.9, .25]), 20)
    q = p.reshape(-1, 3)
    q = T.push(q, ['tibia'], .15)
    q = T.push(q, ['medial-meniscus', 'lateral-meniscus'], np.repeat(at(np.minimum(k, 1 - k), [0, .1, .24], [-.35, -.3, .1]), 20))
    p = even(q.reshape(p.shape), 3, 1)
    keep('transverse-ligament', p)
    say('transverse', float(run(p.mean(1))[-1]), 'long')

    # ---- tendon of popliteus: from its pit on the lateral condyle, under the fibular collateral ligament, along the meniscus, out behind the tibia
    pit = wall(np.array([-125., -83., 384.5]), (1, 0, 0), 'femur bone', 0)
    lie = [np.array(q) + [1.0, -.5, 0] for q in menisci.TENDON]               # it lies in the groove of the lateral meniscus, under the fibrous membrane
    path = smooth_path([pit + [-1., -.5, 1.0], pit + [-1.4, 1.0, -2.0], *lie[1:], [-95.5, -58.5, 359.5], [-88, -53.5, 351.5]], 110)
    path = even(path[:, None], 250, 1)[:, 0]
    k = np.linspace(0, 1, 110)
    near = np.stack([path[:, 0] + 92, path[:, 1] + 78, 0 * k], 1)
    up = unit(unit(near) + [0, 0, .25])
    up = unit(up + (T.slope(path, ['femur bone'], 1.5) - up) * (1 - ease(k, .06, .22))[:, None])      # its foot lies flat on the condyle
    up = unit(even(up[:, None], 60)[:, 0])
    mm = k * run(path)[-1]
    p = lay(T, path, up, at(k, [0, .1, .3, .7, 1], [7, 6.6, 6, 6.2, 6.8]) * rounded(mm, 3.2), at(k, [0, .1, .3, .7, 1], [2.3, 2.5, 2.8, 2.8, 2.8]) * rounded(mm + .8, 1.8),
            ['femur', 'tibia', 'fibula', 'lateral-meniscus'], at(k, [0, .08, .24], [-.9, -.8, .15]), 1 - ease(k, .06, .14), 28)
    q = p.reshape(-1, 3)
    pop = p = q.reshape(p.shape)
    keep('popliteus-tendon', p, dome=(0, .7))
    say('popliteus tendon to the meniscus', float(T.d(p.reshape(-1, 3), ['lateral-meniscus']).min()), 'clear of the fibula', float(T.d(p.reshape(-1, 3), ['fibula']).min()))
    say('popliteus tendon', float(run(p.mean(1))[-1]), 'long from', p[0].mean(0), 'to', p[-1].mean(0))

    # ---- fibular collateral ligament: a round cord from the lateral epicondyle to the head of the fibula, clear of the meniscus
    from scipy.spatial import cKDTree
    top = wall(np.array([-130., -76., 397.5]), (1, 0, 0), 'femur bone', 0)
    low = wall(np.array([-135., -66.5, 346.5]), (1, 0, 0), 'fibula', 0)
    way = unit(low - top)
    path = smooth_path([top - way * .5 + [-.6, 0, 0], top + way * 3 + [-.9, 0, 0], top * .5 + low * .5 + [-1.2, 0, 0], low - way * 3 + [-.9, 0, 0], low + way * .5 + [-.6, 0, 0]], 90)
    k = np.linspace(0, 1, 90)
    mm = np.minimum(k, 1 - k) * run(path)[-1]                                # from the nearer end
    up = np.tile([-1., 0, 0], (90, 1))
    up = unit(up + (T.slope(path, ['femur bone', 'fibula'], 3) - up) * .5 * (1 - ease(mm, 4, 16))[:, None])
    up = unit(even(up[:, None], 40)[:, 0])
    tp = cKDTree(pop.reshape(-1, 3))

    def beside(p):                                                           # it passes over the tendon of popliteus
        d, j = tp.query(p.reshape(-1, 3))
        m = ((d < 3) & (p.reshape(-1, 3)[:, 0] > pop.reshape(-1, 3)[:, 0][j] - .4)).reshape(p.shape[:2]).any(1)
        return np.stack([-.4 * m, 0 * m, 0 * m], 1)
    p = lay(T, path, up, at(mm, [0, 4, 12, 25], [6, 5.6, 4.8, 4.4]) * rounded(mm, 2.8), at(mm, [0, 4, 12, 25], [2.4, 2.4, 2.6, 2.8]) * rounded(mm + .8, 1.8),
            ['femur', 'tibia', 'fibula', 'lateral-meniscus'], at(mm, [0, 4, 14], [-.9, -.8, .3]), 1 - ease(mm, 3, 8), 24, 2.0, beside=beside)
    keep('fibular-collateral', p)
    say('fibular collateral', float(run(p.mean(1))[-1]), 'long', top, low, 'from the tendon', float(tp.query(p.reshape(-1, 3))[0].min()), 'meniscus', float(T.d(p.reshape(-1, 3), ['lateral-meniscus']).min()))

    # ---- the strap in front: tendon of quadriceps, patella, patellar ligament
    n = 80
    k = np.linspace(0, 1, n)
    mid = (T.b['patella bone'][0].lo + T.b['patella bone'][0].h * (np.array(T.b['patella bone'][0].n) - 1) / 2)
    pv = [np.array([x, y, z]) for x in np.arange(-100, -56, 1.) for z in np.arange(366, 411, 1.) for y in [0]]
    front = lambda x, z: wall(np.array([x, -150., z]), (0, 1, 0), 'patella bone', 0)
    UP = TIP - 366                                                           # heights below were first set for a patella that ended at 366
    apex, tub = front(-79., 371.0 + UP), wall(np.array([-83., -140, 334.]), (0, 1, 0), 'tibia bone', 0)
    path = smooth_path([front(-78.2, 388 + UP) + [0, -.4, 0], front(-78.4, 379 + UP) + [0, -.6, 0], front(-78.7, 374.5 + UP) + [0, -.4, 0], apex + [0, .8, -4.], (apex + tub) / 2 + [0, .6, 0], tub + [0, -2.4, 6], tub + [0, -1.4, -2], wall(np.array([-83.3, -140, 318.]), (0, 1, 0), 'tibia bone', 0) + [0, -.3, 0]], n)
    s = run(path) - np.interp(-apex[2], -path[:, 2], run(path))              # mm below the tip of the patella
    e = s[-1] - s                                                            # mm from its lower end
    thick = np.minimum(at(s, [-17, -10, -3, 5, 26], [.3, .8, 2.2, 5.2, 5.9]), at(e, [0, 4, 14, 24], [.3, 1.6, 5.0, 5.9]))
    p, *_ = band(path, np.tile([0, -1., 0], (n, 1)), np.minimum(at(s, [-17, -12, -6, 0, 6, 26], [30, 33, 34, 34, 33.4, 29.5]), at(e, [0, 5, 14, 30], [15, 21, 25, 29.5])), thick, 72, 2.3)
    p = drape(T, p, 'patella bone', 1 - ease(s, 0, 9), np.full(n, -1.), np.minimum(thick * .9 - .25, at(s, [-17, -14, -4, 0], [-.25, .05, 1.5, 9])))      # its upper end runs out thin on the bone, as fibers do
    p = drape(T, p, 'tibia bone', 1 - ease(e, 17, 24), -.9 - .6 * (1 - ease(e, 0, 3)), np.minimum(thick * .9 - .3, at(e, [0, 3, 14], [-.25, .3, 4.4])), thin=1 - ease(e, 15, 24))      # its last 17 mm lie flat on the tuberosity, the edges thinning out onto it
    q = p.reshape(-1, 3)
    for _ in range(4):
        q = T.push(q, ['patella bone', 'tibia bone'], np.repeat(np.minimum(at(s, [-17, -3, 6], [-1.2, -.9, .1]), at(e, [0, 14, 20], [-1.6, -.9, .1])), 72))
        q = even(q.reshape(p.shape), 2, 1).reshape(-1, 3)
    keep('patellar-ligament', q.reshape(p.shape))
    say('patellar ligament free', float(np.linalg.norm(apex + [0, 0, -4] - tub)), 'tuberosity', tub, 'apex', apex)

    top = front(-77.5, 409. + UP) + [0, 5, 0]
    fem = lambda x, z: wall(np.array([x, -150., z]), (0, 1, 0), 'femur bone', 0)
    path = smooth_path([front(-78, 391. + UP) + [0, -.4, 0], front(-78, 398. + UP) + [0, -.5, 0], front(-78, 403. + UP) + [0, -.4, 0], [-78, top[1] - 5.5, 412.5 + UP], [-78.5, top[1] - 3, 440.], [-80, fem(-80, 455)[1] - 9.5, 455.], [-81.5, fem(-81.5, 474)[1] - 8, 473.]], n)
    s = run(path) - np.interp(410 + UP, path[:, 2], run(path))
    thick = at(s, [-20, -13, -5, 0, 6, 65], [.3, .8, 2.6, 7.0, 8.2, 6.2])
    p, *_ = band(path, np.tile([0, -1., 0], (n, 1)), at(s, [-20, -14, -9, -5, 0, 20, 40, 60, 80], [30, 34, 37, 39.5, 41, 33, 24, 17.5, 13.5]), thick, 72, 2.3)
    p = drape(T, p, 'patella bone', 1 - ease(s, -5, 1), np.full(n, -1.), np.minimum(thick * .9 - .2, at(s, [-20, -17, -5, 1], [-.25, .05, 1.7, 9])))
    q = p.reshape(-1, 3)
    for _ in range(4):
        q = T.push(q, ['patella bone', 'femur bone'], np.repeat(at(s, [-20, -9, 0, 4], [-1.2, -1.2, -1.2, -.3]), 72))
        q = even(q.reshape(p.shape), 2, 1).reshape(-1, 3)
    keep('quadriceps-tendon', q.reshape(p.shape))
    say('quadriceps tendon', float(s[-1]), 'long above the patella, cut at', float(q[:, 2].max()), 'behind it to the femur', float(T.d(q[np.repeat(s > 8, 72)], ['femur bone']).min()))
    np.savez(f'{TMP}/ligaments.npz', **out)


if __name__ == '__main__':
    main()
