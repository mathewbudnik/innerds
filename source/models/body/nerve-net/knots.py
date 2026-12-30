"""The plexuses that have no body of their own in the nerves' piece, each as a few ganglia and cords beside the vessels where the sources put them, and
threads between them (big > 0) that are drawn with the net: nerves-of-the-heart, solar-plexus, nerves-of-the-bowel, nerves-of-the-pelvis.
Every solid piece is a line with a half width a and a half thickness b."""
import numpy as np
from scipy.spatial import cKDTree

import body
from body import bp3d, geom, unit

S = body.shapes_of


def entries(*names):
    """the shapes of some parts of the map, or shapes by their own names"""
    out = []
    for n in names:
        try: ids = S(n)
        except KeyError: ids = [e['id'] for e in bp3d.find(n)]
        if not ids: raise KeyError(n)
        out += [e for e in bp3d.CATALOG if e['id'] in ids]
    return out


class Vessel:
    """a wide vessel by height: middle and half width"""
    def __init__(s, *names): s.v = np.vstack([body.verts(n) for n in names])
    def __call__(s, z):
        q = s.v[np.abs(s.v[:, 2] - z) < 4]; lo, hi = q.min(0), q.max(0); return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, z]), (hi[0] - lo[0]) / 2


def lie(p, field, keep, rounds=60, step=2.0):
    """a smooth line beside its neighbors: pushed out of them until it is `keep` mm away, its ends give way too"""
    p = geom.spline(p, step) if len(p) > 2 else geom.resample(np.asarray(p, float), step)
    for _ in range(rounds):
        d, g = field(p)[:2]; p = p + g * np.clip(keep - d, 0, 3)[:, None] * .8; q = p.copy(); q[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4; p = q
    return geom.resample(p, step)


def even(w, p, rounds=40):
    """the direction of the width, turning slowly along the line"""
    t = geom.tangent(p); w = np.broadcast_to(np.asarray(w, float), p.shape).copy()
    for i in range(1, len(w)): w[i] *= 1 if w[i] @ w[i - 1] >= 0 else -1
    for _ in range(rounds): w[1:-1] = (w[:-2] + 2 * w[1:-1] + w[2:]) / 4; w[0] = (w[0] + w[1]) / 2; w[-1] = (w[-1] + w[-2]) / 2; w = unit(w - (w * t).sum(1, keepdims=True) * t)
    return w


def make():
    out = []; rng = np.random.default_rng(3); line = lambda p, step: geom.spline(p, step) if len(p) > 2 else geom.resample(np.asarray(p, float), step)
    def wave(n, k):
        """uneven values between -1 and 1 along n points, with k swells"""
        y = rng.uniform(-1, 1, k + 1); x = np.linspace(0, k, n); i = np.minimum(x.astype(int), k - 1); f = x - i; f = f * f * (3 - 2 * f); return y[i] * (1 - f) + y[i + 1] * f
    def put(part, name, p, a, b, wide, sides=5, step=4., big=0, at=(0., 1.)): out.append(dict(part=part, name=name, p=p, a=np.broadcast_to(a, len(p)), b=np.broadcast_to(b, len(p)), wide=even(wide, p), sides=sides, step=step, big=big, at=np.linspace(*at, len(p)))); return p
    def cord(part, name, p, r, wide, ends=(14., 14.)):
        """a cord that grows thin towards its ends, where threads go on"""
        d = geom.arc(p); e = np.minimum(np.clip(d / max(ends[0], .1), 0, 1), np.clip((d[-1] - d) / max(ends[1], .1), 0, 1)); a = .28 + (r * (1 + .14 * wave(len(p), 5)) - .28) * e * (2 - e); return put(part, name, p, a, np.maximum(.7 * a, .26), wide)
    def lump(part, name, p, a, b, F, arms=(), second=0., sides=8, step=1.5):
        """a ganglion: a flat mass of uneven outline, with arms that grow thin and go on as threads. second: how wide the lower mass is that a neck sets off. arms: (place along it, direction, length)"""
        n = len(p); x = np.linspace(0, 1, n); half = lambda c, w: np.sqrt(np.clip(1 - ((x - c) / w) ** 2, 0, 1)); h = np.maximum(half(.35, .36), second * half(.82, .19)) if second else half(.5, .51); t = geom.tangent(p); w = even(np.cross(t, F(p)[1]), p); q = p + w * (.3 * a * h * wave(n, 5))[:, None]
        put(part, name, q, np.maximum(a * h * (1 + .22 * wave(n, 7)), .3), np.maximum(b * np.sqrt(h) * (1 + .15 * wave(n, 4)), .3), w, sides, step); tips = []
        for k, (f, d, L) in enumerate(arms):
            i = int(f * (n - 1)); d = np.asarray(d, float); m = np.cross(t[i], w[i]); d = unit(d - (d @ m) * m); y = np.linspace(0, L, 9)[:, None]; g = q[i] + d * y + (w[i] * rng.uniform(-1, 1) + t[i] * rng.uniform(-1, 1)) * (y / L) ** 2 * .3 * L
            for _ in range(12): e, v = F(g)[:2]; g[1:] += (v * np.clip(.7 - e, 0, 1)[:, None])[1:]; g[1:-1] = (g[:-2] + 2 * g[1:-1] + g[2:]) / 4
            r = .28 + (.5 * min(a * h[i], 3.6) - .28) * np.exp(-y[:, 0] / (.3 * L)); tips.append(put(part, f'{name}, arm {k + 1}', g, r, np.minimum(np.maximum(.75 * r, .26), .8 * b), w[i], 6, L / 5)[-1])
        return q, tips
    def link(part, name, a, b, F, via=(), n=1, sway=1.2, wide=(1, 0, 0), keep=.7, big=9, at=(0., 1.)):
        """threads from one place to another that part, cross and hug what lies behind them; they are drawn with the net, not as solids"""
        c = line([a, *via, b], 2.); x = np.linspace(0, 1, len(c)); w = even(wide, c)
        for k in range(n):
            y = np.sin(np.pi * x) * (2 * (k + .5) / n - 1 if n > 1 else 1) + .55 * np.sin(np.pi * x) * np.sin(2 * np.pi * (rng.uniform(.7, 1.3) * x + rng.random())); p = lie(c + w * (sway * y)[:, None], F, keep, rounds=9); p[0], p[-1] = a, b; put(part, name + (f', strand {k + 1}' if n > 1 else ''), p, .3, .3, w[0], big=big, at=at)
    AO = Vessel('abdominal aorta'); top = lambda n: (lambda q: q[q[:, 2] > q[:, 2].max() - 4].mean(0))(body.verts(n)); back = lambda n: (lambda q: q[q[:, 1] > q[:, 1].max() - 3].mean(0))(body.verts(n)); of = lambda p, f: p[int(round(f * (len(p) - 1)))]
    cel, sma, ima = back('celiac artery'), top('trunk of superior mesenteric artery'), top('inferior mesenteric artery')
    def on(z, w, gap=1.5): c, r = AO(z); w = np.radians(w); return c + [(r + gap) * np.sin(w), -(r + gap) * np.cos(w), 0]                                     # a place on the aorta: height, and degrees from its front to the left
    # ------------------------------------------------ solar plexus: two flat ganglia on the crura, beside and in front of the aorta, right one behind the great vein; the lower mass of each is the aorticorenal ganglion (Gray p. 985)
    F = geom.Field(entries('aorta', 'inferior-vena-cava', 'celiac artery', 'trunk of superior mesenteric artery', 'common hepatic artery', 'splenic artery', 'left-adrenal-gland', 'right-adrenal-gland', 'first lumbar vertebra', 'twelfth thoracic vertebra', 'left-renal-artery', 'right-renal-artery'), 1.5); G = {}; part = 'solar-plexus'
    for sg, sd in ((1, 'left'), (-1, 'right')):
        c, r = AO(cel[2] - 3); m = c + [sg * (r + (8 if sg > 0 else 7)), -2 if sg > 0 else 7, 0]; p = lie([m + [sg * 5, 5, 13], m + [sg * 2, 1, 3], m + [-sg * 1, -1, -9], m + [-sg * 3, -4, -17]], F, 1.9, step=1.)
        G[sd] = lump(part, f'{sd} celiac ganglion', p, 4.7, 1.4, F, [(.1, (sg * .5, .3, 1), 11), (.3, (sg, .1, .3), 11), (.22, (-sg * .8, -.6, .2), 9), (.48, (-sg * .6, -.6, -.5), 9), (.8, (sg * .22, .05, -1), 12), (.96, (-sg * .3, -.5, -.8), 9)], second=.62, sides=10)
    (l, lt), (r, rt) = G['left'], G['right']; c, rr = AO(sma[2]); q = sma + [4.5, -3, 3]; p = lie([q + [1, 1, 5], q, q + [.5, -2, -6]], F, 1.5, step=1.); sm, st = lump(part, 'ganglion at the upper bowel artery', p, 2.6, 1.1, F, [(.15, (1, 0, .8), 8), (.15, (-1, 0, .8), 9), (.9, (.1, -.2, -1), 9)])
    z0, z1 = cel[2] + 8, (cel[2] + sma[2]) / 2
    for k, (a, b, via) in enumerate(((lt[2], rt[2], [on(z0 + 3, 40), on(z0, -5), on(z0 - 2, -45)]), (lt[2], of(r, .3), [on(z0 - 3, 45), on(z0 + 4, 5), on(z0 + 5, -40)]), (of(l, .5), rt[3], [on(z1 - 1, 50), on(z1 - 6, 20), on(z1 - 5, -25)]), (lt[3], rt[3], [on(z1 - 3, 40), on(z1 + 2, 0), on(z1 - 3, -45)]), (lt[3], of(r, .8), [on(z1 - 5, 45), on(z1 - 5, -5), on(z1 - 9, -45)]))): link(part, f'thread between the ganglia {k + 1}', a, b, F, via)
    link(part, 'thread to the upper bowel artery 1', of(l, .82), st[0], F, n=2, sway=2.5); link(part, 'thread to the upper bowel artery 2', of(r, .82), st[1], F, [on(sma[2] + 7, -30)], n=2, sway=2.5)
    # ------------------------------------------------ nerves of the bowel: a loose net on the front and sides of the aorta from the upper to the lower bowel artery (Gray p. 987), a ganglion there
    F = geom.Field(entries('aorta', 'inferior-vena-cava', 'trunk of superior mesenteric artery', 'inferior mesenteric artery', 'left-renal-artery', 'right-renal-artery', 'left-renal-vein', 'testicular-arteries'), 1.5); C = {}; part = 'nerves-of-the-bowel'
    for sg, sd in ((1, 'left'), (-1, 'right')):
        z = np.linspace(sma[2] - 7, ima[2] + 3, 7); p = lie([on(h, sg * w) for h, w in zip(z, (62, 38, 52, 66, 40, 26, 34) if sg > 0 else (40, 60, 44, 22, 38, 58, 30))], F, 1.1); C[sd] = cord(part, f'{sd} cord on the aorta', p, .95, np.cross(geom.tangent(p), F(p)[1]))
    A, B = C['left'], C['right']; L = lambda P, a, Q, b, *w: link(part, f'thread on the aorta {len(out)}', of(P, a), of(Q, b), F, [on(of(P, a)[2] + (of(Q, b)[2] - of(P, a)[2]) * (i + 1) / (len(w) + 1), x) for i, x in enumerate(w)])
    L(A, .05, A, .5, 34, 8, 20); L(B, .08, B, .55, -12, -2, -20); L(A, .3, B, .85, 28, 2, -6); L(B, .4, A, .95, -10, 8, 12); L(A, .18, A, .72, 80, 84, 74); L(B, .2, B, .78, -76, -66, -74)
    q = ima + [3.5, -3.5, 0]; p = lie([q + [-1, 1, 6], q, q + [1.5, -1.5, -7]], F, 1.4, step=1.); im, it = lump(part, 'ganglion at the lower bowel artery', p, 2.4, 1.1, F, [(.12, (1, 0, 1), 8), (.12, (-1, 0, .9), 8), (.92, (.1, -.2, -1), 9)]); link(part, 'thread to the lower bowel artery 1', of(A, .9), it[0], F); link(part, 'thread to the lower bowel artery 2', of(B, .88), it[1], F)
    # ------------------------------------------------ nerves of the pelvis: a net in front of the last lumbar vertebra that parts into two nerves, and beside the rectum a net with small ganglia where the nerves meet (Gray pp. 987 to 988)
    V = lambda n: body.verts(n); lv = V('fifth lumbar vertebra'); bif = V('abdominal aorta')[:, 2].min(); sac = V('sacrum'); prom = sac[sac[:, 2] > sac[:, 2].max() - 6]; prom = prom[prom[:, 1].argmin()]; part = 'nerves-of-the-pelvis'
    F = geom.Field(entries('aorta', 'inferior-vena-cava', 'left-iliac-arteries', 'right-iliac-arteries', 'left-iliac-veins', 'right-iliac-veins', 'inferior-mesenteric-artery', 'sacrum', 'fifth lumbar vertebra', 'fourth lumbar vertebra', 'rectum', 'bladder', 'seminal-vesicles', 'prostate', 'left-ureter', 'right-ureter', 'pelvic-floor', 'left-hip-bone', 'right-hip-bone'), 1.8)
    lie_on = np.vstack([geom.scatter(*(lambda m: (m[0], m[1], np.linalg.norm(np.cross(m[0][m[1][:, 1]] - m[0][m[1][:, 0]], m[0][m[1][:, 2]] - m[0][m[1][:, 0]]), axis=1) / 2))(geom.mesh([e['id']])), 2.)[0] for e in entries('aorta', 'left-iliac-veins', 'right-iliac-veins', 'inferior-vena-cava', 'fifth lumbar vertebra', 'fourth lumbar vertebra', 'sacrum')])
    front = lambda x, z: np.array([x, lie_on[(np.abs(lie_on[:, 0] - x) < 7) & (np.abs(lie_on[:, 2] - z) < 6), 1].min() - 2.2, z])                                    # the foremost of what lies behind
    rec = V('rectum'); c = AO(bif + 14)[0]; S_ = {}
    for sg, sd in ((1, 'left'), (-1, 'right')):
        e = lambda z: (lambda q: (q[:, 0] * sg).max())(rec[np.abs(rec[:, 2] - z) < 7]); y = lambda z: (lambda q: (q[:, 1].min() + q[:, 1].max()) / 2)(rec[np.abs(rec[:, 2] - z) < 7]); low = front(1 + sg * 6, prom[2] - 8)
        p = lie([front(c[0] - 1 + sg * 6, bif + 16), front(3 + sg * 6.5, bif - 4), front(2 + sg * 3.5, bif - 18), front(1 + sg * 5.5, prom[2] + 8), low, low + [sg * 9, 9, -14], [sg * 27, (low[1] + 6 + y(842)) / 2 - 3, 868], [sg * (e(842) + 6), y(842) - 3, 846], [sg * (e(822) + 4), y(822) - 9, 824]], F, 1.3, rounds=30)
        i = np.linalg.norm(p - low, axis=1).argmin(); S_[sg] = p[:i + 1]; cord(part, f'band in front of the lowest lumbar vertebra, strand {1 if sg > 0 else 2}', p[:i + 1], 1., (1, 0, 0), (16, 0)); p = cord(part, f'{sd} hypogastric nerve', p[i:], 1.15, (0, 1, 0), (0, 22))
        q = lie([p[-1], [sg * (e(814) + 4), y(814) - 13, 814], [sg * (e(805) + 3), y(805) - 21, 803], [sg * 24, -86, 794]], F, 1.4); q[0] = p[-1]; w = even(np.cross(geom.tangent(q), F(q)[1]), q); w *= np.sign(w[len(w) // 2][2]); node = []
        for k, (f, o, L_) in enumerate(((.03, 0, 6.5), (.36, 6., 5.5), (.52, -4.8, 6.5), (.9, 7., 5.5), (.97, -4., 5.5))): i = int(f * (len(q) - 1)); h = q[i] + w[i] * o; t = unit(geom.tangent(q)[i] + w[i] * rng.uniform(-.5, .5)); node.append(lump(part, f'{sd} small ganglion {k + 1}', lie([h - t * L_ / 2, h, h + t * L_ / 2], F, 1.1, rounds=20, step=.8), 1.7, .85, F, step=1.2)[0])
        for a, b, n, x0, x1 in ((0, 1, 2, 0, .42), (0, 2, 2, 0, .5), (1, 2, 1, .4, .52), (1, 3, 2, .42, 1), (2, 4, 2, .5, 1), (1, 4, 1, .42, 1), (2, 3, 1, .5, 1), (3, 4, 1, .92, 1)):
            for k in range(n): link(part, f'{sd} plexus beside the rectum, strand {a}{b}{k}', of(node[a], rng.uniform(.2, .9)), of(node[b], rng.uniform(.1, .8)), F, n=1, sway=(2 * k - 1) * 4. if n > 1 else 3., wide=w[len(w) // 2], at=(x0, x1), big=7)
    A, B = S_[1], S_[-1]
    for a, b, P, Q in ((.03, .62, A, B), (.1, .5, B, B), (.24, .74, B, A), (.45, .93, A, A), (.5, .97, B, A), (.55, .9, B, B)): link(part, f'thread of the band {len(out)}', of(P, a), of(Q, b), F, sway=5. * (np.sign(of(Q, b)[0] + of(P, a)[0] - 2) if P is Q else .5) * -1)
    # ------------------------------------------------ nerves of the heart: a small ganglion under the arch of the aorta, a flat net in front of the fork of the windpipe (Gray p. 984)
    tr = V('trachea'); fork = tr[tr[:, 2] < tr[:, 2].min() + 10]; fx, fy, fz = (fork[:, 0].min() + fork[:, 0].max()) / 2, fork[:, 1].min(), tr[:, 2].min(); arch = V('arch of aorta'); under = arch[np.abs(arch[:, 1] - np.median(arch[:, 1])) < 12]; u = under[under[:, 2].argmin()]; part = 'nerves-of-the-heart'
    F = geom.Field(entries('aorta', 'pulmonary-trunk', 'trachea', 'left main bronchus', 'esophagus', 'left-bronchial-tree', 'right-bronchial-tree', 'superior-vena-cava'), 1.5)
    p = lie([u + [-5, -5, -3], u + [-2, -1, -4], u + [1, 5, -4]], F, 1.4, step=1.); g, gt = lump(part, 'ganglion under the arch of the aorta', p, 2.1, 1., F, [(.12, (-.6, -1, 0), 8), (.3, (1, -.4, 0), 8), (.9, (.1, 1, .3), 7)])
    q = lie([[fx - 13, fy - 2, fz + 13], [fx - 4, fy - 3, fz + 6], [fx + 5, fy - 3, fz + 5], [fx + 14, fy - 1, fz]], F, 1.2, step=1.); node = []
    for k, (f, o) in enumerate(((.06, 1.), (.5, -1.5), (.94, 1.))): i = int(f * (len(q) - 1)); h = q[i] + [0, 0, o]; t = unit(geom.tangent(q)[i] + [0, 0, rng.uniform(-.6, .6)]); node.append(lump(part, f'small ganglion {k + 1}', lie([h - t * 3, h, h + t * 3], F, 1., rounds=20, step=.8), 1.5, .8, F, step=1.2)[0])
    for a, b, n in ((0, 1, 3), (1, 2, 3), (0, 2, 1)):
        for k in range(n): link(part, f'net in front of the fork of the windpipe, strand {a}{b}{k}', of(node[a], rng.uniform(.1, .9)), of(node[b], rng.uniform(.1, .9)), F, sway=(k - 1) * 3.4 if n > 1 else 3.5, wide=(0, 0, 1), at=(a / 2, b / 2), big=8)
    link(part, 'thread between the two', gt[2], of(node[1], .5), F, n=2, sway=2.)
    return out


def knots():
    """kept in cache/: they rest on the vessels and organs of this body, not on the nerves"""
    def pack():
        K = make(); n = [len(k['p']) for k in K]; return dict(n=np.array(n), names=np.array([k['part'] + '|' + k['name'] for k in K]), how=np.array([[k['sides'], k['step'], k['big']] for k in K], float), p=np.vstack([k['p'] for k in K]), wide=np.vstack([k['wide'] for k in K]), **{x: np.concatenate([k[x] for k in K]) for x in ('a', 'b', 'at')})
    z = body.kept('knots', pack); at = np.r_[0, np.cumsum(z['n'])]; out = []
    for i, nm in enumerate(z['names']): c = slice(at[i], at[i + 1]); part, name = str(nm).split('|'); out.append(dict(id=part, part=part, side=None, name=name, p=z['p'][c], a=z['a'][c], b=z['b'][c], wide=z['wide'][c], at=z['at'][c], sides=int(z['how'][i, 0]), step=z['how'][i, 1], big=z['how'][i, 2]))
    return out


if __name__ == '__main__':
    import os, time
    f = body.CACHE + '/knots.npz'; os.path.exists(f) and os.remove(f); t = time.time()
    for k in knots(): print(k['part'], '|', k['name'], len(k['p']), 'length', geom.arc(k['p'])[-1].round(), k['p'][0].round(), k['p'][-1].round(), 'a', k['a'].max().round(1))
    print(round(time.time() - t, 1), 's')
