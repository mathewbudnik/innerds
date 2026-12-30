"""The nerves of the inner organs: cords from vagus, sympathetic trunk and sacral nerves to the plexuses, threads from there along the arteries,
and twigs over or into the organ. Which nerve, which artery and which source: rows of table.json with kind "organ"."""
import re

import numpy as np
from scipy.spatial import cKDTree

import body
import flesh
import grow
import knots
import trees
from body import geom, unit
from skin import along

S = body.shapes_of


def face(pid, size=4., outer=False):
    """the outside of an organ as a dense cloud of points with normals"""
    P = flesh.pieces(pid)
    def make():
        V, N, A = [], [], []
        for _, v, f in P:
            if geom.volume(v, f) < 0: f = f[:, ::-1]
            n = body.normals(v, f); v, n, f = body.finer(v, n, f, lambda q: np.full(len(q), size)); n = body.normals(v, f); a = body.areas(v, f); ok = a > 0
            if outer: ok &= geom.rays(v, f, v + n * .6, n)[1] > 70
            V.append(v[ok]); N.append(n[ok]); A.append(a[ok])
        return dict(v=np.vstack(V), n=np.vstack(N), a=np.concatenate(A))
    z = body.kept(body.stamp(f'face-{pid}', np.vstack([v for _, v, _ in P])), make); return grow.Surface(z['v'].astype(float), z['n'].astype(float), 2 * size), z['a']


class Organs:
    def __init__(s, N, M, way, T):
        s.N, s.M, s.way = N, M, way; s.T = T; s.zone = 5000; s.done = {}; s.rng = N.rng; s.at = {}; n0 = N.n; N.tag = 'organ|cord|'
        for k in knots.knots():
            if k['big']: p = k['p'][1:]; j = N.lay(p, 0, n0 + np.linalg.norm(N.p[n0:N.n] - k['p'][0], axis=1).argmin(), -1, N.nerve(k['id']), true=p); N.big[j[-1]] = k['big']
            else: j = N.lay(k['p'], 0, -1, -1, N.nerve(k['id']), true=k['p'], kind=N.TUBE)
            s.at.setdefault(k['name'].split(', strand')[0], []).append((j, k['at'][-len(j):]))
        s.at = {n: np.concatenate([j for j, _ in L])[np.argsort(np.concatenate([x for _, x in L]), kind='stable')] for n, L in s.at.items()}        # the strands of a net together, from its start to its end

    # ---------------------------------------------------------------- helpers
    def tube(s, part, name, sd): return next(t for t in s.T if t['part'] == part and t['name'] == name and t['side'] in (sd, None))

    def field(s, *names):
        """the way out of some shapes, each measured by itself: windpipe, gullet and aorta touch"""
        F = geom.Field(knots.entries(*names), 1.8, name='near-' + '-'.join(sorted(n.replace(' ', '_') for n in names))[:180]); one = [F.single(k) for k in range(len(F.names))]; return lambda q, reach: geom.union(one, q, reach)

    def new(s): s.zone += 1; return s.zone

    def face(s, pid, **k):
        """the outside of an organ; where one piece of the bowel reaches into the next it counts for nothing"""
        F, a = face(pid, **k); return F, np.where(s.way.hollow(F.v)[0] < -2, 0, a)

    def cord(s, pid, a, b, field=None, ta=None, tb=None, up=-1, zone=-1, big=1., room=1.2, **k):
        """a line of its own from a to b; it hangs on point `up` or starts on the middle line of a nerve"""
        s.N.tag = 'organ|cord|'; e = unit(np.asarray(b, float) - a); p = s.way(np.asarray(a, float), unit((ta if ta is not None else e) + .3 * e), np.asarray(b, float), unit((tb if tb is not None else e) + .3 * e), keep=1.5, skin=3., field=field, room=room, **k); j = s.N.lay(p[1:] if up >= 0 else p, 0, up, zone, s.N.nerve(pid), true=p[1:] if up >= 0 else p); s.N.big[j[-1]] = big; return j

    def leave(s, t, z=None, near=None):
        """a place on a nerve, by height or nearest to a point, with its direction"""
        p = along(t['p'], 2.); i = np.abs(p[:, 2] - z).argmin() if z is not None else np.linalg.norm(p - near, axis=1).argmin(); return p[i], unit(np.gradient(p, axis=0))[i]

    def join(s, tree, k, h, pid=None, field=None, ta=None, room=1.2):
        """a cord from point h of the net to the wall of an artery, at its k-th place, running on along it"""
        N = s.N; P, R, _ = tree; return s.cord(pid or N.ids[N.part[h]], N.p[h], P[k] + unit(N.p[h] - P[k]) * (min(R[k], 9) + .9), field, ta, P[k + 2] - P[k], up=h, room=room)[-1]

    def follow(s, tree, up, strands=1, first=0, least=0., twist=.045, gap=.7, more=60.):
        """threads along an artery or airway and its branches, a little outside its wall and winding slowly round it.
        up: the points of the net (one for each strand) they come from, first: the place on the tree where these lie. The second and third strand keep to
        the stretches with more than `more` mm beyond."""
        P, R, U = tree; N = s.N; N.tag = 'organ|artery|'; n = len(P); seg = np.where(U >= 0, np.linalg.norm(P - P[np.maximum(U, 0)], axis=1), 0); reach = np.zeros(n); arc = np.zeros(n)
        for i in range(n - 1, 0, -1): reach[U[i]] = max(reach[U[i]], reach[i] + seg[i])
        for i in range(1, n): arc[i] = arc[U[i]] + seg[i]
        t = np.zeros((n, 3)); kid = {}
        for i in range(n - 1, 0, -1):
            if U[i] not in kid or reach[i] > reach[kid[U[i]]]: kid[U[i]] = i
        for i in range(n): a = P[U[i]] if U[i] >= 0 else P[i]; b = P[kid[i]] if i in kid else P[i]; t[i] = unit(b - a)
        e = np.zeros((n, 3)); e[0] = unit(np.cross(t[0], [.31, .52, .8]))
        for i in range(1, n): e[i] = unit(e[U[i]] - (e[U[i]] @ t[i]) * t[i])
        g = np.cross(t, e); out = []; run = np.maximum(arc - arc[first], 0)
        for k in range(strands):
            at0 = up[k % len(up)]; w = N.p[at0] - P[first]; f = np.arctan2(w @ g[first], w @ e[first]) + 2 * np.pi * (k // len(up)) / strands * (1 - np.exp(-run / 12)) + twist * run + .5 * (np.sin(arc / 17 + 2 * k) - np.sin(arc[first] / 17 + 2 * k)); q = P + (np.minimum(R, 9) + gap)[:, None] * (np.cos(f)[:, None] * e + np.sin(f)[:, None] * g); ok = R >= least
            if k: ok &= reach > more
            at = np.where(arc <= arc[first] + .1, at0, -1) if first else np.full(n, -1); done = at >= 0; ok |= done; ok[0] = True
            for i in range(n):                                                                    # one chain after another, each along its longest way
                if done[i] or not ok[i] or (i and at[U[i]] < 0): continue
                c = [i]; done[i] = True
                while c[-1] in kid and ok[kid[c[-1]]] and not done[kid[c[-1]]]: c.append(kid[c[-1]]); done[c[-1]] = True
                h = at0 if i == 0 else at[U[i]]; line = q[c]
                for _ in range(4): line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
                at[c] = N.lay(line, 0, h, -1, N.part[h], true=line)
            out.append(at)
        return out

    def cover(s, pid, zone, spacing, nodes, near=12., within=None, outer=False, deep=.4):
        """twigs over the face of an organ, from the threads and nerves (nodes) that lie on it"""
        F, a = s.face(pid, outer=outer); N = s.N; N.tag = f'organ|{pid}|'; w = a if within is None else np.where(within(F.v, F.n), a, 0)
        nodes = np.asarray(nodes); d, i = F.tree.query(N.p[nodes]); k = nodes[d < near]; i = i[d < near]
        if not len(k): return 0
        keep = N.p[k].copy(); N.zone[k] = zone; N.p[k] = F.v[i]; N.nor[k] = F.n[i]; r = np.full(len(F.v), float(spacing)); m = np.flatnonzero(w > 0); e = m[grow.strew(s.rng, F.v[m], w[m], r[m])]; n0 = N.n; lost = N.grow(F, e, np.full(len(e), zone), r[e], step=min(4., spacing / 4), skip=.45); j = np.arange(n0, N.n); N.true[j] = N.p[j] - N.nor[j] * deep; N.p[j] = N.true[j]; N.p[k] = keep; N.zone[k] = -1; return len(e) - len(lost)

    def into(s, pid, zone, count, nodes, big=1., which=None, step=4., spread_=None):
        """twigs into the body of an organ, from the nodes"""
        N = s.N; N.tag = f'organ|{pid}|'; nodes = np.asarray(nodes); N.zone[nodes] = zone
        for b in flesh.flesh(pid):
            if which is not None and not which(b): continue
            q = b['q']; ok = np.flatnonzero(b['d'] > .2 * np.percentile(b['d'], 80)); from muscles import Within, spread; k = ok[spread(s.rng, q[ok], count, first=N.p[nodes[cKDTree(N.p[nodes]).query(q.mean(0))[1]]])]; s.M.sprout(q[k], np.zeros((len(k), 3)), zone, Within(q, b['step']) if spread_ is None else None, step, big)
        N.zone[nodes] = -1

    def reach(s, pid, zone, spacing, nodes, big=1., within=None):
        """twigs through the fold that carries an organ (the mesentery) to its face, from the nodes on the arteries in it"""
        F, a = s.face(pid); s.N.tag = f'organ|{pid}|'; w = a if within is None else np.where(within(F.v, F.n), a, 0); m = np.flatnonzero(w > 0); e = m[grow.strew(s.rng, F.v[m], w[m], np.full(len(m), float(spacing)))]; s.N.zone[nodes] = zone; d = cKDTree(s.N.p[nodes]).query(F.v[e])[0]; e = e[d < 75]; s.M.sprout(F.v[e], -F.n[e] * .3, zone, None, 5., big, fork=1.8); s.N.zone[nodes] = -1; return len(e)

    def round_(s, pid, spacing, nodes, within=None):
        """a thick part of the bowel: twigs to the side that faces its artery, and from their ends round it on its wall"""
        N = s.N; F, _ = face(pid); u = unit(N.p[nodes][cKDTree(N.p[nodes]).query(F.v)[1]] - F.v); ok = np.ones(len(u), bool) if within is None else within(F.v, F.n); n0 = N.n
        s.reach(pid, s.new(), 1.2 * spacing, nodes, within=lambda p, n: ok & ((n * u).sum(1) > .4)); s.cover(pid, s.new(), spacing, np.arange(n0, N.n), near=2.5, within=lambda p, n: ok)

    # ---------------------------------------------------------------- all of them
    def run(s):
        N = s.N; K = s.at; arm = lambda sd, k: K[f'{sd} celiac ganglion, arm {k}'][-1]; mark = lambda name, n0: s.done.__setitem__(name, N.n - n0); N.tag = 'organ|cord|'
        trunk = {sd: s.tube('sympathetic-trunk', 'sympathetic trunk', sd) for sd in ('left', 'right')}; vagus = {sd: s.tube('vagus-nerve', 'vagus', sd) for sd in ('left', 'right')}; level = lambda sd, r: s.tube('sympathetic-trunk', f'tie to {r}', sd)['p']
        zt = lambda sd, r: (lambda q: q[np.linalg.norm(q[:, None] - along(trunk[sd]['p'], 3.)[None], axis=2).min(1).argmin()][2])(level(sd, r))
        # ------------------------------------------------ splanchnic nerves: from the trunk of the sympathetic along the backbone to the solar plexus
        n0 = N.n; F = s.field('aorta', 'azygos-veins', 'inferior-vena-cava', 'esophagus')
        for sd, sg in (('left', 1), ('right', -1)):
            pid = f'{sd}-sympathetic-trunk'; G = K[f'{sd} celiac ganglion']; g = N.p[G]; T = trunk[sd]; a, ta = s.leave(T, zt(sd, 'T5')); b = arm(sd, 1)
            j = s.cord(pid, a, N.p[b], F, ta + [-.12 * sg, -.25, 0], -N.t[b], pull=.3, room=1.6, big=9); main = N.p[j].copy()
            for r in ('T6', 'T7', 'T8', 'T9'):
                a, ta = s.leave(T, zt(sd, r)); k = np.abs(main[:, 2] - a[2] + 26).argmin(); m = s.way(a, unit(ta + [-.15 * sg, -.3, 0]), main[k], unit(N.t[j[k]] + [0, -.1, 0]), keep=1.5, field=F, room=1.4); N.lay(m, 0, -1, -1, N.nerve(pid), true=m)
            a, ta = s.leave(T, zt(sd, 'T10')); s.cord(pid, a, g[int(.72 * len(g))], F, ta + [-.12 * sg, -.25, 0], [-.2 * sg, -.5, -1.], pull=.3); a, ta = s.leave(T, zt(sd, 'T11')); s.cord(pid, a, g[int(.8 * len(g))], F, ta + [-.12 * sg, -.25, 0], [-.2 * sg, -.5, -1.], pull=.3)
            C = N.p[K[f'{sd} cord on the aorta']]
            for r, k in (('L1', .45), ('L2', .8)): a, ta = s.leave(T, zt(sd, r)); s.cord(pid, a, C[int(k * (len(C) - 1))], F, ta + [-.2 * sg, -.4, 0], [-.3 * sg, -.8, -.6], pull=.35)
            B = N.p[K['band in front of the lowest lumbar vertebra']]; a, ta = s.leave(T, zt(sd, 'L3')); m = np.arange(len(B) // 4, len(B) // 2); s.cord(pid, a, B[m[(B[m, 0] * sg).argmax()]], s.field('aorta', 'inferior-vena-cava', f'{sd}-iliac-arteries', f'{sd}-iliac-veins'), ta + [-.2 * sg, -.4, 0], [-.4 * sg, -.3, -1.], pull=.35)
        for sd, sg in (('left', 1), ('right', -1)): C = K[f'{sd} cord on the aorta']; b = max(K['band in front of the lowest lumbar vertebra'][:2], key=lambda j: N.p[j, 0] * sg); s.cord('nerves-of-the-pelvis', N.p[C[-1]], N.p[b], s.field('aorta', 'left-iliac-veins', 'inferior-vena-cava'), N.t[C[-1]], N.t[b], up=C[-1], big=9); a = arm(sd, 6); s.cord('solar-plexus', N.p[a], N.p[C[0]], s.field('aorta', 'trunk of superior mesenteric artery', f'{sd}-renal-artery'), N.t[a], N.t[C[0]], up=a, big=9)
        mark('splanchnic nerves', n0)
        # ------------------------------------------------ along the arteries of the upper belly (their first places lie inside the aorta: the nerves meet them at the fifth)
        n0 = N.n; q = body.verts('celiac artery'); C = trees.tree('celiac', S('celiac-arteries'), q[q[:, 1].argmax()], short=9.); up = [s.join(C, 5, arm(sd, 3)) for sd in ('left', 'right')]
        cel = s.cel = np.concatenate([a[a >= 0] for a in s.follow(C, up, 2, first=5, least=.7, more=110.)]); s.into('liver', s.new(), 4, cel[cKDTree(np.vstack([b['q'] for b in flesh.flesh('liver')])).query(N.p[cel])[0] < 12], which=lambda b: b['vol'] > 200, step=6.); s.into('spleen', s.new(), 7, cel, 1.); s.into('pancreas', s.new(), 14, cel, 1., which=lambda b: b['vol'] > 8); s.cover('gallbladder', s.new(), 15, cel, near=18); s.cover('duodenum', s.new(), 19, cel, near=9)
        s.ren = {}
        for sd in ('left', 'right'):
            G = K[f'{sd} celiac ganglion']; s.into(f'{sd}-adrenal-gland', s.new(), 6, np.r_[G[4:-9], K[f'{sd} celiac ganglion, arm 2']]); R = body.verts('abdominal aorta'); v = geom.mesh(S(f'{sd}-renal-artery'))[0]; c = np.median(R[np.abs(R[:, 2] - v[:, 2].mean()) < 25], 0); T = trees.tree(f'renal-{sd}', S(f'{sd}-renal-artery'), v[np.linalg.norm(v[:, :2] - c[:2], axis=1).argmin()], short=9.); L = K[f'{sd} cord on the aorta']; J = [s.join(T, 5, h, 'solar-plexus', ta=N.t[h]) for h in (arm(sd, 5), L[2])]; f = s.follow(T, J, 2, first=5, least=.6, more=45.); s.ren[sd] = f[0]; a, ta = s.leave(trunk[sd], zt(sd, 'T12')); h = np.flatnonzero((f[0] >= 0) & (T[0][:, 0] * np.sign(a[0]) > abs(a[0]) + 10))[0]; s.cord(f'{sd}-sympathetic-trunk', a, N.p[f[0][h]], s.field('aorta', 'inferior-vena-cava', f'{sd}-renal-artery'), ta + [0, -.5, 0], T[0][h] - T[0][T[2][h]], room=1.)      # beside the backbone: nearer to the aorta there is no room between a vertebra and the vena cava
        mark('upper belly', n0); n0 = N.n
        s.belly(K); mark('bowel', n0); n0 = N.n; s.pelvis(K, trunk); mark('pelvis', n0); n0 = N.n; s.heart(K, trunk, vagus); mark('heart', n0); n0 = N.n; s.chest(trunk, vagus); mark('lungs, gullet, stomach', n0); n0 = N.n; s.throat(vagus); mark('tongue and throat', n0)

    def belly(s, K):
        N = s.N; q = body.verts('trunk of superior mesenteric artery'); T = trees.tree('sma', S('superior-mesenteric-artery'), q[q[:, 2].argmax()]); h = K['ganglion at the upper bowel artery']; up = [s.join(T, 3, g, 'nerves-of-the-bowel') for g in (K['ganglion at the upper bowel artery, arm 3'][-1], K['left cord on the aorta'][1])]
        A = np.concatenate([a[a >= 0] for a in s.follow(T, up, 2, first=3, more=110.)])
        for pid, gap in (('jejunum', 27), ('ileum', 27), ('appendix', 16)): s.reach(pid, s.new(), gap, A)
        for pid in ('ascending-colon', 'transverse-colon'): s.round_(pid, 27, A)
        q = body.verts('inferior mesenteric artery'); T = trees.tree('ima', S('inferior-mesenteric-artery'), q[q[:, 2].argmax()]); h = K['ganglion at the lower bowel artery']; up = [s.join(T, 3, g) for g in (K['ganglion at the lower bowel artery, arm 3'][-1], h[2])]
        B = np.concatenate([a[a >= 0] for a in s.follow(T, up, 2, first=3, more=110.)]); s.round_('descending-colon', 27, B); s.round_('rectum', 23, B, within=lambda p, n: p[:, 2] > 835)
        for sd, sg in (('left', 1), ('right', -1)):                                                # to the testes along their arteries: from the nerves round the kidney artery, joined by a thread from those on the aorta (Gray p. 987)
            i = [e['id'] for e in body.bp3d.CATALOG if e['id'] in S('testicular-arteries') and sd in e['name'].lower()]; v = geom.mesh(i)[0]; T = trees.tree(f'testicular-{sd}', i, v[v[:, 2].argmax()], step=4.); L = K[f'{sd} cord on the aorta']; F = s.field('aorta', 'inferior-vena-cava', f'{sd}-renal-artery', 'trunk of superior mesenteric artery'); r = s.ren[sd][s.ren[sd] >= 0]; r = r[np.linalg.norm(N.p[r] - N.p[r[0]], axis=1).argsort()[:9]]; r = r[np.abs(N.p[r, 0] - T[0][5][0]).argmin()]
            a = s.follow(T, [s.join(T, 5, r, 'solar-plexus', F, ta=np.array([0, -.4, -1.]))], 1, first=5)[0]; a = a[a >= 0]; N.tag = 'organ|artery|'; g = L[np.linalg.norm(N.p[L] - T[0][0] - [0, 0, 8], axis=1).argmin()]; s.cord('solar-plexus', N.p[g], N.p[a[8]], F, N.t[g], N.t[a[8]], up=g)
            s.into('testes', s.new(), 4, a[-6:], which=lambda b: b['q'][:, 0].mean() * sg > 0)

    def pelvis(s, K, trunk):
        N = s.N; F = s.field('rectum', 'sacrum', 'left-iliac-veins', 'right-iliac-veins', 'pelvic-floor'); plates = []
        for sd, sg in (('left', 1), ('right', -1)):
            G = K[f'{sd} plexus beside the rectum']; plates.append(G); pid = f'{sd}-sacral-spinal-nerves'
            for r, k in (('S2', .12), ('S3', .3), ('S4', .5)): t = s.tube('sacral-spinal-nerves', r, sd); p = along(t['p'], 2.); i = int(.8 * len(p)); s.cord(pid, p[i], N.p[G[int(k * (len(G) - 1))]], F, unit(p[i] - p[i - 3]), [0, -1, -.3], room=1.)
            p = along(trunk[sd]['p'], 2.); i = np.abs(p[:, 2] - 850).argmin(); s.cord(f'{sd}-sympathetic-trunk', p[i], N.p[G[3]], F, unit(p[i + 1] - p[i]) + [.4 * sg, -.4, 0], [0, -1, -.4], room=1.)
        A = np.concatenate(plates); s.reach('bladder', s.new(), 19, A); s.reach('rectum', s.new(), 21, A, within=lambda p, n: p[:, 2] < 840); s.reach('prostate', s.new(), 11, A); s.reach('seminal-vesicles', s.new(), 12, A); s.reach('sperm-ducts', s.new(), 24, A, within=lambda p, n: (p[:, 2] > 795) & (np.abs(p[:, 0]) < 38) & (p[:, 1] > -100))
        F = s.field('prostate', 'urethra', 'pelvic-floor', 'left-hip-bone', 'right-hip-bone')
        for G, sg in ((K['left small ganglion 5'], 1), (K['right small ganglion 5'], -1)):                                                         # under the pubic arch to the erectile bodies of the penis
            b = [b for b in flesh.flesh('penis') if 'corpus cavernosum' in b['name']]; q = np.vstack([x['q'] for x in b]); q = q[(q[:, 0] + .65) * sg > .5]; root = q[(q[:, 1] > np.percentile(q[:, 1], 90))].mean(0); far = q[np.linalg.norm(q - root, axis=1).argmax()]; pr = body.verts('prostate'); low = np.array([sg * 13 - .65, pr[:, 1].max() - 3, pr[:, 2].min() + 3]); j = s.cord('nerves-of-the-pelvis', N.p[G[-3]], low, F, N.t[G[-3]], [-.1 * sg, -.4, -1.], up=G[-3]); mid = q[np.linalg.norm(q - (root * .6 + far * .4), axis=1).argmin()]; j2 = s.cord('nerves-of-the-pelvis', low, root, F, N.t[j[-1]], mid - root, up=j[-1]); z = s.new(); N.tag = 'organ|penis|'; N.zone[j2[-3:]] = z; k = q[np.random.default_rng(5).permutation(len(q))[:400]]; from muscles import Within, spread; s.M.sprout(k[spread(s.rng, k, 6, first=root)], np.zeros((6, 3)), z, Within(q, max(x['step'] for x in b)), 4., 1.); N.zone[j2[-3:]] = -1

    def heart(s, K, trunk, vagus):
        N = s.N; net, gan = K['net in front of the fork of the windpipe'], K['ganglion under the arch of the aorta']; F = s.field('aorta', 'pulmonary-trunk', 'trachea', 'esophagus', 'left-carotid-artery', 'right-carotid-artery', 'superior-vena-cava')
        for sd, sg in (('left', 1), ('right', -1)):
            T, V = trunk[sd], vagus[sd]
            for z, k in ((1452, .2), (1398, .45), (1352, .7)):                                    # three from the neck part of the sympathetic trunk
                a, ta = s.leave(T, z); b = gan[2] if sd == 'left' and z == 1452 else net[int((k if sd == 'right' else 1 - k) * (len(net) - 1))]; s.cord(f'{sd}-sympathetic-trunk', a, N.p[b], F, ta + [-.1 * sg, -.25, 0], [-.3 * sg, -.2, -1.], pull=.4, room=1.5)
            for z, k in ((1420, .3), (1345, .6)):                                                  # two from the vagus
                a, ta = s.leave(V, z); b = gan[-3] if sd == 'left' and z == 1345 else net[int((k if sd == 'right' else 1 - k) * (len(net) - 1))]; s.cord(f'{sd}-vagus-nerve', a, N.p[b], F, ta, [-.3 * sg, -.2, -1.], pull=.4, room=1.5)
        ids = S('coronary-arteries'); side = lambda w: [i for i in ids if w in flesh.NAME[i].lower()]; R = side('right'); L = [i for i in ids if i not in R]; H = []
        for sd, I in (('left', L), ('right', R)):
            q = body.verts(f'trunk of {sd} coronary artery'); ao = body.verts('ascending aorta'); d = cKDTree(ao).query(q)[0]; T = trees.tree(f'coronary-{sd}', I, q[d.argmin()], short=9.); g = [K['ganglion under the arch of the aorta, arm 2'][-1], net[len(net) // 2]] if sd == 'left' else [K['ganglion under the arch of the aorta, arm 1'][-1], net[len(net) // 4]]
            J = [s.join(T, 2, h, field=F, room=1.) for h in g]; H.append(np.concatenate([a[a >= 0] for a in s.follow(T, J, 2, first=2, least=.35, more=50.)]))
        s.cover('heart', s.new(), 15., np.concatenate(H), near=7., outer=True)

    def chest(s, trunk, vagus):
        N = s.N
        for sd, sg in (('left', 1), ('right', -1)):
            v = geom.mesh(S(f'{sd}-bronchial-tree'))[0]; T = trees.tree(f'bronchi-{sd}', S(f'{sd}-bronchial-tree'), v[np.abs(v[:, 0]).argmin()], step=4., short=16.); J = []; F = s.field('trachea', f'{sd}-bronchial-tree', 'aorta', 'pulmonary-trunk', 'esophagus')
            for z, dy in ((T[0][3][2] + 16, -1), (T[0][3][2] + 6, 1)): a, ta = s.leave(vagus[sd], z); J.append(s.cord(f'{sd}-vagus-nerve', a, T[0][4] + np.array([0, dy, .2]) * (T[1][4] + 1.), F, ta, T[0][6] - T[0][3], room=.8)[-1])
            f = s.follow(T, J, 2, first=4, least=.95, more=70., gap=.6)
            for r, k in (('T3', 7), ('T4', 9)): a, ta = s.leave(trunk[sd], (lambda q: q[:, 2].mean())(s.tube('sympathetic-trunk', f'tie to {r}', sd)['p'])); s.cord(f'{sd}-sympathetic-trunk', a, N.p[f[1][k]], F, ta + [0, -.6, 0], [.5 * sg, -.6, -.4], room=1.)
        tubes = []
        for sd in ('left', 'right'):                                                               # gullet, windpipe and stomach straight from the vagus nerves that run along them
            for name in ('vagus', 'recurrent laryngeal'): p = along(s.tube('vagus-nerve', name, sd)['p'], 3.); tubes.append(N.lay(p, 0, -1, -1, N.nerve(f'{sd}-vagus-nerve'), true=p, kind=N.TUBE))
        A = np.concatenate(tubes); s.cover('esophagus', s.new(), 15., A, near=9.); s.cover('trachea', s.new(), 17., np.concatenate([tubes[1], tubes[3]]), near=11.)
        F, _ = face('stomach'); mid = lambda p: np.interp(p[:, 0], *(lambda x, y: (x, y))(*zip(*[(x, F.v[np.abs(F.v[:, 0] - x) < 6, 1].mean()) for x in np.arange(F.v[:, 0].min() + 6, F.v[:, 0].max() - 5, 6)]))); s.cover('stomach', s.new(), 21., tubes[0], near=9., within=lambda p, n: p[:, 1] < mid(p)); s.cover('stomach', s.new(), 21., tubes[2], near=9., within=lambda p, n: p[:, 1] >= mid(p))
        t = s.tube('vagus-nerve', 'branch towards the liver', 'left')['p']; c = N.p[s.cel]; k = s.cel[np.linalg.norm(c - t[-1] - [-14, 0, 0], axis=1).argmin()]; s.cord('left-vagus-nerve', t[-1], N.p[k], None, t[-1] - t[-4], N.t[k])

    def throat(s, vagus):
        N = s.N
        for sd, sg in (('left', 1), ('right', -1)):
            p = along(s.tube('trigeminal-nerve', 'lingual', sd)['p'], 2.); g = N.lay(p, 0, -1, -1, N.nerve(f'{sd}-trigeminal-nerve'), true=p, kind=N.TUBE); b = next(x for x in flesh.flesh('tongue') if x['name'] == 'tongue'); q = b['q']; y = np.percentile(q[:, 1], [1, 99]); ok = (q[:, 0] * sg > 1) & (q[:, 1] < y[0] + .67 * (y[1] - y[0])); q = q[ok]; from muscles import Within, spread; z = s.new(); N.tag = 'organ|tongue|'; N.zone[g[-14:]] = z; s.M.sprout(q[spread(s.rng, q, 13, first=p[-1])], np.zeros((13, 3)), z, Within(b['q'], b['step']), 3., 1.); N.zone[g[-14:]] = -1
            a, ta = s.leave(vagus[sd], 1480); F, _ = face('pharynx'); m = np.flatnonzero((F.v[:, 0] * sg > 8) & (np.abs(F.v[:, 2] - 1462) < 6) & (F.v[:, 1] > np.median(F.v[:, 1]))); b = F.v[m[np.linalg.norm(F.v[m] - a, axis=1).argmin()]]; j = s.cord(f'{sd}-vagus-nerve', a, b, None, ta, [-.5 * sg, -.3, -.6]); s.cover('pharynx', s.new(), 14., j[-3:], near=8., within=lambda p, n: (p[:, 0] * sg > .5) & (n[:, 1] > -.3)); s.reach('soft-palate', s.new(), 16., j, within=lambda p, n: p[:, 0] * sg > 0)
