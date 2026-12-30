"""Step 6: closed bodies out of the borders: each layer cut in a front and a back half, with clean rims, then thinned.
Writes tmp/bodies.npz: for every shape points, normals, triangles, picture places, fiber directions, and what each triangle is (0 outer face, 1 inner face, 2 cut face)."""
import os, sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from mesh import TMP, carve, ease, loops, mix, noise, normals, split_four, thin, unit, used
from skin import AHEAD
from wall import END, STEPS, bare_patch, room_for_steps

SWATCH = np.array([.5, .004])                                                # the spot of each picture that holds the color of the cut faces
ERROR = float(os.environ.get('ERROR', 1))
SINK = .07                                                                    # mm between one muscle layer and the next, so that thinning the nets cannot push one through the other


def shell(tri, base, outer, inner, uv, fibre, error, hidden=.15, rows=(.0, .22, .78, 1.), bulge=.18, name='shell', bend=.05, all_over=False, faces=None, seam=None):
    """A closed body between two borders over some triangles. all_over: its picture covers the inner face and the rims too.
    faces: the normals of both borders where they run on past this body's own edge, so that no line shows between it and the next one; seam: 0 where it meets
    that next one, and its rim is flat, 1 where it is cut."""
    more = ([np.ones(len(base))] if seam is None else [seam]) + list(faces or ())
    tri, base, outer, inner, uv, fibre, seam, *faces = used(tri, base, outer, inner, uv, fibre, *more)
    no, ni = normals(outer, tri), -normals(inner, tri)
    if faces:
        rim = np.unique(np.concatenate(loops(tri)))
        no[rim], ni[rim] = unit(faces[0][rim]), -unit(faces[1][rim])
    v, n, f = [outer, inner], [no, ni], [tri, tri[:, ::-1] + len(base)]
    u, g = [uv, uv if all_over else np.broadcast_to(SWATCH, uv.shape)], [fibre, fibre]
    kind = [np.zeros(len(tri), np.uint8), np.ones(len(tri), np.uint8)]
    at = 2 * len(base)
    nb = normals(base, tri)
    for ring in loops(tri):
        if len(ring) < 8:
            continue
        o, i, m = outer[ring], inner[ring], len(ring)
        t = unit(np.roll(base[ring], -1, 0) - np.roll(base[ring], 1, 0))
        out = unit(np.cross(t, nb[ring]))
        thick = np.linalg.norm(o - i, axis=1)[:, None]
        p = np.stack([mix(o, i, s) + out * thick * bulge * seam[ring][:, None] * np.sin(np.pi * s) for s in rows])
        q = np.arange(len(rows) * m).reshape(len(rows), m)
        a, b, c, d = q[:-1].ravel(), np.roll(q, -1, 1)[:-1].ravel(), np.roll(q, -1, 1)[1:].ravel(), q[1:].ravel()
        r = np.concatenate([np.stack([b, a, d], 1), np.stack([b, d, c], 1)])
        p = p.reshape(-1, 3)
        v.append(p); n.append(normals(p, r)); f.append(r + at)
        u.append(np.tile(uv[ring], (len(rows), 1)) if all_over else np.broadcast_to(SWATCH, (len(p), 2))); g.append(np.tile(fibre[ring], (len(rows), 1)))
        kind.append(np.full(len(r), 2, np.uint8))
        at += len(p)
    v, n, f, u, g, kind = (np.concatenate(x) for x in (v, n, f, u, g, kind))
    # first the hidden face alone, coarsely; then all of it finely
    of_point = np.concatenate([np.zeros(len(base), np.uint8), np.ones(len(base), np.uint8), np.full(len(v) - 2 * len(base), 2, np.uint8)])
    h = thin(v, n, f, hidden * ERROR, bend, of_point != 1, name=name)
    kept = np.zeros(len(v), bool)                                            # along a seam the outer edge keeps all its points: thinned one by one, two neighbors would leave cracks between them
    if faces:
        kept[rim] = seam[rim] < .02
    h = thin(v, n, h, error * ERROR, bend, kept, name=name)
    # which face a triangle belongs to follows from its points
    kind = of_point[h].max(1)
    h, v, n, u, g = used(h, v, n, u, g)
    return dict(v=v.astype('f4'), n=n.astype('f4'), f=h.astype('i4'), u=u.astype('f4'), g=g.astype('f4'), k=kind)


def largest(tri, share=1.):
    """The one connected piece with the most triangles, and all others with at least that share of its number."""
    name = connected_components(coo_matrix((np.ones(tri.size), (tri.ravel(), np.roll(tri, 1, 1).ravel())), (tri.max() + 1,) * 2))[1][tri[:, 0]]
    count = np.bincount(name)
    return tri[count[name] >= share * count.max()]


def without_strays(tri, p, inside, least):
    """Without the pieces that hang on by a thread: looked at only where `inside` is above `least`, they are pieces of their own."""
    core = tri[inside[tri].min(1) > least]
    main = largest(core)
    others = core[~np.isin(core, main).any(1)]
    if not len(others):
        return largest(tri)
    c = p[tri].mean(1)
    return largest(tri[cKDTree(p[main].mean(1)).query(c)[0] <= cKDTree(p[others].mean(1)).query(c)[0]])


class Net:
    """Triangles with everything their points carry; cutting keeps it all together."""

    def __init__(self, tri, base, **more):
        self.f, self.p, self.m = tri, base, more

    def cut(self, w):
        """Lay points along the line where w is 0. Gives back this net and, for each triangle, whether it lies where w is above 0."""
        keys = list(self.m)
        p, f, w, more = carve(self.p, self.f, w, [self.m[k] for k in keys])
        net = Net(f, p, **dict(zip(keys, more)))
        return net, w[f].sum(1) > 0

    def __getitem__(self, k):
        return self.m[k]


def main():
    z, F, W, D, C = (np.load(f'{TMP}/{k}.npz') for k in ('skin', 'fields', 'wall', 'folds', 'charts'))
    p, f, zone, a = z['p'], z['f'], z['zone'], z['along_d']
    P, row = W['P'], F['row']
    ring_from, ring_to, tip5, tip6 = (int(W[k]) for k in ('ring_from', 'ring_to', 'tip5', 'tip6'))
    out = {}
    keep_only = set(sys.argv[1].split(',')) if len(sys.argv) > 1 else None

    def put(name, *args, **kw):
        if keep_only and name.split(':')[0].replace('-front', '') not in keep_only:
            return
        # the normals of the whole borders, and how near the next part along the tube is
        net, (k, l), turned = kw.pop('net'), kw.pop('between'), kw.pop('turned', False)
        faces = [net[f'N{k}'], net[f'N{l}']]
        b = shell(*args, name=name.replace(':', '-'), faces=[-x for x in faces[::-1]] if turned else faces, seam=net['seam'], **kw)
        for k, x in b.items():
            out[f'{name}/{k}'] = x
        print(f'{name:32}{len(b["f"]):8}', flush=True)

    # how far inside the outline each layer is cut, in the measure of F['part']
    m = room_for_steps(F)
    m[(zone == 1) | ((zone == 2) & (a[row] > -.01))] = 0
    level = {k: np.sqrt(x * m) for k, x in STEPS.items()}
    part = F['part']
    tz = zone[f]
    eso = (tz == 1).any(1)
    trow = np.where(zone == 2, row, -1)[f].max(1)                             # the last row of the duodenum's grid that a triangle touches
    lone = (zone == 2) & (row > 0)
    L, R, O = F['lengthwise'], F['ringwise'], F['slant']
    uv = lambda side: C[side]

    # how near a place is to where one part of the tube meets the next, and the normals of the whole borders (0 there, 1 from a few mm on)
    cardia = np.where(zone == 1, F['along'], np.where(zone == 2, 99, F['from_cardia']))
    ends = np.where(zone == 2, np.abs(a[row][:, None] - a[[ring_from, ring_to, tip5, tip6]]).min(1), 99)
    seam = np.minimum(ease(cardia, 1.2, 2.6), ease(ends, .3, .9))
    NN = {k: normals(P[k], f) for k in range(7)}
    seams = lambda *ks: dict(seam=seam, **{f'N{k}': NN[k] for k in ks})
    sheet = lambda net, k, l, **kw: dict(net=net, between=(k, l), **kw)

    # ---------------- outer coat: up to the root of the fold of fat on each curve, and not on a patch at the back beside the inlet
    stomach = ~eso & (trow <= ring_to)
    t = ease(m, 0, .25)
    S = mix(part, np.sign(part) * np.minimum(F['lesser'], F['greater']), t)      # mm over the surface to the nearer curve, below 0 on the back
    root = (1.2 + .5 * noise(p, 6, 72)) * np.sqrt(m)
    patch = bare_patch(F['q'][:, :2]) + 1.3 * noise(p, 9, 71) + .5 * noise(p, 3.5, 74)
    net = Net(f[stomach], p, o=P[0], i=P[1] - z['n'] * .065, R=R, uf=uv('front'), ub=uv('back'), patch=patch, S=S, root=root, **seams(0, 1))
    front, side = net.cut(net['S'] - root)
    put('serosa-front', front.f[side], front.p, front['o'], front['i'], front['uf'], front['R'], .046, .046, **sheet(front, 0, 1))
    back, side = net.cut(-net['S'] - root)
    back = Net(back.f[side], back.p, **back.m)
    back, bare = back.cut(back['patch'])
    put('serosa', back.f[~bare], back.p, back['o'], back['i'], back['ub'], back['R'], .048, .046, **sheet(back, 0, 1))

    # ---------------- lengthwise muscle
    net = Net(f[stomach], p, o=P[1] - z['n'] * SINK, i=P[2] - z['n'] * .05, L=L, uf=uv('front'), ub=uv('back'), g=part - level['lengthwise'], **seams(1, 2))
    net, there = net.cut(W['here'])
    net = Net(net.f[there], net.p, **net.m)
    net, side = net.cut(net['g'])
    put('long-muscle-front', largest(net.f[side], .012), net.p, net['o'], net['i'], net['uf'], net['L'], .045, **sheet(net, 1, 2))
    put('long-muscle', largest(net.f[~side], .012), net.p, net['o'], net['i'], net['ub'], net['L'], .055, **sheet(net, 1, 2))

    # ---------------- circular muscle, and its thick end, the ring
    under = SINK + .3 * ease(W['here'], .15, .45) * ease(-part, 1.5, 3)          # on the back it stays well under the lengthwise layer where that covers it: in the fold beside the inlet it broke through
    for name, some in (('circular-muscle', ~eso & (trow <= ring_from)), ('pyloric-sphincter', (trow > ring_from) & (trow <= ring_to))):
        net = Net(f[some], p, o=P[2] - z['n'] * under[:, None], i=P[3], R=R, uf=uv('front'), ub=uv('back'), **seams(2, 3))
        net, side = net.cut(part - level['circular'])
        put(f'{name}-front', net.f[side], net.p, net['o'], net['i'], net['uf'], net['R'], .05, .3, **sheet(net, 2, 3))
        put(name, net.f[~side], net.p, net['o'], net['i'], net['ub'], net['R'], .055, .3, **sheet(net, 2, 3))

    # ---------------- oblique muscle: of each half the one large piece, no loose slivers
    net = Net(f[~eso & (trow <= 0)], p, o=P[3] - z['n'] * .02, i=P[4], O=O, uf=uv('front'), ub=uv('back'), g=part - level['oblique'], hook=W['hook'], **seams(3, 4))
    net, there = net.cut(W['hook'])
    net = Net(net.f[there], net.p, **net.m)
    net, side = net.cut(net['g'])
    put('oblique-muscle-front', without_strays(net.f[side], net.p, net['hook'], .12), net.p, net['o'], net['i'], net['uf'], net['O'], .035, **sheet(net, 3, 4))
    put('oblique-muscle', largest(net.f[~side]), net.p, net['o'], net['i'], net['ub'], net['O'], .035, **sheet(net, 3, 4))

    # ---------------- submucosa and lining, on the finer net
    keep, e, ff = D['keep'], D['e'], D['f']
    up = lambda x: np.concatenate([x[keep], (x[keep][e[:, 0]] + x[keep][e[:, 1]]) / 2])
    frow = up(np.where(zone == 2, row, -1).astype(float))
    N4, N5, N6 = (unit(mix(up(NN[k]), normals(D[f'b{k}'], ff), up(seam)[:, None])) for k in (4, 5, 6))
    for name, o, i, k, end, error in (('submucosa', D['b4'], D['b5'], 'submucosa', tip5, .08), ('lining', D['b5'], D['b6'], 'lining', tip6, .061)):
        net = Net(ff[(frow[ff] <= end).all(1)], D['p'], o=o, i=i, D=up(F['down']), uf=up(uv('front')), ub=up(uv('back')), seam=up(seam), N4=N4, N5=N5, N6=N6)
        net, side = net.cut(up(part) - up(level[k]))
        if name == 'lining':                                                 # here the inner face is the one that shows: it takes the picture
            for half, s, u in (('-front', side, 'uf'), ('', ~side, 'ub')):
                put(name + half, net.f[s][:, ::-1], net.p, net['i'], net['o'], net[u], net['D'], error, .3, **sheet(net, 5, 6, turned=True))
        else:
            put(f'{name}-front', net.f[side], net.p, net['o'], net['i'], net['uf'], net['D'], error, .3, **sheet(net, 4, 5))
            put(name, net.f[~side], net.p, net['o'], net['i'], net['ub'], net['D'], error, .3, **sheet(net, 4, 5))

    # ---------------- the end of the esophagus: four layers, and the jagged line between its own lining and that of the stomach
    turn = np.zeros(len(p))
    ce = z['e_way'].shape[1]
    turn[zone == 1] = np.tile(np.arange(ce) / ce * 2 * np.pi, (zone == 1).sum() // ce)
    rng = np.random.default_rng(12)
    knots = np.sort((np.arange(18) + rng.uniform(-.28, .28, 18)) / 18 * 2 * np.pi)
    teeth = np.where(np.arange(18) % 2 == 0, rng.uniform(.8, 3.1, 18), -rng.uniform(.6, 2.6, 18))
    zig = np.interp(turn, np.concatenate([knots - 2 * np.pi, knots, knots + 2 * np.pi]), np.tile(teeth, 3)) + .25 * np.sin(turn * 23)
    jag = np.where(zone == 1, F['along'], -5) - 12 - np.where(zone == 1, zig, 0)
    zero = np.zeros((len(p), 2))
    for layer, k, l, d, sink in (('long', 1, 2, L, (SINK, .05)), ('ring', 2, 3, R, (SINK, 0)), ('submucosa', 4, 5, L, (0, 0))):
        net = Net(f[eso], p, o=P[k] - z['n'] * sink[0], i=P[l] - z['n'] * sink[1], d=d, u=zero, **seams(k, l))
        net, side = net.cut(part)
        put(f'esophagus-end-front:{layer}', net.f[side], net.p, net['o'], net['i'], net['u'], net['d'], .045, .2, **sheet(net, k, l))
        put(f'esophagus-end:{layer}', net.f[~side], net.p, net['o'], net['i'], net['u'], net['d'], .045, .2, **sheet(net, k, l))
    net = Net(f[eso], p, o=P[5], i=P[6], d=L, u=zero, jag=jag, **seams(5, 6))
    net, side = net.cut(part)
    for half, s in (('-front', side), ('', ~side)):
        one = Net(net.f[s], net.p, **net.m)
        one, above = one.cut(one['jag'])
        put(f'esophagus-end{half}:pale', one.f[above][:, ::-1], one.p, one['i'], one['o'], one['u'], one['d'], .035, .2, **sheet(one, 5, 6, turned=True))
        put(f'esophagus-end{half}:red', one.f[~above][:, ::-1], one.p, one['i'], one['o'], one['u'], one['d'], .035, .2, **sheet(one, 5, 6, turned=True))

    # ---------------- the start of the duodenum: five layers; its coat runs on a little under that of the stomach, so that no dark line shows where the two meet
    r = int(np.argmin(abs(a - END)))
    off, square = z['d_mid'][r], unit(z['d_t'][r] - .4 * AHEAD * (z['d_t'][r] @ AHEAD))       # one flat cut, turned a little to the front
    assert ((p[row == row.max()] - off) @ square).min() > .5
    tuck = np.where((zone == 2) & (row < ring_to), .05, 0)[:, None]
    for layer, k, l, d, first, uvs, error in (('coat', 0, 1, R, ring_to, True, .05), ('long', 1, 2, L, ring_to, False, .06), ('ring', 2, 4, R, ring_to, False, .07), ('submucosa', 4, 5, L, tip5, False, .08), ('lining', 5, 6, L, tip6, False, .06)):
        net = Net(f[(trow > first - (0 if k else 2)) & (trow < len(a))], p, o=P[k] - z['n'] * (SINK if k else tuck), i=P[l] - (z['n'] * .03 if layer != 'lining' else 0), d=d, uf=uv('dfront'), ub=uv('dback'), part=part, **seams(k, l))
        net, on = net.cut(((off - (net['o'] + net['i']) / 2) @ square))      # every layer in the same plane
        net = Net(net.f[on], net.p, **net.m)
        net, side = net.cut(net['part'])
        for name, tri, u in ((f'duodenum-start-front:{layer}', net.f[side], 'uf'), (f'duodenum-start:{layer}', net.f[~side], 'ub')):
            o, i, tri = (net['i'], net['o'], tri[:, ::-1]) if layer == 'lining' else (net['o'], net['i'], tri)
            put(name, tri, net.p, o, i, net[u], net['d'], error, .06 if layer == 'coat' else .2, **sheet(net, k, l, turned=layer == 'lining'))
    if keep_only and os.path.exists(f'{TMP}/bodies.npz'):
        old = np.load(f'{TMP}/bodies.npz')
        out = {**{k: old[k] for k in old.files if k not in out}, **out}
    np.savez(f'{TMP}/bodies.npz', **out)
    print('all', sum(len(x) for k, x in out.items() if k.endswith('/f')))


if __name__ == '__main__':
    main()
