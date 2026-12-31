"""Step 7b: the strips of fat along both curves, drawn by rule: lumps like cells of 3 to 7 mm, the vessels half sunk in the side one sees, reaching
up to the wall, and a clear membrane out to a torn edge. Writes tmp/fat.npz."""
import numpy as np
from scipy.spatial import cKDTree
from bodies import shell
from mesh import TMP, carve, ease, even_out, mix, noise, unit
from paint import cells
from vessels import Wall, curves


def grid(m, k):
    i = np.arange(m * k).reshape(m, k)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def lump(p, over, seed, soft):
    d = np.clip(cells(p, over, seed, over * .25) / (over * soft), 0, 1)
    return np.sqrt(1 - (1 - d) ** 2 + 1e-4)


STRIP = {  # curve; how wide the sheet is (mm); where the belt of fat begins and ends; how thick to each side; ends before the inlet and behind the outlet; lower edge in the picture (mm)
    'lesser-fat': (0, 24., (-3.2, -1.6, 13.5, 20.), 2.9, (-5, 2), 38.5), 'curve-fat': (1, 31., (-3.2, -1.4, 19., 26.), 3.0, (6, 4), 4.)}
PAPER = (328., 66.)                                                          # the picture of both strips, laid flat: mm wide and high


def lobes(p):
    return lump(p, 7.5, 204, .42), lump(p, 4.2, 205, .42), lump(p, 2.4, 206, .40)


def main():
    wall = Wall()
    V = np.load(f'{TMP}/vessels.npz')
    paths = [V[f'path{i}'] for i in V['ids']]
    out = {}
    for name, (c, reach, belt, thick, ends, low) in STRIP.items():
        curve = curves(wall)[c]
        step = .6
        s, t = np.arange(ends[0], curve.length + ends[1], step), np.arange(-2.4, reach, step)
        S, Tt = np.meshgrid(s, t, indexing='ij')
        S, Tt = S.ravel(), Tt.ravel()
        mid = curve.at(S, Tt)
        f = grid(len(s), len(t))
        a = curve.way('a', np.clip(S, 0, curve.length))
        o = curve.way('o', np.clip(S, 0, curve.length))
        flat = np.cross(o, a)
        # where the curve bends in, the sheet gets short: there it ends sooner
        near_ = curve.at(S + .5, Tt) - curve.at(S - .5, Tt)
        short = np.linalg.norm(near_, axis=1)
        room = ease(short, .30, .62)
        # how much fat there is
        frac = (curve.length - S) / curve.length                              # greater curve: 0 at the outlet, 1 at the notch
        t0, t1, t2, t3 = belt
        where = ease(Tt + .6 * noise(mid, 9, 201), t0, t1) * mix(.42, 1, ease(Tt + 1.5 * noise(mid, 12, 221), 1, 10)) * (1 - ease(Tt + 2.6 * noise(mid, 12, 202) + 1.2 * noise(mid, 5, 203), t2, t3))
        if name == 'curve-fat':                                              # toward the spleen the strip is mostly membrane, with fat along the short vessels
            upper = ease(frac, .69, .75)                                      # toward the spleen the belt gets thin and patchy, and the short vessels come out of it
            dome = .5 * ease(Tt + .6 * noise(mid, 9, 201), t0, t1) * (1 - ease(Tt + 3 * noise(mid, 9, 218) + 1.5 * noise(mid, 4, 219), 12, 21)) * mix(ease(noise(mid, 8, 220), -1.4, .1), 1, 1 - ease(Tt, 2, 7))
            where = mix(where, dome, upper)
            where *= ease(S, 0, 14) * ease(curve.length - S, -2, 6)
        else:
            where *= ease(S, -5, 4) * ease(curve.length - S, -2, 7)
        where = where * room
        h1, h2, h3 = lobes(mid)
        lumps = .22 + .42 * h1 + .26 * h2 + .12 * h3
        h = thick * (1 + .35 * noise(mid, 21, 207)) * lumps * where ** .7 - .55 * (1 - where)
        h = even_out(f, h, 2)
        back = lump(mid + a * 40, 7.5, 208, .42) * .45 + .30 * lump(mid + a * 40, 4.2, 209, .42) + .25
        hb = thick * (2.3 if name == 'curve-fat' else 1.1) * back * where ** .7 - .55 * (1 - where)      # the greater omentum measured 5 to 15.5 mm; its bulk lies behind the vessels
        hb = even_out(f, hb, 2)
        # the vessels lie in it and show
        up = np.maximum(h, 0)
        near = cKDTree(mid)
        high = lambda q: q[((q[:, :3] - mid[near.query(q[:, :3])[1]]) * a[near.query(q[:, :3])[1]]).sum(1) > -1.2]      # where the stems of the back wall dive through it: no pits round them
        big = np.concatenate([high(q) for q, k, w in zip(paths, V['kinds'], V['wheres']) if k != 'nerve' and w == name.split('-')[0].replace('curve', 'greater')])
        d, i = cKDTree(big[:, :3]).query(mid, k=24)
        r = big[i, 3]
        w = big[i, :3] - mid[:, None]
        z = np.einsum('ijk,ik->ij', w, a)
        side = np.sqrt(np.maximum((w ** 2).sum(2) - z ** 2, 0))
        roof = np.where(z > -.6, z + .30 * r + np.maximum(side - r * .95, 0) * 1.25, 9)      # bedded in it to a little above the middle
        up = np.minimum(up, np.maximum(roof.min(1), .25))
        floor = np.where((side < r + .4) & (z < 2.6), r - z + .5, -9).max(1)
        hb = np.where(h > 0, np.maximum(np.maximum(hb, .15), np.minimum(floor, 3.2)), hb)
        up, hb = even_out(f, up, 1), even_out(f, hb, 1)
        base, paper = mid, np.stack([(S - ends[0] + .5) / PAPER[0], (Tt + low) / PAPER[1]], 1)
        net = [mid + a * up[:, None], mid - a * np.maximum(hb, .02)[:, None], flat, paper]
        v, g, x, more = carve(base, f, np.minimum(h, hb + .3), net)
        g = g[x[g].sum(1) > 0]
        n = np.cross(v[g[:, 1]] - v[g[:, 0]], v[g[:, 2]] - v[g[:, 0]])
        if np.einsum('ij,ij->', n, np.cross(np.broadcast_to([0, 0, 0], n.shape), n) + a[0] * 1.) < 0:
            g = g[:, ::-1]
        b = shell(g, v, more[0], more[1], more[3], more[2], .068, .3, rows=(0., .5, 1.), bulge=.5, name=name, bend=.05, all_over=True)
        out |= {f'{name}/{k}': y for k, y in b.items()}
        print(name, len(b['f']))
        # the membrane, to a torn edge; only a narrow hem of it, for over the dark ground a wide clear sheet turns gray and looks like a rag
        edge = reach - (mix(8.5, 4.5, upper) if name == 'curve-fat' else 6.5) + 2.6 * noise(mid, 13, 211) + 1.7 * noise(mid, 5, 212) + .9 * noise(mid, 2.2, 213) - 5 * (1 - ease(S, ends[0], ends[0] + 10)) - 5 * (1 - ease(curve.length + ends[1] - S, 0, 10)) - Tt
        holes = 1.15 - ease(noise(mid, 8, 214), .55, 1.0) * ease(Tt, belt[2], belt[3]) * 1.4
        thin_ = np.minimum.reduce([edge, (short - .34 - .08 * noise(mid, 4, 217)) * 12, holes, S - ends[0] - 1 - .8 * noise(mid, 4, 215), curve.length + ends[1] - 1 - S - .8 * noise(mid, 4, 216), 2.2 - np.minimum(h, 3) * 2, (where - .16) * 12])
        v, g, x, more = carve(base, f, thin_, [mid + a * .06, mid - a * .06, flat, paper])
        g = g[x[g].sum(1) > 0]
        n = np.cross(v[g[:, 1]] - v[g[:, 0]], v[g[:, 2]] - v[g[:, 0]])
        if (n @ a.mean(0)).sum() < 0:
            g = g[:, ::-1]
        b = shell(g, v, more[0], more[1], more[3], more[2], .06, .06, rows=(0., 1.), bulge=0., name=name + '-membrane', bend=.035, all_over=True)
        out |= {f'{name}:membrane/{k}': y for k, y in b.items()}
        print(name, 'membrane', len(b['f']))
    np.savez(f'{TMP}/fat.npz', **out)


if __name__ == '__main__':
    main()
