"""Step 5: the picture on the gland, outside and on its cut faces. Colors measured in photographs of living glands (research/inside/pancreas/swatches.json,
balanced against the white gauze by its author); which lobule is paler and where a fine vessel runs is drawn by rule. Writes tmp/skin.npz and tmp/gland.png."""
import numpy as np
from atlas import charts, lay, picture, split
from gland import block
import lobes
from lobes import meet, relief, skin_points, smooth_body, throw, warp
from mesh import TMP, ease, noise, unit
from scipy import ndimage as nd
from scipy.spatial import cKDTree

hexa = lambda h: np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
FLESH, GROOVE, FAT = hexa('#db9c86'), hexa('#c44a4a'), hexa('#cf952b')
FAT = hexa('#e6b07c')                                                        # between the cooled fat of the one photograph and living fat: by eye
rand = lambda k, a: np.modf(np.abs(np.sin(k * a) * 43758.5453))[0][:, None]
mix = lambda a, b, t: a + (b - a) * t


def twigs():
    """Fine vessels on the lobules: each comes out of a groove, runs toward the middle of its lobule, forks and thins out. Points and half widths (mm) on the smooth body."""
    rng = np.random.default_rng(23)
    b, d, even = smooth_body()
    p, n = skin_points(rng, 60000)
    e, h, one = meet(warp(p), 'coarse')
    p, one = p[e[:, 0] < .3], one[e[:, 0] < .3]
    keep = throw(p, np.full(len(p), 1.25), 1., 6000)
    p, one = p[keep], one[keep]
    middle = lobes.SEEDS['coarse'][0]
    live = dict(p=p, t=unit(middle[one] - p), w=rng.uniform(.045, .10, len(p)), left=rng.uniform(1.6, 5.0, len(p)))
    P, W, step, k = [], [], .14, 0
    while len(live['p']) and k < 60:
        p, t, w = live['p'], live['t'], live['w']
        n = unit(b.slope(even, p, .8)); t = t + rng.normal(size=t.shape) * .30; t = unit(t - n * (t * n).sum(1, keepdims=True))
        p = p + t * step; p = p - n * b.at(d, p)[:, None]
        P.append(p); W.append(w)
        live = dict(p=p, t=t, w=w * .965, left=live['left'] - step)
        fork = np.flatnonzero((rng.random(len(p)) < .055) & (live['left'] > .8))
        if len(fork):
            side = np.cross(n[fork], t[fork]) * rng.choice([-1, 1], len(fork))[:, None]
            more = dict(p=p[fork], t=unit(t[fork] + .8 * side), w=live['w'][fork] * .72, left=live['left'][fork] * .7)
            live['t'][fork] = unit(t[fork] - .3 * side)
            live = {q: np.concatenate([live[q], more[q]]) for q in live}
        go = live['left'] > 0
        if k > 6:
            go &= meet(warp(live['p']), 'coarse')[0][:, 0] > .16                 # it does not cross into the next lobule
        live = {q: a[go] for q, a in live.items()}
        k += 1
    P, W = np.concatenate(P), np.concatenate(W)
    print(len(keep), 'fine vessels,', len(P), 'points')
    return cKDTree(P), W


def threads(p, net):
    """1 on a fine vessel, 0 beside it."""
    d, i = net[0].query(p, k=3, distance_upper_bound=.5, workers=3)
    w = np.append(net[1], .05)[i]
    return (np.exp(-(d / w) ** 2) * (w / .10).clip(0, 1) ** .5).max(1)


NET = None


def outside(p):
    global NET
    if NET is None:
        NET = twigs()
    b, d, even = smooth_body()
    n = unit(b.slope(even, p, .8)); p = p - n * b.at(d, p).clip(-2.5, 2.5)[:, None]      # back onto the smooth body, where the relief was drawn
    _, a = relief(p)
    c = FLESH * mix(.93, 1.09, rand(a['one'], 3.17)) * mix(.95, 1.07, rand(a['two'], 7.91))
    c = c * mix(np.array([1., 1.035, 1.05]), np.array([1.01, .955, .93]), .7 * rand(a['one'], 9.7) + .3 * rand(a['two'], 5.3))      # some more yellow, some more pink
    c = c * (1 + .05 * noise(p, 1.4, 11) + .035 * noise(p, .55, 12))[:, None]
    blush = ease(noise(p, 9, 13) + .4 * noise(p, 3, 14), .1, 1.1)[:, None]
    c = mix(c, c * [1.0, .86, .84], blush * .8)
    top = ease(a['e'], .5, 2.2)[:, None]
    c = mix(c * [.99, .90, .88], c * [1.02, 1.02, 1.0], top)
    g1 = (.66 * np.exp(-(a['e'] / .36) ** 1.4) + .36 * np.exp(-(a['e'] / 1.0) ** 1.6)) * ease(a['h'], .25, .85)
    g2 = np.exp(-(a['e2'] / .19) ** 1.4) * a['h2'] * .50
    c = mix(c, GROOVE * mix(.72, 1.0, ease(noise(p, 2.2, 15), -.6, .8)[:, None]), np.maximum(g1 * .88, g2)[:, None])
    c = mix(c, GROOVE * .92, (.66 * threads(p, NET))[:, None])
    f = FAT * (1 + .07 * noise(p, 1.3, 31) + .05 * noise(p, .5, 32))[:, None]
    return mix(c, f, a['fat'][:, None] * .94)


def cut(p):
    w = warp(p)
    e, h, one = meet(w, 'coarse'); e2, h2, two = meet(w, 'fine')
    c = FLESH * .94 * mix(.90, 1.08, rand(two, 7.91)) * mix(.95, 1.05, rand(one, 3.17))
    grain = noise(p, .55, 41) + .6 * noise(p, .28, 42)
    c = c * (1 + .085 * grain)[:, None]
    c = mix(c, c * [1, .88, .84], ease(noise(p, 5, 43), .1, .9)[:, None] * .7)
    pale = hexa('#ecd0ba')
    s = np.exp(-(e[:, 0] / .30) ** 1.6) * (.35 + .65 * h[:, 0]); s2 = np.exp(-(e2[:, 0] / .17) ** 1.6) * (.25 + .6 * h2[:, 0])
    red = ease(noise(p, 1.9, 45), .1, .8)[:, None]
    c = mix(c, mix(pale, GROOVE, .25 + .6 * red), np.maximum(.8 * s, .62 * s2)[:, None])
    corner = np.exp(-(e2[:, 1] / .30) ** 2) * ease(noise(p, 1.6, 46), .15, .7)  # where three lobules meet, here and there: a small vessel or the pale end of a duct
    c = mix(c, np.where((noise(p, 4, 47) > 0)[:, None], hexa('#f0dfc8'), GROOVE * .8), (.85 * ease(corner, .4, .7))[:, None])
    return c


def main():
    z = np.load(f'{TMP}/gland.npz')
    b, d, _ = block()
    d = nd.gaussian_filter(d, 1.5)
    names = sorted({k.split('/')[0] for k in z.files})
    V, N, F, K, P, at = [], [], [], [], [], 0
    for i, k in enumerate(names):
        V.append(z[f'{k}/v'].astype(float)); N.append(z[f'{k}/n'].astype(float)); F.append(z[f'{k}/f'] + at); K.append(z[f'{k}/kind']); P.append(np.full(len(F[-1]), i)); at += len(V[-1])
    v, n, f, kind, part = np.concatenate(V), np.concatenate(N), np.concatenate(F), np.concatenate(K), np.concatenate(P)
    face, even = unit(n[f].mean(1) + 1e-6), unit(b.slope(d, v[f].mean(1), .8))
    steep = (face * even).sum(1) < .62                                       # the side of a deep groove is laid flat by itself, or its picture would be stretched
    way = np.where(((kind == 0) & ~steep)[:, None], even, face)
    lab, ax = charts(v, f, way, 16, tile=26)
    uv, scale = lay(v, f, lab, ax)
    full = picture(f'{TMP}/gland.png', v, f, uv, lambda p, t, _: np.where(kind[t][:, None] == 1, cut(p), outside(p)))
    print(lab.max() + 1, 'charts,', round(scale, 1), 'dots for a mm,', round(full * 100), '% of the picture used')
    v2, f2, u2, n2 = split(v, f, uv, n)
    out = {}
    for i, k in enumerate(names):
        g = f2[part == i]
        keep, h = np.unique(g, return_inverse=True)
        out[f'{k}/v'], out[f'{k}/n'], out[f'{k}/u'], out[f'{k}/f'] = v2[keep].astype(np.float32), n2[keep].astype(np.float32), (u2[keep] / 2048).astype(np.float32), h.reshape(-1, 3)
    np.savez(f'{TMP}/skin.npz', **out)


if __name__ == '__main__':
    main()
