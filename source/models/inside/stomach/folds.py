"""Step 5: the folds of the lining, drawn by rule: a pattern that settles by itself at an even spacing (Swift and Hohenberg's equation, as for ripples),
an uneven net on the dome, long winding folds down the body, mainly lengthwise and joined by short cross folds, with four straight ones that do not join
along the lesser curve.
Writes tmp/folds.npz: on the finer net of the stomach the skin's points and the last two borders, folds included."""
import numpy as np
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from mesh import TMP, distance_over, ease, even_out, mix, noise, slopes, split_four, stiffness, unit
from wall import FOLD

APART, HIGH = FOLD['apart'], FOLD['high']


def pattern(v, f, d, stretch, against, wind, target, hold, on, net):
    """What lets a pattern settle, -1 to 1. d: the way folds like to run; stretch: how much longer than wide the meshes are; against: how much folds that run across are held back;
    wind: how far (radians) that way swings to and fro; net: how gladly folds join; target: a number to follow where hold is above 0; on: 0 where there are no folds."""
    mid = v[f].mean(1)
    t = unit(d[f].mean(1) + 1e-9)
    swing = (wind[f].mean(1) * noise(mid, 18, 64))[:, None]
    t = t * np.cos(swing) + np.cross(unit(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])), t) * np.sin(swing)
    s = stretch[f].mean(1)[:, None, None]
    tt = t[:, :, None] * t[:, None]
    even = (1 + .16 * noise(mid, 30, 61))[:, None, None]                        # not everywhere the same distance
    K, M = stiffness(v, f, even * (np.eye(3) + s * tt))
    K2 = stiffness(v, f, even * against[f].mean(1)[:, None, None] * (1 + s) * tt)[0]
    k = 2 * np.pi / APART
    Mi = diags(1 / M)
    A = identity(len(v)) - Mi @ K / k ** 2
    r, dt = .45, .4
    step = splu((identity(len(v)) * (1 - dt * r) + dt * (A @ A + Mi @ K2 / k ** 2)).tocsc())
    full = np.sqrt(4 * r / 3)

    def settle(u, turns):
        u = u * full
        for i in range(turns):
            u = step.solve(u + dt * (-u ** 3 - net * u * u + .7 * hold * (target - u)))
            u *= mix(.8, 1, on)
        return u / full
    return settle


def ties(v, f, w, every):
    """Short folds across the long ones, 0 to 1: pieces of rings, each groove with its own, so that none runs on far."""
    turns = (w + 5 * noise(v, 16, 71)) / every + .8 * noise(v, 9, 72)
    G, area, _ = slopes(v, f)
    steep = np.sqrt(sum((g @ turns) ** 2 for g in G))                           # how fast the count climbs, for each triangle
    steep = np.bincount(f.ravel(), np.repeat(steep * area, 3), len(v)) / np.bincount(f.ravel(), np.repeat(area, 3), len(v))
    off = np.abs(turns - np.round(turns)) / np.maximum(steep, .4 / every)        # mm to the middle of the nearest
    return np.exp(-(off / 2.1) ** 2) * ease(noise(v, 11, 73), -.2, .05)


def waver(v, n, u, far, over):
    """The same pattern with each spot taken from up to `far` mm beside it: the folds wind."""
    aside = np.stack([noise(v, over, k) for k in (74, 75, 76)], 1) * np.asarray(far)[:, None]
    aside -= (aside * n).sum(1)[:, None] * n
    d, i = cKDTree(v).query(v + aside, 6)
    near = 1 / (d + .05) ** 2
    return (u[i] * near).sum(1) / near.sum(1)


def main():
    z, F, W = np.load(f'{TMP}/skin.npz'), np.load(f'{TMP}/fields.npz'), np.load(f'{TMP}/wall.npz')
    p, n, keep, sf = z['p'], z['n'], F['keep'], F['sf']
    P, way = W['P'], F['way']
    back = np.full(len(p), -1)
    back[keep] = np.arange(len(keep))
    g = back[sf]
    v = P[6][keep]
    lesser = distance_over(p[keep], g, back[np.flatnonzero(np.isin(np.arange(len(p)), keep) & (F['lesser'] < .7))])
    side = np.sign(F['part'][keep]) * lesser                                  # mm from the lesser curve, below 0 on the back wall
    K, M = stiffness(v, g)
    side = splu((diags(M) + 12 ** 2 * K).tocsc()).solve(M * side)               # evened out, so that the long folds beside it run straight over its bumps
    lesser = mix(np.abs(side), lesser, ease(lesser, 28, 45))
    w, cardia, ring = way[keep], F['from_cardia'][keep], F['from_ring'][keep]
    lower = ease(w, 85, 135)
    canal = 1 - ease(lesser, 17, 25)
    canal *= ease(cardia, 1, 9)
    body = ease(w, 20, 60)
    stretch = mix(.05, .3, np.maximum(body, 1 - ease(lesser, 18, 32)))           # small: or folds that run slantwise would lie further apart than the others
    against = mix(0, mix(.40, .75, np.maximum(lower * .8, 1 - ease(lesser, 18, 32))), np.maximum(body, 1 - ease(lesser, 18, 42)))
    wind = mix(mix(1.2, 1, body), .3, np.maximum(lower, 1 - ease(lesser, 18, 32)))
    wander = 1.3 * noise(p[keep], 24, 31)
    target = np.cos(2 * np.pi * (side - APART / 2 + wander) / APART)
    on = 1 - ease(w, 140, 157)
    on *= ease(cardia, 2, 10)
    net = np.interp(w, [40, 90, 130], [1, .6, .4]) * (1 - ease(canal, 0, .6))
    settle = pattern(v, g, F['down'][keep], stretch, against, wind, target, canal, on, net)
    u = settle(mix(np.random.default_rng(5).normal(size=len(v)) * .3, target, canal), 320)
    free = (1 - ease(canal, 0, .5)) * on
    u = np.maximum(u, 1.2 * ties(v, g, w, 22) * free)
    u = settle(waver(v, n[keep], u, 5.5 * (1 - .85 * canal), 17), 30)      # widths and joints heal, the large bends stay
    u = waver(v, n[keep], u, 3.2 * (1 - .85 * canal), 13)
    print('share of the pattern that stands up', (u > 0).mean().round(2), 'range', u.min().round(2), u.max().round(2))
    # on to the end of the lip, on the same points
    row, zone = F['row'], z['zone']
    more = np.setdiff1d(np.flatnonzero((zone == 2) & (row <= int(W['tip6']))), keep)
    fill = lambda x, other=0.: np.concatenate([x, np.full(len(more), other)])
    close = 1 - ease(lesser, 20, 42)                                            # near the lesser curve the wall bends so tightly that the tops of the folds draw together
    u, canal, close, on, w, cardia, ring = fill(u), fill(canal), fill(close), fill(on), fill(w, 220.), fill(cardia, 99.), fill(ring)
    keep = np.concatenate([keep, more])
    back[keep] = np.arange(len(keep))
    g = z['f'][(zone[z['f']] != 1).all(1) & ((zone[z['f']] != 2) | (row[z['f']] <= int(W['tip6']))).all(1)]
    g = back[g]
    assert (g >= 0).all()
    # how high each stretch of a fold stands
    q = p[keep]
    size = (1 + .22 * noise(q, 17, 32)) * mix(1, .72, close) * on * mix(1, .85, ease(w, 60, 20))
    e, fine = split_four(g, len(keep))
    up = lambda x: np.concatenate([x, (x[e[:, 0]] + x[e[:, 1]]) / 2])
    uf = even_out(fine, up(u + (.16 * noise(p[keep], 5.5, 62) + .12 * noise(p[keep], 9, 63)) * (1 - .6 * canal)), 2)
    q2, n2 = up(p[keep]), unit(up(n[keep]))
    b4, b5, b6 = (up(P[k][keep]) for k in (4, 5, 6))
    size = up(size)
    inward = unit(even_out(fine, b6 - b4, 6))
    foot = mix(-.93, -.70, up(close))                                           # packed side by side: the feet of two neighbors meet in a narrow groove
    t = np.clip((uf - foot) / (1 - foot), 0, 1)
    fold = np.sin(np.pi / 2 * t) ** 1.08
    t5 = np.clip((uf - foot - .30) / (.70 - foot), 0, 1)
    core = np.sin(np.pi / 2 * t5) ** 1.1
    fold *= 1 + .13 * noise(q2, 5.5, 45) + .07 * noise(q2, 3, 46)               # plump, not even like a pipe
    small = .10 * noise(q2, 3.4, 41) + .05 * noise(q2, 1.9, 42)                 # the lining's own small swellings, 1 to 6 mm across
    calm = up(ease(ring, 12, 26)) * up(ease(cardia, 0, 6))
    few = .55 * np.clip(even_out(fine, up(W['sl2'][keep]), 1), -.3, 2) * up(ease(w, 146, 160) * (1 - ease(w, 172, 190)))      # a few fine ridges in the antrum
    h6 = HIGH * size * fold + small * calm + .5 * few
    h5 = (HIGH - .35) * size * core + .25 * few
    h6, h5 = even_out(fine, h6, 2), even_out(fine, h5, 2)
    b6, b5 = b6 + inward * h6[:, None], b5 + inward * np.minimum(h5, h6 - .1).clip(0)[:, None]
    np.savez(f'{TMP}/folds.npz', keep=keep, e=e, f=fine, p=q2, n=n2, b4=b4, b5=b5, b6=b6, h=h6, u=uf)
    there = up(on * (1 - close)) > .95
    print('share of the folds lower than 0.5 mm', (h6[there] < .5).mean().round(2), '; standing to half their height', (h6[there] > HIGH / 2).mean().round(2))
    print('fine net', len(q2), len(fine), 'points and triangles; folds up to', round(h6.max(), 2), 'mm; half of them above', round(np.median(h6[t > .9]), 2))


if __name__ == '__main__':
    main()
