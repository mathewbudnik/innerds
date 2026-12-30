"""Step 3: what the wall needs to know at every point of the skin. Writes tmp/fields.npz.

  high     0 at the top of the dome, 1 at the outlet: a soap film; its level lines are the rings of the circular layer, whorl on the dome included
  ringwise, lengthwise   which way the fibers of the circular and of the lengthwise layer run (the second from a film that starts at the cardia)
  way      mm along the stomach, from the top of the dome (the mean of each ring)
  inset    how far inside its outline a spot lies, seen square on from the front (mm; below 0: on the back)
  part     sign(front or back) * sqrt(inset): straight across the outline, so that one can cut along it
  room     half the width of the outline there: where it is narrow, the steps of the cut get closer
  lesser, greater   mm to the lesser and to the greater curve"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from mesh import TMP, distance_over, ease, edges, even_out, film, mix, run, slope_at_points, stiffness, unit, used
from skin import AHEAD, FRAME, MIDDLE, RIGHT, UP

DOME = np.array([59., -119, 1157])
NOTCH = np.array([-38.5, 40])                                                # the crease between esophagus and dome, seen square on: mm from MIDDLE


def crossing(v, f, w):
    """The line where w is 0, as short pieces of line."""
    out = []
    for k in range(3):
        a, b = f[:, k], f[:, (k + 1) % 3]
        t = np.where((w[a] < 0) != (w[b] < 0), w[a] / np.where(w[a] == w[b], 1, w[a] - w[b]), np.nan)
        out.append(v[a] + t[:, None] * (v[b] - v[a]))
    out = np.stack(out, 1)
    good = ~np.isnan(out[:, :, 0])
    two = good.sum(1) == 2
    return out[two][good[two]].reshape(-1, 2, 3)


def main():
    z = np.load(f'{TMP}/skin.npz')
    p, f, n, zone, start = z['p'], z['f'], z['n'], z['zone'], z['start']
    ce, cd = z['e_way'].shape[1], z['d_way'].shape[1]
    a = z['along_d']
    # which point is which: rows of the two grids
    row = np.zeros(len(p), int)
    row[zone == 1] = np.arange((zone == 1).sum()) // ce
    row[zone == 2] = np.arange((zone == 2).sum()) // cd
    along = np.full(len(p), np.nan)
    along[zone == 1], along[zone == 2] = z['along_e'][row[zone == 1]], a[row[zone == 2]]

    # ---- the stomach alone: the two films
    last = np.argmin(abs(a - 0))
    mine = ~((zone == 1) & (row > 0)) & ~((zone == 2) & (row > last))
    sf = f[mine[f].all(1)]
    keep = np.unique(sf)
    back = np.full(len(p), -1)
    back[keep] = np.arange(len(keep))
    g, v = back[sf], p[keep]
    K, area = stiffness(v, g)
    at_dome = np.flatnonzero(np.linalg.norm(v - DOME, axis=1) < 5)
    at_ring = back[np.flatnonzero((zone == 2) & (row == last))]
    at_cardia = back[np.flatnonzero((zone == 1) & (row == 0))]
    high = film(K, np.concatenate([at_dome, at_ring]), np.concatenate([0 * at_dome, 0 * at_ring + 1]))
    star = film(K, np.concatenate([at_cardia, at_ring]), np.concatenate([0 * at_cardia, 0 * at_ring + 1]))
    nn = n[keep]
    flat = lambda w: unit(w - nn * np.einsum('ij,ij->i', w, nn)[:, None])
    down, fan = flat(slope_at_points(v, g, high)), flat(slope_at_points(v, g, star))
    for _ in range(6):
        down, fan = flat(even_out(g, down, 1)), flat(even_out(g, fan, 1))
    ringwise = np.cross(nn, down)

    # ---- mm along the stomach: the mean way of each ring
    G = np.linalg.norm(slope_at_points(v, g, high), axis=1).clip(1e-6)
    order = np.argsort(high)
    bins = np.linspace(0, len(order), 121).astype(int)
    mid = np.array([high[order[i:j]].mean() for i, j in zip(bins, bins[1:])])
    slow = np.array([(area[order[i:j]].sum()) / (area[order[i:j]] * G[order[i:j]]).sum() for i, j in zip(bins, bins[1:])])      # mm for one unit of the film
    knots, mm = np.concatenate([[0], mid, [1]]), None
    speed = np.interp(knots, mid, slow)
    mm = np.append(0, np.cumsum(np.diff(knots) * (speed[1:] + speed[:-1]) / 2)) + 5
    way = np.interp(high, knots, mm)

    # ---- seen square on: how far inside the outline
    face = even_out(f, n @ AHEAD, 3)
    tubes = [(zone == 1, z['e_way'], z['e_t']), (zone == 2, z['d_way'], z['d_t'])]
    for who, ways, t in tubes:                                               # on a tube: exactly through its middle line
        m = unit(AHEAD - t * (t @ AHEAD)[:, None])
        face[who] = np.einsum('ijk,ik->ij', ways, m).ravel()
    e = edges(f)[0]
    for _ in range(3):                                                       # islands of the other side, from shallow dents near the outline, join what surrounds them
        same = e[(face[e[:, 0]] > 0) == (face[e[:, 1]] > 0)]
        name = connected_components(coo_matrix((np.ones(len(same)), same.T), (len(p),) * 2))[1]
        small = np.bincount(name)[name] < 6000
        face[small] = -np.sign(face[small]) * 1e-3
        if not small.any():
            break
    q = (p - MIDDLE) @ FRAME.T
    seg = (crossing(p, f, face) - MIDDLE) @ FRAME.T
    dense = np.concatenate([seg[:, 0, :2] + t * (seg[:, 1, :2] - seg[:, 0, :2]) for t in np.linspace(0, 1, 6)])
    tree = cKDTree(dense)
    inset = tree.query(q[:, :2])[0]
    part = np.sign(face) * np.sqrt(inset)
    room_at = np.zeros(120)
    s_front = face[keep] > 0
    level = np.clip((high * 120).astype(int), 0, 119)
    np.maximum.at(room_at, level[s_front], inset[keep][s_front])
    from scipy.ndimage import gaussian_filter1d
    room = np.full(len(p), 9.)
    room[keep] = np.interp(high * 120 - .5, np.arange(120), gaussian_filter1d(room_at, 2.5, mode='nearest'))

    # ---- the two curves: the outline of the stomach, on the side of the liver and on the other
    on = np.flatnonzero((abs(face) < .06) & np.isin(np.arange(len(p)), keep))
    c2d = q[:, :2]
    bay = beside(c2d)                                                     # below 0: on the side of the lesser curve
    lesser = np.full(len(p), 99.)
    greater = np.full(len(p), 99.)
    L, R = on[bay[on] < 0], on[bay[on] > 0]
    lesser[keep] = distance_over(v, g, back[L])
    greater[keep] = distance_over(v, g, back[R])
    # ---- the oblique fibers: from the crease of the notch over dome, front and back wall, down to the antrum
    crease = (np.linalg.norm(q[:, :2] - NOTCH, axis=1) < 2.2)[keep]
    end = way > mm[-1] - 62
    sling = film(K, np.concatenate([np.flatnonzero(crease), np.flatnonzero(end)]), np.concatenate([np.zeros(crease.sum()), np.ones(end.sum())]))
    slant = flat(slope_at_points(v, g, sling))
    for _ in range(8):
        slant = flat(even_out(g, slant, 1))
    # the star runs into the bands along the greater curve and round the outlet, which follow the long axis
    turn = np.maximum(1 - ease(greater[keep], 12, 36), ease(way, 100, 150))[:, None] * ease(distance_over(v, g, at_cardia), 6, 30)[:, None]
    lengthwise = flat(mix(fan, down, turn))
    for _ in range(4):
        lengthwise = flat(even_out(g, lengthwise, 1))
    full = lambda x, other: (lambda o: (o.__setitem__(keep, x), o)[1])(np.full((len(p), *x.shape[1:]), other, float))
    lengthwise_all, ringwise_all, slant_all = full(lengthwise, 0), full(ringwise, 0), full(slant, 0)
    for who, ways, t in tubes:
        t3 = np.repeat(t, ways.shape[1], 0)
        t3 = unit(t3 - n[who] * np.einsum('ij,ij->i', t3, n[who])[:, None])
        mine_t = np.flatnonzero(who)
        lone = ~np.isin(mine_t, keep)
        t3 *= np.sign((t3[~lone] * lengthwise_all[mine_t[~lone]]).sum())         # the same way as the stomach's own field, where both reach: between opposite arrows the grain breaks into zigzags
        lengthwise_all[mine_t[lone]] = t3[lone]
        ringwise_all[mine_t[lone]] = np.cross(n[who], t3)[lone]
    # just below the inlet the front is narrow, however wide the stomach is further off on the same level: steps of full size would meet there and close the opening
    from_cardia = distance_over(v, g, at_cardia)
    round_it = np.zeros(80)
    np.maximum.at(round_it, np.clip((from_cardia[s_front] / 3).astype(int), 0, 79), inset[keep][s_front])
    room[keep] = np.minimum(room[keep], np.interp(from_cardia / 3 - .5, np.arange(80), gaussian_filter1d(round_it, 1, mode='nearest')))
    out = dict(keep=keep, sf=sf, row=row, along=along, high=full(high, np.nan), star=full(star, np.nan), ringwise=ringwise_all, down=full(down, 0), lengthwise=lengthwise_all, way=full(way, np.nan),
               slant=slant_all, sling=full(sling, np.nan), face=face, inset=inset * np.sign(face), part=part, room=room, lesser=lesser, greater=greater, q=q, outline=dense, from_cardia=full(from_cardia, 99), from_ring=full(distance_over(v, g, at_ring), 99))
    np.savez(f'{TMP}/fields.npz', **out)
    print('stomach', len(keep), 'points; way from the dome to the ring', round(way.max(), 1), 'mm; widest', round(room_at.max(), 1))


def beside(c, line=None):
    """How far from the stomach's middle line (or another line) a spot lies, seen square on (mm; below 0 toward the lesser curve)."""
    line = SPINE if line is None else line
    d = np.full(len(c), 1e9)
    side = np.zeros(len(c))
    for a, b in zip(line, line[1:]):
        t = np.clip(((c - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        r = c - a - t[:, None] * (b - a)
        h = np.linalg.norm(r, axis=1)
        s = np.sign((b - a)[0] * r[:, 1] - (b - a)[1] * r[:, 0])
        side = np.where(h < d, s, side)
        d = np.minimum(d, h)
    return d * side


SPINE = np.array([[-46., 50], [-39, 40], [-20., 25], [0., 5], [3., -20], [-12., -45], [-35., -54], [-50., -52], [-66., -46], [-90, -36]])   # the middle of the stomach, from the notch down and out to the outlet; seen square on, mm from MIDDLE

if __name__ == '__main__':
    main()
