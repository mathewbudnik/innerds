"""Step 8: the two papillae, seven times finer than the rest. The large one is a wrinkled mound that points down into the bowel; inside it bile duct and pancreatic duct
meet in one channel 5 mm long, which opens at its tip. It is cut lengthwise, and the last 7 mm of both ducts with it, so that one can see how their hollows run together. The small one is a knob with a raised rim round its opening.
Writes tmp/papilla.npz."""
import numpy as np
from atlas import charts  # noqa: F401
from block import tube_field
from gland import cap, segments
from lines import load, smooth
from scipy.spatial import cKDTree
from tubes import duct_wall, opened
from mesh import TMP, Box, carve, ease, least, nets, noise, normals, run, thin, triangles, unit, used

H = .16


def rounded(g, a, b, ra, rb):
    """Distance to a body between two points, ra wide at one and rb at the other."""
    e = b - a
    t = np.clip(((g - a) @ e) / (e @ e), 0, 1)
    return np.linalg.norm(g - a - t[..., None] * e, axis=-1) - (ra + (rb - ra) * t ** 1.6)


def main():
    L, z = load()
    M, m_in, tip, axis, meet, N, n_in = (z[k] for k in ('major', 'major_in', 'tip', 'axis', 'meet', 'minor', 'minor_in'))
    out = {}
    # ---- the large one
    foot = M + m_in * 1.75
    ends = {k: opened(*L[k][:2], k)[0] for k in ('bile duct', 'pancreatic duct')}
    all_ = np.concatenate([[foot - 4, foot + 4, tip - 4, tip + 4], *(q for q, _ in ends.values())])
    lo, hi = all_.min(0) - 2.5, all_.max(0) + 2.5
    b = Box(lo, hi, H); g = b.points()
    d = rounded(g, foot + axis * 1.0, tip - axis * 2.0, 3.75, 2.15)
    around = np.arctan2((g - foot) @ np.cross(axis, [0, 0, 1.]), (g - foot) @ unit(np.array([0, 0, 1.]) - axis * axis[2]))
    along = (g - foot) @ axis
    wr = noise(g, 1.25, 71) + .5 * noise(g, .6, 72)
    ring = np.sin(along * 5.2 + 2.2 * wr + .7 * np.sin(3 * around))
    d = d + (.13 * ring + .10 * wr) * ease(along, .6, 2)
    d = np.maximum(d, -((g - (M + m_in * 1.9)) @ m_in))                      # it sits in its bed in the wall
    d = d - .22 * np.exp(-((np.linalg.norm(g - tip - axis * .05, axis=-1) - .95) / .42) ** 2)   # the lip of the opening
    # inside: the shared end, and the two ducts that lead into it
    way = np.stack([meet - axis * .3, meet + axis * 1.2, meet + axis * 2.6, meet + axis * 4.0, tip + axis * .1, tip + axis * 1.2])
    p = smooth(way, .15); s = run(p) / run(p)[-1]
    hollow = tube_field(b, p, np.interp(s, [0, .2, .45, .68, .8, 1], [1.25, 1.35, 1.2, .8, .48, .5]), 4)
    shared, pipe, bore = hollow, [], []                                       # pipe: the ducts from outside; bore: their hollows
    for k, (q, r) in ends.items():
        q, r = (q[::-1], r[::-1]) if k == 'pancreatic duct' else (q, r)       # both from afar toward the shared end
        away = unit(q[0] - q[3])
        pipe.append(np.maximum(tube_field(b, q, r, 4), (g - q[0]) @ away))
        bore.append(tube_field(b, np.concatenate([q[:1] + away * 1.5, q]), np.append(r[:1], r) - duct_wall(np.append(r[:1], r)), 4))
        hollow = least(hollow, bore[-1], .35)
    solid = np.maximum(np.minimum(d, np.minimum(*pipe)), -hollow)
    v, f = nets(b, solid); f = triangles(v, f)
    n = unit(b.slope(solid, v, .16))
    mouth = np.linalg.norm(v - tip, axis=1)
    inner = b.at(hollow, v) - .10                                             # < 0: the wall of the channel
    rim = mouth - 1.0
    side = unit(np.cross(axis, [0, 0, 1.])); side = side if side[1] < 0 else -side       # toward the viewer
    u, t = axis, np.cross(side, axis)
    mid = np.concatenate([p, *(q for q, _ in ends.values())]); flat = cKDTree(np.stack([mid @ u, mid @ t], 1)); deep = (mid - meet) @ side
    def sheet(q):
        """The cut follows the middle lines of the channel and of both ducts: how far toward the viewer it lies there."""
        dd, i = flat.query(np.stack([q @ u, q @ t], 1), k=24)
        x = np.exp(-((dd - dd[:, :1]) / 1.0) ** 2)
        return (deep[i] * x).sum(1) / x.sum(1)
    w = (v - meet) @ side - sheet(v)
    pb, pp = b.at(pipe[0], v), b.at(pipe[1], v)
    duct_ = np.minimum(pb, pp) - b.at(d, v)                                   # < 0: outside, this is a duct and not the mound
    which = pb - pp                                                          # < 0: the bile duct
    hs, hb, hp = (b.at(x, v) for x in (shared, *bore))
    lining = np.minimum(hb, hp) - hs                                         # < 0: in the hollow, this belongs to a duct and not to the shared end
    M_ = [n, w, inner, rim, duct_, which, lining]
    for i in range(1, 7):
        v, f, x, more = carve(v, f, M_[i], M_[:i] + M_[i + 1:])
        M_ = more[:i] + [x] + more[i:]
    n, w, inner, rim, duct_, which, lining = M_
    n = unit(n)
    at = lambda a: a[f].mean(1) < 0
    half = ~at(w)
    kind = np.where(at(inner), np.where(at(lining), np.where(at(which), 5, 6), 2), np.where(at(rim), 1, np.where(at(duct_), np.where(at(which), 3, 4), 0)))
    ed, _, _ = segments(f, half.astype(int))
    ids, e2 = np.unique(ed, return_inverse=True); e2 = e2.reshape(-1, 2)
    q, cf, lost = cap(np.stack([v[ids] @ u, v[ids] @ t], 1), e2, .28)
    C = q[:, :1] * u + q[:, 1:] * t
    C = C + (meet @ side + sheet(C))[:, None] * side
    C[:len(ids)] = v[ids]
    a0, a1 = b.at(pipe[0], C), b.at(pipe[1], C)
    C, cf, a0, (a1,) = carve(C, cf, a0, [a1]); C, cf, a1, (a0,) = carve(C, cf, a1, [a0])
    stuff = np.where(a0[cf].mean(1) < 0, 1, np.where(a1[cf].mean(1) < 0, 2, 0))
    print('large papilla: cut face', len(cf), 'triangles, rim edges not kept', lost)
    for name, h, sg in (('major-papilla-front', half, -1), ('major-papilla', ~half, 1)):
        for k, t_ in enumerate(('papilla', 'papilla rim', 'channel', 'bile green', 'duct pale', 'bile lining', 'duct lining')):
            some = f[h & (kind == k)]
            to = name if sg < 0 or k < 3 else 'bile-duct' if k in (3, 5) else 'pancreatic-duct'      # the front halves of the ducts go with the front half of the papilla
            if len(some):
                e = np.sort(np.concatenate([some[:, [0, 1]], some[:, [1, 2]], some[:, [2, 0]]]), 1); i, c = np.unique(e, axis=0, return_counts=True)
                lock = np.zeros(len(v), bool); lock[i[c == 1]] = True
                x, vv, nn = used(thin(v, n, some, .02, .12, lock, name='papilla'), v, n)
                out[f'{to}:{t_}'] = vv, nn, x
        x = cf if (normals(C, cf) @ side).mean() * sg > 0 else cf[:, ::-1]
        for k, t_ in enumerate(('papilla cut', 'bile cut', 'duct cut')):
            y, vv, nn = used(x[stuff == k], C, normals(C, x))
            out[f'{name if sg < 0 or not k else ("bile-duct", "pancreatic-duct")[k - 1]}:{t_}'] = vv, nn, y
    # ---- the small one
    top = N + n_in * 5.0
    b = Box(N - 5.5, N + 6.5, H); g = b.points()
    d = rounded(g, N + n_in * 2.6, N + n_in * 3.6, 2.0, 1.35)
    d = d + .07 * noise(g, .8, 73) + .05 * np.sin(6 * noise(g, 1.6, 74))
    d = np.maximum(d, -((g - (N + n_in * 1.9)) @ n_in))
    c = N + n_in * 4.95
    d = d - .30 * np.exp(-((np.linalg.norm(g - c, axis=-1) - .62) / .30) ** 2)
    q, r, _ = L['accessory duct']
    p = smooth(np.stack([q[3], q[0], N + n_in * 3.6, N + n_in * 5.2, N + n_in * 6.4]), .15)
    hollow = tube_field(b, p, np.interp(run(p) / run(p)[-1], [0, .5, .72, 1], [.7, .6, .34, .34]), 4)
    solid = np.maximum(d, -hollow)
    v, f = nets(b, solid); f = triangles(v, f); n = unit(b.slope(solid, v, .16))
    rim = np.linalg.norm(v - c, axis=1) - .62; inner = b.at(hollow, v) - .08
    v, f, inner, (n, rim) = carve(v, f, inner, [n, rim]); v, f, rim, (n, inner) = carve(v, f, rim, [n, inner]); n = unit(n)
    kind = np.where(inner[f].mean(1) < 0, 2, np.where(rim[f].mean(1) < 0, 1, 0))
    for k, t_ in enumerate(('papilla', 'papilla rim', 'channel')):
        some = f[kind == k]
        e = np.sort(np.concatenate([some[:, [0, 1]], some[:, [1, 2]], some[:, [2, 0]]]), 1); i, cc = np.unique(e, axis=0, return_counts=True)
        lock = np.zeros(len(v), bool); lock[i[cc == 1]] = True
        x, vv, nn = used(thin(v, n, some, .02, .12, lock, name='papilla'), v, n)
        out[f'minor-papilla:{t_}'] = vv, nn, x
    res = {}
    for k, (v, n, f) in out.items():
        res[f'{k}/v'], res[f'{k}/n'], res[f'{k}/f'] = v.astype(np.float32), n.astype(np.float32), f
        print(f'{k:36}{len(f):6}')
    np.savez(f'{TMP}/papilla.npz', **res)


if __name__ == '__main__':
    main()
