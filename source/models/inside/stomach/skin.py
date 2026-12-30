"""Step 2: one set of points and triangles over the whole outside, and what the wall needs to know at each point.

The body of the stomach is an even net through the outline (zone 0). Esophagus (1) and outlet with duodenum (2) are laid out as grids of rows
across and columns round their middle lines, so that the ring, its lip and the folds of the duodenum can be shaped row by row. All layers of the
wall later use these same triangles, each with places of its own for the points. Writes tmp/skin.npz."""
import os
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from mesh import Box, TMP, blur, carve, ease, edges, even_out, film, flip, loops, mix, nets, normals, run, slope_at_points, stiffness, triangles, unit, used, zip_rings

AHEAD = unit(np.array([-.18, -.68, .71]))                                    # the way the front wall faces: look.md, section 5
UP = unit(np.array([0, 0, 1.]) - AHEAD * AHEAD[2])
RIGHT = np.cross(UP, AHEAD)                                                  # seen from there: the body's left, a little to the front
FRAME = np.stack([RIGHT, UP, AHEAD])
MIDDLE = np.array([54., -141, 1100])                                         # a spot on the plane that parts front and back
COLS = (132, 168)                                                            # points round the esophagus, round the duodenum
CARDIA, TOP = 3.2, 47.                                                       # the esophagus' grid begins so far above the notch, and ends: mm along its middle line
ANTRUM, END = -14., 58.                                                      # the outlet's grid begins so far before the end of the ring, and ends behind it


def frames(line):
    t = unit(np.gradient(line, axis=0))
    e1 = unit(np.array([1., 0, 0]) - t * t[:, :1])
    return t, e1, np.cross(t, e1)


def rays(box, d, line, at, cols, start=2., far=40.):
    """Where rays from a middle line, square to it, leave the body: points [row, column]."""
    s = run(line)
    pick = lambda a: np.stack([np.interp(at, s, a[:, k]) for k in range(3)], 1)
    t, e1, e2 = (unit(pick(x)) for x in frames(line))
    c = pick(line)
    turn = np.arange(cols) / cols * 2 * np.pi
    way = np.cos(turn)[None, :, None] * e1[:, None] + np.sin(turn)[None, :, None] * e2[:, None]
    r = np.arange(start, far, .25)
    out = np.zeros(way.shape[:2])
    for i in range(len(at)):
        v = box.at(d, (c[i] + way[i][:, None] * r[:, None]).reshape(-1, 3)).reshape(cols, -1)
        k = np.argmax(v > 0, 1)
        j = np.arange(cols)
        out[i] = r[k - 1] + .25 * v[j, k - 1] / (v[j, k - 1] - v[j, k])
    return c, way, out, t


def main():
    z = np.load(f'{TMP}/outline.npz')
    box = Box(z['lo'], z['lo'] + 1, float(z['h']))
    box.n = tuple(int(i) for i in z['n'])
    d, gullet, gut, cardia, ring = z['d'], z['gullet'], z['gut'], float(z['cardia']), float(z['ring'])
    v, q = nets(box, d)
    f = triangles(v, q)
    n = connected_components(coo_matrix((np.ones(len(f) * 3), (f.ravel(), np.roll(f, 1, 1).ravel())), (len(v),) * 2))[1]
    f = f[n[f[:, 0]] == np.bincount(n).argmax()]
    f, v = used(f, v)
    fine = blur(d, .7, box.h)

    def settle(v, f, rounds, hold=None):
        """Spread the points evenly over the surface."""
        for _ in range(rounds):
            w = even_out(f, v, 1, hold)
            g = box.slope(fine, w)
            g2 = (g * g).sum(1, keepdims=True).clip(.05)
            v2 = w - g * box.at(fine, w)[:, None] / g2
            v = v2 if hold is None else np.where(hold[:, None], v, v2)
        return v
    v = settle(v, f, 8)
    f = flip(v, f)
    v = settle(v, f, 6)

    # cut off the two tubes, and lay grids over them
    def cut(v, f, line, s0, keep_low, reach):
        s = run(line)
        i = int(np.argmin(abs(s - s0)))
        t = frames(line)[0][i]
        w = (v - line[i]) @ t * (1 if keep_low else -1)                       # below 0 stays
        close = np.linalg.norm(v - line[i], axis=1) < reach
        w = np.where(close, w, np.where(w > 0, 3, -3) if False else -3.)
        far_off = ~close
        # what lies beyond the plane but not next to it: decided by which piece it hangs on
        v, f, w, _ = carve(v, f, w)
        side = w[f].sum(1) < 0
        g = f[side]
        m = coo_matrix((np.ones(g.size), (g.ravel(), np.roll(g, 1, 1).ravel())), (len(v),) * 2)
        name = connected_components(m)[1]
        big = np.bincount(name[g[:, 0]]).argmax()
        g = g[name[g[:, 0]] == big]
        g, v = used(g, v)
        return v, g
    body, bf = cut(v, f, gullet, cardia - CARDIA, False, 21.)
    body, bf = cut(body, bf, gut, ring + ANTRUM, True, 26.)
    rims = loops(bf)
    print('body', len(body), len(bf), 'open rims', [len(r) for r in rims])
    hold = np.zeros(len(body), bool)
    hold[np.concatenate(rims)] = True
    body = settle(body, bf, 4, hold)
    bf = flip(body, bf, 4)

    rows_e = cardia - CARDIA - np.concatenate([[1.0], 1.0 + np.cumsum(np.full(int((TOP - CARDIA - 1) / .8), .8))])
    a = np.concatenate([np.arange(ANTRUM + 1, -6, .8), np.arange(-6, 3.6, .2), np.arange(3.6, 35, .9), np.arange(35, END + .01, .27)])      # close together at the ring and at the folds of the duodenum
    rows_d = ring + a
    def even(line, rows, cols):
        """The radii found on even rows and evened out there, so that no row stands out where rows get closer."""
        from scipy.ndimage import gaussian_filter
        fine_rows = np.arange(rows.min(), rows.max() + .5, .5)
        r = rays(box, d, line, fine_rows, cols)[2]
        r = np.pad(r, ((8, 8), (0, 0)), mode='reflect', reflect_type='odd')
        r = gaussian_filter(r, (2., 1.6), mode=('nearest', 'wrap'))[8:-8]
        c, w, first, t = rays(box, d, line, rows, cols)
        r = np.stack([np.interp(rows, fine_rows, r[:, j]) for j in range(cols)], 1)
        near = np.exp(-(abs(rows - rows[0]) / 1.5) ** 2)[:, None]            # the first row fits the net it is joined to
        return c, w, r * (1 - near) + first * near, t
    ce, we, re, te = even(gullet, rows_e, COLS[0])
    cd, wd, rd, td = even(gut, rows_d, COLS[1])
    pe, pd = ce[:, None] + we * re[..., None], cd[:, None] + wd * rd[..., None]

    def laid(rows, cols, at, flipped):
        i = np.arange(rows * cols).reshape(rows, cols) + at
        j = np.roll(i, -1, 1)
        a, b, c, e = i[:-1].ravel(), j[:-1].ravel(), j[1:].ravel(), i[1:].ravel()
        odd = (np.arange(rows - 1)[:, None] + np.arange(cols)).ravel() % 2 == 1
        t = np.concatenate([np.where(odd[:, None], np.stack([a, b, c], 1), np.stack([a, b, e], 1)), np.where(odd[:, None], np.stack([a, c, e], 1), np.stack([b, c, e], 1))])
        return (t[:, ::-1] if flipped else t), i
    n0 = len(body)
    fe, ie = laid(*pe.shape[:2], n0, False)
    fd, id_ = laid(*pd.shape[:2], n0 + pe.shape[0] * pe.shape[1], False)
    p = np.concatenate([body, pe.reshape(-1, 3), pd.reshape(-1, 3)])
    out = lambda f, w: np.einsum('ij,ij->i', np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), w[f[:, 0]]).mean() > 0
    ways = np.concatenate([np.zeros((n0, 3)), we.reshape(-1, 3), wd.reshape(-1, 3)])
    fe = fe if out(fe, ways) else fe[:, ::-1]
    fd = fd if out(fd, ways) else fd[:, ::-1]
    strips = []
    for r in rims:
        for first in (ie[0], id_[0]):
            if np.linalg.norm(p[r].mean(0) - p[first].mean(0)) < 6:
                e = np.concatenate([bf[:, [0, 1]], bf[:, [1, 2]], bf[:, [2, 0]]])
                # triangles run along the rim one way in the body, so the strip runs the other way
                r2 = r[::-1]
                c0, axis = p[r].mean(0), np.cross(p[r[1]] - p[r[0]], p[r[0]] - p[r].mean(0))
                turn = lambda ids: np.einsum('ij,ij->', np.cross(p[ids] - c0, p[np.roll(ids, -1)] - c0), np.broadcast_to(axis, (len(ids), 3)))
                g = first if turn(first) * turn(r2) > 0 else first[::-1]
                s = zip_rings(p, r2, g)
                w = p[s].mean(1) - c0
                if np.einsum('ij,ij->i', np.cross(p[s[:, 1]] - p[s[:, 0]], p[s[:, 2]] - p[s[:, 0]]), w).mean() < 0:
                    s = s[:, ::-1]
                strips.append(s)
    f = np.concatenate([bf, *strips, fe, fd])
    e, c = edges(f)
    print('all', len(p), len(f), 'edges with one triangle', (c == 1).sum(), 'of', sum(COLS), ', with more than two', (c > 2).sum())
    zone = np.concatenate([np.zeros(n0, int), np.full(pe.shape[0] * pe.shape[1], 1), np.full(pd.shape[0] * pd.shape[1], 2)])
    # the way outward: from the distance in the body, from the triangles on the tubes
    N = normals(p, f)
    g = unit(box.slope(blur(d, 1.0, box.h), p, .8))
    N = np.where((zone == 0)[:, None], g, N)
    N = unit(even_out(f, N, 2))
    np.savez(f'{TMP}/skin.npz', p=p, f=f, n=N, zone=zone, along_e=np.append(cardia - rows_e, []), along_d=a, e_mid=ce, e_way=we, e_r=re, e_t=te, d_mid=cd, d_way=wd, d_r=rd, d_t=td, start=np.array([0, n0, n0 + pe.shape[0] * pe.shape[1]]))


if __name__ == '__main__':
    main()
