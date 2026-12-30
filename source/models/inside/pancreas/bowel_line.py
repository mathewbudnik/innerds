"""Step 1: the middle line of the duodenum of BodyParts3D and how wide it is all round. Writes tmp/bowel_line.npz.
Rings are numbered from the pylorus down; in each, the turn is counted from the side that faces the head of the pancreas."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from mesh import TMP, Box, far, fill, run, unit
from source import shape

STEP, AROUND = .5, 240                                                       # mm between rings; points in a ring


def even(p, step):
    s = run(p)
    return np.stack([np.interp(np.linspace(0, s[-1], int(round(s[-1] / step)) + 1), s, p[:, k]) for k in range(p.shape[1])], 1)


def main():
    v, f = shape('FJ2573')
    b = Box(v.min(0) - 4, v.max(0) + 4, .8)
    d = far(fill(b, v, f), b.h)
    c = Box(v.min(0), v.max(0), 2.4)
    p = c.points().reshape(-1, 3)
    deep = -b.at(d, p)
    i = np.arange(len(p)).reshape(c.n)
    pairs = np.concatenate([np.stack([i[1:].ravel(), i[:-1].ravel()], 1), np.stack([i[:, 1:].ravel(), i[:, :-1].ravel()], 1), np.stack([i[:, :, 1:].ravel(), i[:, :, :-1].ravel()], 1)])
    pairs = pairs[(deep[pairs] > .5).all(1)]
    g = coo_matrix((c.h * (12 / deep[pairs].mean(1)) ** 3, pairs.T), (len(p),) * 2).tocsr()
    near = lambda q: np.argmin(np.linalg.norm(p - q, axis=1) + 1e3 * (deep < 2))
    a, z = near([-6, -146, 1064]), near([29, -125, 1012])
    way, before = dijkstra(g, False, a, return_predecessors=True)
    path = [z]
    while path[-1] != a:
        path.append(before[path[-1]])
    line = even(p[path[::-1]], STEP)
    line = gaussian_filter1d(line, 8 / STEP, axis=0, mode='nearest')
    turn = np.arange(AROUND) / AROUND * 2 * np.pi
    reach = np.arange(0, 26, .25)
    for k in range(5):
        line = even(line, STEP)
        t = unit(gaussian_filter1d(np.gradient(line, axis=0), 6 / STEP, axis=0, mode='nearest'))
        inner = unit(np.array([-22., -128, 1034]) - line)                    # toward the head of the gland
        u = unit(inner - t * (inner * t).sum(1, keepdims=True))
        u = unit(gaussian_filter1d(u, 8 / STEP, axis=0, mode='nearest')); u = unit(u - t * (u * t).sum(1, keepdims=True))
        w = np.cross(t, u)
        way = u[:, None] * np.cos(turn)[None, :, None] + w[:, None] * np.sin(turn)[None, :, None]
        x = b.at(d, line[:, None, None] + way[:, :, None] * reach[None, None, :, None])
        out = x > 0
        j = np.where(out.any(-1), out.argmax(-1), len(reach) - 1).clip(1)
        x0, x1 = np.take_along_axis(x, j[..., None] - 1, 2)[..., 0], np.take_along_axis(x, j[..., None], 2)[..., 0]
        R = reach[j - 1] + (reach[1]) * np.clip(-x0 / (x1 - x0 + 1e-9), 0, 1)
        if k < 4:
            line = line + gaussian_filter1d(.8 * (way * R[..., None] ** 1).mean(1), 4 / STEP, axis=0, mode='nearest')
    print('rings', len(line), 'length', run(line)[-1].round(), 'half width', np.percentile(R.mean(1), [0, 10, 50, 90, 100]).round(1))
    np.savez(f'{TMP}/bowel_line.npz', c=line, t=t, u=u, w=w, R=R)
    for q, r in zip(line[::20], R[::20]):
        print('(%d,%d,%d) %.0f' % (*q.round(), r.mean()), end='  ')


if __name__ == '__main__':
    main()
