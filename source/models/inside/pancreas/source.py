"""What BodyParts3D gives: middle lines of its vessels, ducts and bowel. Lengths in mm, body axes."""
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from mesh import ROOT, edges
sys.path.insert(0, f'{ROOT}/tools')
import bp3d  # noqa: E402


def shape(sid):
    v, f = bp3d.arrays(sid)
    key, at = np.unique(np.round(v * 1e5), axis=0, return_inverse=True)
    f = at.ravel()[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return key / 100, f


def middle(sid, start, end, step=2.):
    """The middle line of a tube, from the part of it nearest to `start` to the one nearest to `end`, and its half width there."""
    v, f = shape(sid)
    e = edges(f)[0]
    n = len(v)
    g = coo_matrix((np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1), e.T), (n, n)).tocsr()
    a = np.argmin(np.linalg.norm(v - start, axis=1))
    d = dijkstra(g, False, a)
    far = np.isfinite(d)
    ring = np.where(far, np.minimum(d, 1e5) // step, -1).astype(int)
    same = ring[e[:, 0]] == ring[e[:, 1]]
    lab = connected_components(coo_matrix((np.ones(same.sum()), e[same].T), (n, n)), False)[1]
    before = {}
    for i, j in e[~same]:
        i, j = (i, j) if d[i] < d[j] else (j, i)
        before.setdefault(lab[j], lab[i])
    k = lab[np.argmin(np.linalg.norm(v - end, axis=1) + np.where(far, 0, 1e5))]
    path = [k]
    while path[-1] in before and before[path[-1]] not in path:
        path.append(before[path[-1]])
    c, r = [], []
    for k in path[::-1]:
        m = v[lab == k]
        c.append(m.mean(0)); r.append(np.sqrt(((m - m.mean(0)) ** 2).sum(1).mean()))
    return np.array(c), np.array(r)
