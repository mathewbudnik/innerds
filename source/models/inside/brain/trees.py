"""Trees of vessels over a surface: the cheapest ways from many scattered ends to where the vessels come from. For vessels.py and paint.py."""
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from mesh import edges


def lines(v, f, h):
    """Edges of a surface and the short cuts across two triangles, with their lengths in mm (v is in steps of h)."""
    e = np.sort(edges(f), 1)
    code = e[:, 0].astype(np.int64) * len(v) + e[:, 1]
    order = np.argsort(code, kind='stable')
    same = np.flatnonzero(code[order][1:] == code[order][:-1])
    far = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])[order]      # the corner across from each edge
    e = np.concatenate([e[order[np.r_[True, np.diff(code[order]) > 0]]], np.stack([far[same], far[same + 1]], 1)])
    return e, np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1) * h


@njit
def add_up(order, back, much):
    for i in order:
        if back[i] >= 0:
            much[back[i]] += much[i]
    return much


def tree(v, line, cost, roots, ends, rng):
    """The way back for every point, and how many ends hang on it."""
    e, long = line
    w = long * (cost[e[:, 0]] + cost[e[:, 1]]) / 2
    far, back, _ = dijkstra(coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v), len(v))).tocsr(), directed=False, indices=roots, return_predecessors=True, min_only=True)
    much = np.zeros(len(v))
    much[ends] = np.exp(.5 * rng.standard_normal(len(ends)))
    much[~np.isfinite(far)] = 0
    return back, add_up(np.argsort(-np.where(np.isfinite(far), far, 0)), back, much)


def scatter(v, ok, apart, h, rng):
    """One point in every cell of so many mm."""
    who = np.flatnonzero(ok)[rng.permutation(ok.sum())]
    _, first = np.unique(np.floor(v[who] * h / apart + rng.random(3)).astype(int), axis=0, return_index=True)
    return who[first]
