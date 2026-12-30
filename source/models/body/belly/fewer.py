"""Fewer triangles for a closed mesh, by joining edges where the surface changes least (quadric errors). _try and _collapse are copied from models/body/organs/build.py."""
import heapq
import numpy as np
import body                                                                     # sets where numba keeps its compiled code
from numba import njit


def edges_of(f): return np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)


@njit
def _try(a, b, V, Q, kind, F, VF, nf, out):
    """Cost and best place for joining a and b; below 0 if not allowed."""
    shared = 0
    for i in range(nf[a]):
        f = F[VF[a, i]]
        if f[0] == b or f[1] == b or f[2] == b: shared += 1
    if kind[a] and kind[b] and (shared == 2 or (kind[a] == 2 and kind[b] == 2)): return -1.0
    q = Q[a] + Q[b]; best = 1e30; P = np.zeros((4, 3)); n = 0
    if kind[a] > kind[b]: P[0] = V[a]; n = 1
    elif kind[b] > kind[a]: P[0] = V[b]; n = 1
    else:
        P[0] = (V[a] + V[b]) / 2; P[1] = V[a]; P[2] = V[b]; n = 3
        if kind[a] == 0:
            M = np.array([[q[0], q[1], q[2]], [q[1], q[4], q[5]], [q[2], q[5], q[7]]]); d = np.linalg.det(M); s = q[0] + q[4] + q[7]
            if d > 1e-4 * s ** 3: P[3] = np.linalg.solve(M, -np.array([q[3], q[6], q[8]])); n = 4
            if n == 4 and ((P[3] - P[0]) ** 2).sum() > ((V[a] - V[b]) ** 2).sum(): n = 3
    for k in range(n):
        x, y, z = P[k]; c = q[0]*x*x + 2*q[1]*x*y + 2*q[2]*x*z + 2*q[3]*x + q[4]*y*y + 2*q[5]*y*z + 2*q[6]*y + q[7]*z*z + 2*q[8]*z + q[9]
        if c < best: best = c; out[:] = P[k]
    L2 = ((V[a] - V[b]) ** 2).sum(); return max(best, 0.0) + 2e-4 * L2 * L2


@njit
def _collapse(V, F, kind, weight, target, curve):
    """Quadric edge collapse on sheets that may meet three at an edge. kind: 0 inside a sheet, 1 on the line where sheets meet, 2 where such lines meet."""
    n, m = len(V), len(F); K = 64; VF = np.full((n, K), -1); nf = np.zeros(n, np.int64); Q = np.zeros((n, 10)); live = np.ones(m, np.bool_); stamp = np.zeros(n, np.int64); out = np.zeros(3)
    def add(v, p, d, w):
        x, y, z = p; Q[v] += w * np.array([x*x, x*y, x*z, x*d, y*y, y*z, y*d, z*z, z*d, d*d])
    for i in range(m):
        a, b, c = V[F[i, 0]], V[F[i, 1]], V[F[i, 2]]; N = np.cross(b - a, c - a); A = np.sqrt((N ** 2).sum())
        for k in range(3): VF[F[i, k], nf[F[i, k]]] = i; nf[F[i, k]] += 1
        if A < 1e-12: continue
        N /= A
        for k in range(3): add(F[i, k], N, -(N * a).sum(), A / 6)
        for k in range(3):      # hold the line where sheets meet
            p, q = F[i, k], F[i, (k + 1) % 3]
            if kind[p] and kind[q] and curve[i, k]:
                e = V[q] - V[p]; w = np.cross(N, e); l = np.sqrt((w ** 2).sum())
                if l > 1e-9: w /= l; add(p, w, -(w * V[p]).sum(), l * l); add(q, w, -(w * V[p]).sum(), l * l)
    heap = [(0.0, 0, 0, 0, 0)]; heap.pop()
    def push(a, b):
        c = _try(a, b, V, Q, kind, F, VF, nf, out)
        if c >= 0: heapq.heappush(heap, (c, a, b, stamp[a], stamp[b]))
    for i in range(m):
        for k in range(3):
            a, b = F[i, k], F[i, (k + 1) % 3]
            if a < b or curve[i, k]: push(min(a, b), max(a, b))
    total = weight.sum(); nb = np.zeros(4 * K, np.int64)
    while total > target and len(heap):
        c, a, b, sa, sb = heapq.heappop(heap)
        if stamp[a] != sa or stamp[b] != sb: continue
        if _try(a, b, V, Q, kind, F, VF, nf, out) < 0: continue
        # the two rings may meet only at the triangles that share the edge
        na = 0; shared = 0; common = 0
        for i in range(nf[a]):
            f = F[VF[a, i]]; hit = False
            for k in range(3): hit |= f[k] == b
            shared += hit
            for k in range(3):
                if f[k] != a and f[k] != b:
                    seen = False
                    for j in range(na): seen |= nb[j] == f[k]
                    if not seen: nb[na] = f[k]; na += 1
        cnt = np.zeros(na, np.bool_)
        for i in range(nf[b]):
            f = F[VF[b, i]]
            for k in range(3):
                for j in range(na):
                    if nb[j] == f[k]: cnt[j] = True
        common = cnt.sum()
        if common != shared or nf[a] + nf[b] - 2 * shared > (14 if kind[a] + kind[b] == 0 else 30): continue
        good = True
        for v in (a, b):
            for i in range(nf[v]):
                f = F[VF[v, i]]; both = 0
                for k in range(3): both += f[k] == a or f[k] == b
                if both > 1: continue
                p = [V[f[0]], V[f[1]], V[f[2]]]; N0 = np.cross(p[1] - p[0], p[2] - p[0]); s1 = ((p[1] - p[0]) ** 2).sum() + ((p[2] - p[1]) ** 2).sum() + ((p[0] - p[2]) ** 2).sum()
                for k in range(3):
                    if f[k] == v: p[k] = out.copy()
                N1 = np.cross(p[1] - p[0], p[2] - p[0]); l0, l1 = np.sqrt((N0 ** 2).sum()), np.sqrt((N1 ** 2).sum())
                s2 = ((p[1] - p[0]) ** 2).sum() + ((p[2] - p[1]) ** 2).sum() + ((p[0] - p[2]) ** 2).sum()
                if (l0 > 0.02 and (N0 * N1).sum() < 0.6 * l0 * l1) or (l1 * 3.46 < 0.22 * s2 and l1 * s1 <= l0 * s2 * 1.05): good = False; break      # no face may turn over, or become a sliver
            if not good: break
        if not good: continue
        V[a] = out; Q[a] += Q[b]; kind[a] = max(kind[a], kind[b]); keep = 0
        for i in range(nf[a]):
            t = VF[a, i]; f = F[t]
            if f[0] == b or f[1] == b or f[2] == b:
                live[t] = False; total -= weight[t]
                for k in range(3):
                    w = f[k]
                    if w != a and w != b:
                        j = 0
                        while VF[w, j] != t: j += 1
                        nf[w] -= 1; VF[w, j] = VF[w, nf[w]]
            else: VF[a, keep] = t; keep += 1
        for i in range(nf[b]):
            t = VF[b, i]
            if live[t]:
                for k in range(3):
                    if F[t, k] == b: F[t, k] = a
                VF[a, keep] = t; keep += 1
        nf[a] = keep; nf[b] = 0; stamp[a] += 1; stamp[b] += 1; na = 0
        for i in range(keep):
            for k in range(3):
                w = F[VF[a, i], k]
                if w != a:
                    seen = False
                    for j in range(na): seen |= nb[j] == w
                    if not seen: nb[na] = w; na += 1
        for j in range(na): push(min(a, nb[j]), max(a, nb[j]))
    return live


def simplify(v, f, kind, weight, target):
    """Fewer triangles, keeping the lines where sheets meet. Returns points, triangles and which triangles stayed."""
    e = edges_of(f); _, i, c = np.unique(e, axis=0, return_inverse=True, return_counts=True); curve = (c[i.ravel()] != 2).reshape(3, -1).T
    v, f = v.astype(np.float64).copy(), f.astype(np.int64).copy(); live = _collapse(v, f, kind.astype(np.int64).copy(), weight.astype(np.float64), float(target), curve)
    f = f[live]; u, i = np.unique(f, return_inverse=True); return v[u], i.reshape(-1, 3), live


def fewer(v, f, target): v, f, _ = simplify(v, f, np.zeros(len(v), np.int64), np.ones(len(f)), target); return v, f
