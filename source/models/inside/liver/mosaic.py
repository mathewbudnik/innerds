"""The nine pieces of the liver as one net of triangles: skin and cut faces share every point where they meet, so the closed liver has no seam and the pieces
fit without a gap. (Dual contouring of a block of labels.)"""
import numpy as np
from numba import njit
from room import border, piece

#            0 outside, 1 caudate, 2, 3, 4a, 4b, 5, 6, 7, 8: which border lies between two pieces; 0 the skin, 1 the caudate's, 2 + k border k
BETWEEN = np.zeros((10, 10), np.int64)
for a in range(1, 10):
    for b in range(1, 10):
        A, B = min(a, b), max(a, b)
        BETWEEN[a, b] = (1 if A == 1 else 2 + (6 if B == 3 else 2 if A < 4 and B < 6 else 5 if B == 5 else 0 if A < 6 else 3 if (A, B) == (6, 9) else 4 if (A, B) == (7, 8) else 1))


@njit(fastmath=True)
def _value(A, i, j, k):
    """A block between its points (i, j, k are fractions)."""
    a, b, c = min(int(i), A.shape[0] - 2), min(int(j), A.shape[1] - 2), min(int(k), A.shape[2] - 2)
    r, s, t = i - a, j - b, k - c
    return ((A[a, b, c] * (1 - t) + A[a, b, c + 1] * t) * (1 - s) + (A[a, b + 1, c] * (1 - t) + A[a, b + 1, c + 1] * t) * s) * (1 - r) + ((A[a + 1, b, c] * (1 - t) + A[a + 1, b, c + 1] * t) * (1 - s) + (A[a + 1, b + 1, c] * (1 - t) + A[a + 1, b + 1, c + 1] * t) * s) * r


@njit(fastmath=True)
def field(m, i, j, k, W, C, P, S, wide, fine, lo, h):
    """Field m (see BETWEEN) at a point given in steps of the grid."""
    if m == 0:
        return _value(W, i, j, k)
    if m == 1:
        return _value(C, i, j, k)
    return border(m - 2, lo[0] + i * h, lo[1] + j * h, lo[2] + k * h, P, S, wide, fine)


@njit(fastmath=True)
def _slope(m, x, W, C, P, S, wide, fine, lo, h, e, out):
    for a in range(3):
        y = x.copy()
        y[a] += e
        up = field(m, y[0], y[1], y[2], W, C, P, S, wide, fine, lo, h)
        y[a] -= 2 * e
        out[a] = up - field(m, y[0], y[1], y[2], W, C, P, S, wide, fine, lo, h)
    L = (out @ out) ** .5 + 1e-12
    for a in range(3):
        out[a] /= L


@njit(fastmath=True)
def _points(lab, W, C, P, S, wide, fine, lo, h, between):
    nx, ny, nz = lab.shape
    at, n = np.full((nx, ny, nz), -1, np.int32), 0
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                a = lab[i, j, k]
                if a != lab[i + 1, j, k] or a != lab[i, j + 1, k] or a != lab[i, j, k + 1] or a != lab[i + 1, j + 1, k] or a != lab[i + 1, j, k + 1] or a != lab[i, j + 1, k + 1] or a != lab[i + 1, j + 1, k + 1]:
                    at[i, j, k] = n
                    n += 1
    v = np.zeros((n, 3))
    x, y, g = np.zeros(3), np.zeros(3), np.zeros(3)
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c = at[i, j, k]
                if c < 0:
                    continue
                Q, N, cnt, mid = np.zeros((12, 3)), np.zeros((12, 3)), 0, np.zeros(3)
                for axis in range(3):
                    for u in range(2):
                        for w in range(2):
                            p = np.array([i, j, k])
                            p[(axis + 1) % 3] += u
                            p[(axis + 2) % 3] += w
                            q = p.copy()
                            q[axis] += 1
                            la, lb = lab[p[0], p[1], p[2]], lab[q[0], q[1], q[2]]
                            if la == lb:
                                continue
                            lo_, hi_ = 0., 1.
                            wa, wb, ca, cb = W[p[0], p[1], p[2]], W[q[0], q[1], q[2]], C[p[0], p[1], p[2]], C[q[0], q[1], q[2]]
                            for _ in range(14):
                                t = (lo_ + hi_) / 2
                                for a in range(3):
                                    x[a] = p[a] + t * (q[a] - p[a])
                                l = piece(wa + t * (wb - wa), ca + t * (cb - ca), lo[0] + x[0] * h, lo[1] + x[1] * h, lo[2] + x[2] * h, P, S, wide, fine)
                                if l == la:
                                    lo_ = t
                                else:
                                    hi_, lb = t, l
                            for a in range(3):
                                x[a] = p[a] + hi_ * (q[a] - p[a])
                                Q[cnt, a] = x[a]
                                mid[a] += x[a]
                            _slope(between[la, lb], x, W, C, P, S, wide, fine, lo, h, .6, g)
                            N[cnt] = g
                            cnt += 1
                if cnt == 0:
                    v[c] = i + .5, j + .5, k + .5
                    continue
                mid /= cnt
                A, B = np.eye(3) * .04 * cnt / 4, np.zeros(3)
                for e in range(cnt):
                    d = N[e] @ (Q[e] - mid)
                    for a in range(3):
                        B[a] += N[e, a] * d
                        for b in range(3):
                            A[a, b] += N[e, a] * N[e, b]
                s = np.linalg.solve(A, B)
                cell = (i, j, k)
                for a in range(3):
                    v[c, a] = min(max(mid[a] + s[a], cell[a] + .02), cell[a] + .98)
    return at, v


@njit
def _faces(lab, at, v):
    nx, ny, nz = lab.shape
    m = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                a = lab[i, j, k]
                m += (a != lab[i + 1, j, k]) + (a != lab[i, j + 1, k]) + (a != lab[i, j, k + 1])
    T, K = np.zeros((2 * m, 3), np.int64), np.zeros((2 * m, 2), np.int64)
    m = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                a = lab[i, j, k]
                for axis in range(3):
                    if axis == 0:
                        b, q = lab[i + 1, j, k], (at[i, j - 1, k - 1], at[i, j, k - 1], at[i, j, k], at[i, j - 1, k])
                    elif axis == 1:
                        b, q = lab[i, j + 1, k], (at[i - 1, j, k - 1], at[i - 1, j, k], at[i, j, k], at[i, j, k - 1])
                    else:
                        b, q = lab[i, j, k + 1], (at[i - 1, j - 1, k], at[i, j - 1, k], at[i, j, k], at[i - 1, j, k])
                    if a == b:
                        continue
                    p0, p1, p2, p3 = q                                       # these run so that the triangles look along +axis: out of a, into b
                    if a < b:
                        p0, p1, p2, p3 = p3, p2, p1, p0
                    d0, d1 = ((v[p0] - v[p2]) ** 2).sum(), ((v[p1] - v[p3]) ** 2).sum()
                    if d0 <= d1:
                        T[m, 0], T[m, 1], T[m, 2] = p0, p1, p2
                        T[m + 1, 0], T[m + 1, 1], T[m + 1, 2] = p0, p2, p3
                    else:
                        T[m, 0], T[m, 1], T[m, 2] = p0, p1, p3
                        T[m + 1, 0], T[m + 1, 1], T[m + 1, 2] = p1, p2, p3
                    for e in (m, m + 1):
                        K[e, 0], K[e, 1] = min(a, b), max(a, b)
                    m += 2
    return T, K


def mosaic(box, W, C, P, S, lab, wide, fine):
    """Points in mm, triangles, and for each triangle the two pieces it parts (0 is outside); it looks out of the second and into the first."""
    at, v = _points(lab, W, C, P, S, wide, fine, box.lo, box.h, BETWEEN)
    T, K = _faces(lab, at, v)
    return v * box.h + box.lo, T, K


@njit
def _slopes(which, v, W, C, P, S, wide, fine, lo, h, e):
    out = np.zeros((len(v), 3))
    for i in range(len(v)):
        _slope(which, v[i], W, C, P, S, wide, fine, lo, h, e, out[i])
    return out


def slopes(m, v, box, W, C, P, S, wide, fine, e=.8):
    """Which way field m grows at points in mm."""
    return _slopes(m, (np.asarray(v, float) - box.lo) / box.h, W, C, P, S, wide, fine, box.lo, box.h, e)
