# The painter's tools: triangles to texels, a tree of boxes for shade, and noise in space (all lengths in mm).
import numpy as np, numba as nb
from scipy.ndimage import distance_transform_edt

@nb.njit(cache=True)
def _fill(uv, tri, bary, W, slack):
    for t in range(len(uv)):
        x0, y0, x1, y1, x2, y2 = uv[t, 0, 0], uv[t, 0, 1], uv[t, 1, 0], uv[t, 1, 1], uv[t, 2, 0], uv[t, 2, 1]; A = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(A) < 1e-12: continue
        l0 = np.hypot(x2 - x1, y2 - y1); l1 = np.hypot(x0 - x2, y0 - y2); l2 = np.hypot(x1 - x0, y1 - y0)
        for j in range(max(0, int(min(y0, y1, y2) - slack)), min(W - 1, int(max(y0, y1, y2) + slack) + 1) + 1):
            for i in range(max(0, int(min(x0, x1, x2) - slack)), min(W - 1, int(max(x0, x1, x2) + slack) + 1) + 1):
                if slack > 0 and tri[j, i] >= 0: continue
                px, py = i + .5, j + .5; a = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / A; b = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / A; c = 1 - a - b
                e0, e1, e2 = slack * l0 / abs(A), slack * l1 / abs(A), slack * l2 / abs(A)
                if a >= -e0 and b >= -e1 and c >= -e2:
                    a, b, c = max(a, 0.0), max(b, 0.0), max(c, 0.0); s = a + b + c; tri[j, i] = t; bary[j, i, 0] = a / s; bary[j, i, 1] = b / s; bary[j, i, 2] = c / s
def raster(uv, W):
    """uv: (n, 3, 2), 0 to 1, y up -> triangle number and weights for every texel; row 0 is the top of the picture"""
    q = uv.astype(np.float64).copy(); q[..., 0] *= W; q[..., 1] = (1 - q[..., 1]) * W; tri = np.full((W, W), -1, np.int32); bary = np.zeros((W, W, 3), np.float32); _fill(q, tri, bary, W, 0.0); _fill(q, tri, bary, W, 0.9); return tri, bary

# ---- shade
def tree(P):
    """triangles (n, 3, 3) -> boxes of a balanced tree over them, in a good order"""
    C = P.mean(1); q = ((C - C.min(0)) / (np.ptp(C, axis=0).max() + 1e-9) * 1023).astype(np.int64); code = np.zeros(len(P), np.int64)
    for b in range(10):
        for a in range(3): code |= ((q[:, a] >> b) & 1) << (3 * b + a)
    order = np.argsort(code, kind="stable"); k = int(np.ceil(np.log2(max(1, len(P) / 4)))); leaves = 1 << k; cut = (np.arange(leaves + 1) * len(P)) // leaves; lo = np.full((2 * leaves - 1, 3), 1e9); hi = np.full((2 * leaves - 1, 3), -1e9); T = P[order].astype(np.float64)
    for i in range(leaves):
        if cut[i + 1] > cut[i]: s = T[cut[i]:cut[i + 1]].reshape(-1, 3); lo[leaves - 1 + i] = s.min(0) - 1e-4; hi[leaves - 1 + i] = s.max(0) + 1e-4
    for i in range(leaves - 2, -1, -1): lo[i] = np.minimum(lo[2 * i + 1], lo[2 * i + 2]); hi[i] = np.maximum(hi[2 * i + 1], hi[2 * i + 2])
    return T, order, lo, hi, cut, leaves - 1
@nb.njit(cache=True, fastmath=True)
def _hit(T, ob, lo, hi, cut, first, o, d, far, ok):
    st = np.empty(64, np.int64); n = 1; st[0] = 0; best = far; inv0, inv1, inv2 = 1 / (d[0] + 1e-12), 1 / (d[1] + 1e-12), 1 / (d[2] + 1e-12)
    while n:
        n -= 1; i = st[n]; a, b = (lo[i, 0] - o[0]) * inv0, (hi[i, 0] - o[0]) * inv0; t0, t1 = min(a, b), max(a, b); a, b = (lo[i, 1] - o[1]) * inv1, (hi[i, 1] - o[1]) * inv1; t0, t1 = max(t0, min(a, b)), min(t1, max(a, b)); a, b = (lo[i, 2] - o[2]) * inv2, (hi[i, 2] - o[2]) * inv2; t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
        if t1 < max(t0, 0.0) or t0 > best: continue
        if i < first: st[n] = 2 * i + 1; st[n + 1] = 2 * i + 2; n += 2; continue
        for k in range(cut[i - first], cut[i - first + 1]):
            if not ok[ob[k]]: continue
            e1x, e1y, e1z = T[k, 1, 0] - T[k, 0, 0], T[k, 1, 1] - T[k, 0, 1], T[k, 1, 2] - T[k, 0, 2]; e2x, e2y, e2z = T[k, 2, 0] - T[k, 0, 0], T[k, 2, 1] - T[k, 0, 1], T[k, 2, 2] - T[k, 0, 2]
            hx, hy, hz = d[1] * e2z - d[2] * e2y, d[2] * e2x - d[0] * e2z, d[0] * e2y - d[1] * e2x; det = e1x * hx + e1y * hy + e1z * hz
            if abs(det) < 1e-14: continue
            f = 1 / det; sx, sy, sz = o[0] - T[k, 0, 0], o[1] - T[k, 0, 1], o[2] - T[k, 0, 2]; u = f * (sx * hx + sy * hy + sz * hz)
            if u < 0 or u > 1: continue
            qx, qy, qz = sy * e1z - sz * e1y, sz * e1x - sx * e1z, sx * e1y - sy * e1x; v = f * (d[0] * qx + d[1] * qy + d[2] * qz)
            if v < 0 or u + v > 1: continue
            t = f * (e2x * qx + e2y * qy + e2z * qz)
            if t > 1e-3 and t < best: best = t
    return best
@nb.njit(parallel=True, cache=True)
def shade(T, ob, lo, hi, cut, first, P, N, src, table, rays, far, lift):
    """share of the sky each point misses, near walls counting more; table[a, b]: does b shade a?"""
    out = np.zeros(len(P), np.float32); m = len(rays)
    for i in nb.prange(len(P)):
        o = P[i] + N[i] * lift; s = 0.0; a = i * 2.399963; ca, sa = np.cos(a), np.sin(a); z = N[i]; ax = 1.0 if abs(z[0]) < .8 else 0.0; tx, ty, tz = ax, 1 - ax, 0.0; k = tx * z[0] + ty * z[1]; tx -= k * z[0]; ty -= k * z[1]; tz -= k * z[2]; l = np.sqrt(tx * tx + ty * ty + tz * tz) + 1e-9; tx /= l; ty /= l; tz /= l; bx, by, bz = z[1] * tz - z[2] * ty, z[2] * tx - z[0] * tz, z[0] * ty - z[1] * tx; d = np.empty(3)
        for r in range(m):
            x, y, w = rays[r]; x, y = x * ca - y * sa, x * sa + y * ca; d[0] = tx * x + bx * y + z[0] * w; d[1] = ty * x + by * y + z[1] * w; d[2] = tz * x + bz * y + z[2] * w; t = _hit(T, ob, lo, hi, cut, first, o, d, far, table[src[i]])
            if t < far: s += 1 - (t / far) ** 1.5
        out[i] = s / m
    return out
def rays(m):
    """evenly spread over the half sky, more of them upright"""
    i = np.arange(m) + .5; r = np.sqrt(i / m) * .985; a = np.pi * (1 + 5 ** .5) * i; return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], 1)

# ---- noise
@nb.njit(cache=True, fastmath=True, inline="always")
def _h(x, y, z, s):
    q = np.uint32(x * 73856093) ^ np.uint32(y * 19349663) ^ np.uint32(z * 83492791) ^ np.uint32(s * 2654435); return np.uint32((q ^ (q >> np.uint32(15))) * np.uint32(2246822519))
@nb.njit(cache=True, fastmath=True)
def _v(px, py, pz, s):
    x, y, z = int(np.floor(px)), int(np.floor(py)), int(np.floor(pz)); fx, fy, fz = px - x, py - y, pz - z; ux, uy, uz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz); r = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2): r += (ux if a else 1 - ux) * (uy if b else 1 - uy) * (uz if c else 1 - uz) * ((_h(x + a, y + b, z + c, s) >> np.uint32(8)) / 16777215.0)
    return r
@nb.njit(parallel=True, cache=True, fastmath=True)
def fbm(P, size, seed, octaves=3, gain=.5):
    """slow wandering, about -1 to 1"""
    out = np.empty(len(P), np.float32)
    for i in nb.prange(len(P)):
        s = 0.0; a = 1.0; t = 0.0; f = 1 / size
        for k in range(octaves): s += a * (_v(P[i, 0] * f + 7.1 * k, P[i, 1] * f + 3.3 * k, P[i, 2] * f + 5.7 * k, seed + k) - .5); t += a; a *= gain; f *= 2.03
        out[i] = 3.2 * s / t
    return out
@nb.njit(parallel=True, cache=True, fastmath=True)
def threads(P, D, wide, reach, seed, m=6):
    """noise drawn out along D: threads `wide` across and about `reach` long, -1 to 1"""
    out = np.empty(len(P), np.float32)
    for i in nb.prange(len(P)):
        s = 0.0; w = 0.0
        for k in range(-m, m + 1): t = k * reach / (2 * m); g = 1 - (k / (m + 1.0)) ** 2; s += g * _v((P[i, 0] + D[i, 0] * t) / wide, (P[i, 1] + D[i, 1] * t) / wide, (P[i, 2] + D[i, 2] * t) / wide, seed); w += g
        out[i] = (s / w - .5) * 5.2
    return out
@nb.njit(parallel=True, cache=True, fastmath=True)
def cells(P, size, seed):
    """the same rounded cells as the fat's shape: (0 in the crease to 1 in the middle, how near the middle, a number for each cell)"""
    out = np.empty((len(P), 3), np.float32)
    for i in nb.prange(len(P)):
        p0, p1, p2 = P[i, 0] / size, P[i, 1] / size, P[i, 2] / size; c0, c1, c2 = int(np.floor(p0)), int(np.floor(p1)), int(np.floor(p2)); a = 9.0; b = 9.0; n = 0.0
        for x in range(c0 - 1, c0 + 2):
            for y in range(c1 - 1, c1 + 2):
                for z in range(c2 - 1, c2 + 2):
                    q = _h(x, y, z, seed); u = (q & np.uint32(1023)) / 1023.0; v = ((q >> np.uint32(10)) & np.uint32(1023)) / 1023.0; w = ((q >> np.uint32(20)) & np.uint32(1023)) / 1023.0; d = np.sqrt((x + .1 + .8 * u - p0) ** 2 + (y + .1 + .8 * v - p1) ** 2 + (z + .1 + .8 * w - p2) ** 2)
                    if d < a: b = a; a = d; n = u
                    elif d < b: b = d
        out[i, 0] = min(1.0, (b - a) * 1.9); out[i, 1] = 1 - a; out[i, 2] = n
    return out
def spread(img, mask):
    """colour runs on past the edge of every island, so that nothing bleeds in when the picture is made smaller"""
    i = distance_transform_edt(~mask, return_distances=False, return_indices=True); return img[tuple(i)]
