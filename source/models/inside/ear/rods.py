"""Rods along lines: muscles, tendons, nerves, tubes. In millimeters."""
import numpy as np
from scipy.interpolate import splev, splprep

from contour import volume

unit = lambda q: np.asarray(q, float) / np.linalg.norm(np.asarray(q, float), axis=-1, keepdims=True)


def flow(points, count, soft=0.):
    """A smooth line through points, evenly spaced."""
    q = np.asarray(points, float)
    u = splprep(q.T, s=soft, k=min(3, len(q) - 1))[0]
    p = np.array(splev(np.linspace(0, 1, 2000), u)).T
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    k = np.linspace(0, s[-1], count)
    return np.stack([np.interp(k, s, p[:, d]) for d in range(3)], 1), k


def carried(path, up):
    """Across and up at each point of a line, turning as little as it can."""
    t = unit(np.gradient(path, axis=0))
    u = np.empty_like(t)
    w = np.array(up, float)
    for i in range(len(t)):
        w = unit(w - t[i] * (w @ t[i]))
        u[i] = w
    return t, np.cross(t, u), u


def rod(path, wide, high, up=(0, 0, 1), around=20, caps=True, bumps=None):
    """A closed rod along a line: half widths across and up at each point. Gives points, triangles, and the way along at each point."""
    path = np.asarray(path, float)
    t, a, u = carried(path, up)
    th = np.arange(around) / around * 2 * np.pi
    w, h = np.broadcast_to(wide, len(path)), np.broadcast_to(high, len(path))
    k = 1 if bumps is None else bumps(np.arange(len(path))[:, None], th[None])
    v = path[:, None] + (np.cos(th)[None] * w[:, None] * k)[..., None] * a[:, None] + (np.sin(th)[None] * h[:, None] * k)[..., None] * u[:, None]
    n, m = len(path), around
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing='ij')
    p, q, r, s = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
    f = np.stack([p, q, r, p, r, s], -1).reshape(-1, 3)
    v, d = v.reshape(-1, 3), np.repeat(t, m, 0)
    if caps:
        v = np.vstack([v, path[0], path[-1]])
        d = np.vstack([d, t[0], t[-1]])
        j = np.arange(m)
        f = np.vstack([f, np.stack([np.full(m, n * m), (j + 1) % m, j], 1), np.stack([np.full(m, n * m + 1), (n - 1) * m + j, (n - 1) * m + (j + 1) % m], 1)])
    if volume(v, f) < 0:
        f = f[:, ::-1]
    return v, f, d
