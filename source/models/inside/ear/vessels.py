"""Fine vessels on a surface: they wander and branch by rule, half sunk in what they lie on."""
import numpy as np
from scipy import ndimage as nd

from rods import unit


def vessels(field, box, seeds, rng, length=8., wide=.07, step=.2, bend=.15, fork=.09, ok=lambda p: np.ones(len(p), bool)):
    """`field`: zero on the surface, growing outward, in mm. seeds: points near it. Returns v, f, n. `wide`: half the width at the root."""
    slope = [nd.gaussian_filter(field, 1, order=np.eye(3, dtype=int)[k]) / box.step for k in range(3)]
    at = lambda f, p: nd.map_coordinates(f, box.index(p[None]).T, order=1, mode='nearest')[0]
    grad = lambda p: np.array([at(s, p) for s in slope])
    todo = [(np.array(p, float), None, wide * rng.uniform(.55, 1), length * rng.uniform(.5, 1.2)) for p in seeds]
    V, F, N, count = [], [], [], 0
    while todo:
        p, d, r, left = todo.pop()
        path, up, r0, drift = [], [], r, 0.
        total = left
        while left > 0:
            g = grad(p)
            size = np.linalg.norm(g)
            if size < .15:
                break
            n = g / size
            p = p - n * np.clip(at(field, p) / size, -.3, .3)
            if not ok(p[None])[0]:
                break
            if d is None:
                d = np.cross(n, unit(rng.standard_normal(3)))
            drift = .6 * drift + bend * rng.standard_normal()
            d = unit(d - n * (n @ d))
            d = unit(d + np.cross(n, d) * drift)
            path.append(p)
            up.append(n)
            if rng.random() < fork and left > .25 * total and len(path) > 2 and r0 > .025:
                side = rng.choice([-1, 1])
                todo.append((p, unit(d + side * .75 * np.cross(n, d)), r0 * .7 * (.35 + .65 * left / total), left * .8))
            p = p + d * step
            left -= step
        if len(path) < 5:
            continue
        path, up = np.array(path), np.array(up)
        path = nd.gaussian_filter1d(path, .8, axis=0, mode='nearest')
        along = unit(np.gradient(path, axis=0))
        out = unit(np.cross(up, along))
        k = np.linspace(1, 0, len(path))
        w = (r0 * (.3 + .7 * k) * np.minimum(1, k * 6 + .15))[:, None]
        rows = np.stack([path - out * w - up * .02, path + up * w * .7, path + out * w - up * .02], 1)
        side = np.stack([unit(up * .3 - out), up, unit(up * .3 + out)], 1)
        a = (np.arange(len(path) - 1)[:, None] * 3 + np.arange(2)[None]).ravel() + count
        V.append(rows.reshape(-1, 3))
        N.append(side.reshape(-1, 3))
        F.append(np.concatenate([np.stack([a, a + 1, a + 4], 1), np.stack([a, a + 4, a + 3], 1)]))
        count += len(path) * 3
    v, f, n = np.vstack(V), np.vstack(F), np.vstack(N)
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    wrong = np.einsum('ij,ij->i', c, n[f].sum(1)) < 0
    f[wrong] = f[wrong][:, ::-1]
    return v, f, n
