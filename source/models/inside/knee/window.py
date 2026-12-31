"""The opening on the lateral side in front: what wraps the joint is cut away there, from the side of the patella to just behind the fibular collateral
ligament, so that kneecap, cartilage, meniscus and fat pad are seen without taking anything off. Called by parts.py for the sheets in CUT."""
import numpy as np

CUT = {'patellar-retinacula': 0, 'fibrous-capsule': 40, 'synovial-membrane': 8}   # and how many degrees further in behind the patella each is cut
MID = np.array([-72.5, -80.])                                               # the upright axis of the joint, as in sheets.py
BESIDE = np.array([[320, -31], [350, -32], [372, -30], [386, -32], [400, -37], [412, -37], [426, -33], [475, -31]], float)      # z, degrees round the joint, 0 in front: a narrow fringe beside the patella and its tendons stays
BACK = -100


def outside(v, deeper):
    """mm from the opening, below 0 in it."""
    turn = np.degrees(np.arctan2(v[:, 0] - MID[0], -(v[:, 1] - MID[1])))
    turn = np.where(turn > 90, turn - 360, turn)
    return np.radians(np.maximum(turn - np.interp(v[:, 2], *BESIDE.T) - deeper, BACK - turn)) * 38


def ears(p):
    """Triangles of a polygon in the plane that runs to the left."""
    ring, out = list(range(len(p))), []
    side = lambda a, b, c: (b[0] - a[0]) * (c[..., 1] - a[1]) - (b[1] - a[1]) * (c[..., 0] - a[0])
    while len(ring) > 3:
        best = None
        for i in range(len(ring)):
            a, b, c = ring[i - 1], ring[i], ring[(i + 1) % len(ring)]
            if side(p[a], p[b], p[c]) <= 1e-9:
                continue
            q = p[[k for k in ring if k not in (a, b, c)]]
            if ((side(p[a], p[b], q) >= 0) & (side(p[b], p[c], q) >= 0) & (side(p[c], p[a], q) >= 0)).any():
                continue
            long = np.sum((p[a] - p[c]) ** 2)
            if best is None or long < best[0]:
                best = (long, i, (a, b, c))
        if best is None:
            break
        out.append(best[2])
        ring.pop(best[1])
    return out + ([tuple(ring)] if len(ring) == 3 else [])


def cut(v, f, more, deeper, cap=True):
    """The sheet without its share in the opening. more: {name: values of the points}, normals as "n"."""
    d = outside(v, deeper)
    d[abs(d) < 1e-4] = 1e-4
    values, size, new, made = {'v': v, **more}, len(v), {}, []
    a, b = [], []

    def meet(i, j):
        key = (min(i, j), max(i, j))
        if key not in new:
            new[key] = size + len(a)
            a.append(key[0]), b.append(key[1])
        return new[key]

    rim = {}
    for t in f:
        out = d[t] > 0
        if out.all():
            made.append(tuple(t))
        elif out.any():
            k = int(np.argmax(out if out.sum() == 1 else ~out))              # the corner that is alone on its side
            i, j, l = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            p, q = meet(i, j), meet(i, l)
            if out.sum() == 1:
                made.append((i, p, q))
                rim[q] = p                                                   # the open edge, against the way the triangle runs
            else:
                made += [(p, j, l), (p, l, q)]
                rim[p] = q
    a, b = np.array(a), np.array(b)
    w = d[a] / (d[a] - d[b])
    values = {k: np.concatenate([x, x[a] + (x[b] - x[a]) * (w[:, None] if x.ndim > 1 else w)]) for k, x in values.items()}
    if cap:
        while rim:
            loop = [next(iter(rim))]
            while loop[-1] in rim:
                loop.append(rim.pop(loop[-1]))
            assert loop[0] == loop[-1], 'the cut edge is not closed'
            loop = loop[:-1]
            p = values['v'][loop]
            flat = np.stack([p[:, 2], -np.hypot(*(p[:, :2] - MID).T)], 1)
            turned = np.sum(flat[:, 0] * np.roll(flat[:, 1], -1) - flat[:, 1] * np.roll(flat[:, 0], -1)) < 0
            t = np.array(ears(flat[::-1] if turned else flat))
            t = len(loop) - 1 - t[:, ::-1] if turned else t
            assert len(t) == len(loop) - 2, 'the cut face is not whole'
            first = len(values['v'])
            face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]).sum(0)
            values = {k: np.concatenate([x, np.tile(face / np.linalg.norm(face), (len(loop), 1)) if k == 'n' else x[loop]]) for k, x in values.items()}   # a face of its own, so that its edge is sharp
            made += [tuple(x) for x in t + first]
    f = np.array(made)
    used, f = np.unique(f, return_inverse=True)
    return {k: x[used] for k, x in values.items()}, f.reshape(-1, 3)
