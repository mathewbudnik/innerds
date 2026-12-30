"""What the changed shapes stand in, before and after: python3 models/body/last-mends/leftovers/clash.py <changed.npz> [key ...]
For every changed shape, only where it differs from the body as it was: area (mm2) of its surface inside each neighbour, and the greatest depth (mm).
Prints the pairs that grew by more than 3 mm2 or 0.2 mm. The other changed shapes count as they are now."""
import json, sys
sys.path.insert(0, 'models/body/muscle-mends')
import kit as K, numpy as np
from kit import now, cKDTree
new = np.load(sys.argv[1]); keys = sys.argv[2:] or sorted({k.split('|')[0] for k in new.files})
STEP = 1.
full = lambda k: next((s for s in now.SHAPES if s == k or s.rsplit(':', 1)[0] == k and s.count(':') == 2), None)
mesh = lambda k: K.weld(np.asarray(new[k + '|v'], float) * 1000, np.asarray(new[k + '|f'], np.int64))
every = {full(k): k for k in {q.split('|')[0] for q in new.files}}
boxes = {s: (now._V[i['v'][0]:sum(i['v'])].min(0) * 1000., now._V[i['v'][0]:sum(i['v'])].max(0) * 1000.) for s, i in now.SHAPES.items()}
fields = {}


def field(s, fresh):
    fresh = fresh and s in every
    if (s, fresh) not in fields:
        fields[s, fresh] = K.Solid(*(mesh(every[s]) if fresh else K.shape(s)), 1.)
    return fields[s, fresh]


def stands(p, s, fresh):
    F = field(s, fresh)
    i = np.flatnonzero(((p > F.box[0]) & (p < F.box[1])).all(1))
    d = np.zeros(len(p))
    if len(i): i = i[F(p[i], reach=8.)[0] < -.02]  # counted over with rays only where the nearest face says inside
    if len(i): d[i] = F.deep(p[i])
    return d


for k in keys:
    sid = full(k); a, b = K.weld(*K.shape(sid)), mesh(k)
    pts = []
    moved = np.vstack([v[cKDTree(w).query(v)[0] > .02] for v, w in ((a[0], b[0]), (b[0], a[0]))])
    moved = cKDTree(moved) if len(moved) else None
    for (v, f), other in ((a, b), (b, a)):
        area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
        p, i = K.G.scatter(v, f, area, STEP); area = (area / np.bincount(i, minlength=len(f)).clip(1))[i]  # what each dot stands for
        off = np.abs(K.Solid(*other, 1.)(p)[0]) > .06; off &= moved.query(p)[0] < 4 if moved else False; pts.append((p[off], area[off]))
    q = np.vstack([p for p, _ in pts])
    if not len(q): print(k, 'unchanged'); continue
    lo, hi = q.min(0), q.max(0); own = now.SHAPES[sid]['part']; said = []
    by = {}
    for s, (x, y) in boxes.items():
        if s != sid and (x < hi).all() and (y > lo).all():
            r = [stands(p, s, bool(j)) for j, (p, _) in enumerate(pts)]
            t = by.setdefault(now.SHAPES[s]['part'], [np.zeros(len(pts[0][0])), np.zeros(len(pts[1][0]))])
            for j in (0, 1): t[j] = np.maximum(t[j], r[j])
    for part, r in by.items():
        A, D = [w[d > .02].sum() for d, (_, w) in zip(r, pts)], [d.max(initial=0) for d in r]
        if A[1] > A[0] + 3 and D[1] > .1 or D[1] > D[0] + .2: said.append(f'{part}{" (its own)" if part == own else ""} {A[0]:.0f} -> {A[1]:.0f} mm2, {D[0]:.1f} -> {D[1]:.1f} mm')
    print(k, own, f'changed: {pts[0][1].sum():.0f} -> {pts[1][1].sum():.0f} mm2;', 'nothing worse' if not said else 'MORE: ' + '; '.join(said), flush=True)
