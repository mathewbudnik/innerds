"""Step 3 of the brain: surfaces for the folds of one half, and what one sees where they are cut apart.

    python3 models/inside/brain/skin.py left|right|cerebellum|stem        reads tmp/folds-<side>.npz, writes tmp/skin-<side>.npz

Every fold gets its outside, and the faces with which it joins its neighbours and the white middle: gray at the rim, white
inside. Neighbours share the points along their common edges, and the outside is shaded as one, so no seam shows while they
lie together.
"""
import sys, time
import numpy as np
from scipy import ndimage as nd
import blocks as B
import charts
from blocks import ease
from mesh import edges, neighbours, normals, thin

side = sys.argv[1]
t0 = time.time()
say = lambda *a: print(f'SKIN {side} {time.time() - t0:5.1f} s', *a, flush=True)
z = np.load(f'{B.HERE}/tmp/folds-{side}.npz')
kind, pial, keys, lo, H = z['kind'], z['pial'].astype(np.float32), list(z['keys']), z['lo'], float(z['h'])
MID = 255
v, skin, f, pair = B.net(kind, pial)
say(len(f), 'triangles')
a, b = pair.min(1), pair.max(1)
flip = pair[:, 0] != a
fold = lambda x: np.where((x > 100) & (x < MID), x - 100, x)     # white and gray of one fold together
keep = (a == 0) | (fold(a) != fold(b))
f, a, b = np.where(flip[:, None], f[:, ::-1], f)[keep], a[keep].astype(int), b[keep].astype(int)  # every triangle now faces from a to b
sheet = a * 256 + b

# ---- the lines where sheets meet
e = np.sort(edges(f), 1)
code = e[:, 0].astype(np.int64) * len(v) + e[:, 1]
order = np.argsort(code, kind='stable')
c, s = code[order], np.tile(sheet, 3)[order]
first = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
low, high = np.minimum.reduceat(s, first), np.maximum.reduceat(s, first)
line = np.stack([c[first] // len(v), c[first] % len(v)], 1)[low != high]
mean, _ = neighbours(len(v), e)
along, count = neighbours(len(v), line)
on_line, knot = count > 0, (count > 0) & (count != 2)
outside = np.unique(f[a == 0])
out = np.zeros(len(v), bool)
out[outside] = True
say(len(line), 'edges on lines;', knot.sum(), 'knots')


def settle(p):
    """Back onto the outside."""
    g = [B.sample(pial, p + d) - B.sample(pial, p - d) for d in np.eye(3) * .5]
    g = np.stack(g, 1)
    m = (g ** 2).sum(1, keepdims=True).clip(.02)
    return p - (B.sample(pial, p)[:, None] * g / m).clip(-.6, .6)


v = v.astype(np.float64)
for i in range(14):
    new = mean @ v
    at_line = along @ v
    new[on_line] = at_line[on_line]
    free = ~out | on_line
    v[free] += .6 * (new - v)[free]
    if i % 3 == 2:
        rim = out & on_line
        v[rim] = settle(v[rim])
v[out] = settle(v[out])
say('lines smoothed')

# ---- fewer points along the lines: about one every STEP mm, or every FINE mm round the small nuclei, which are looked at close up
STEP, FINE = 1.8, .7
small = [i for i, k in enumerate(keys, 1) if k.endswith(('nigra', 'nucleus', 'olive'))]
close = np.zeros(len(v), bool)
close[f[np.isin(a, small) | np.isin(b, small)]] = True
ends = {}
for p, q in line:
    ends.setdefault(p, []).append(q)
    ends.setdefault(q, []).append(p)
new = np.arange(len(v))
seen = set(np.flatnonzero(knot).tolist())
fixed = set(seen)


def walk(start, step):
    chain = [start, step]
    while chain[-1] not in fixed and len(ends[chain[-1]]) == 2:
        x = ends[chain[-1]]
        nxt = x[0] if x[0] != chain[-2] else x[1]
        if nxt == start:
            chain.append(nxt)
            break
        chain.append(nxt)
    return chain


chains = [walk(k, q) for k in np.flatnonzero(knot).tolist() for q in ends[k] if k < 1e12]
inner = {tuple(sorted((c[0], c[1]))) for c in chains}
done = set(x for c in chains for x in c)
for p in ends:
    if p not in done:
        c = walk(p, ends[p][0])
        chains.append(c)
        done.update(c)
taken = set()
for c in chains:
    if (c[-1], c[-2]) in taken or len(c) < 3:
        continue
    taken.add((c[0], c[1]))
    way = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(v[c], axis=0), axis=1))]) * H
    n = max(int(round(way[-1] / (FINE if close[c].mean() > .5 else STEP))), 1 if c[0] != c[-1] else 3)
    stay = np.searchsorted(way, np.linspace(0, way[-1], n + 1)).clip(0, len(c) - 1)
    near = stay[abs(way[:, None] - way[stay][None]).argmin(1)]
    for x, y in zip(c[1:-1], near[1:-1]):
        new[x] = c[y]
g = new[f]
good = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 2] != g[:, 0])
f, a, b, sheet = g[good], a[good], b[good], sheet[good]
lock = np.zeros(len(v), bool)
lock[new[on_line]] = True
say('lines thinned to', lock.sum(), 'points')

# ---- thin the sheets
grad = np.stack([B.sample(pial, v + d) - B.sample(pial, v - d) for d in np.eye(3) * .8], 1)
n = np.where(out[:, None], grad / np.linalg.norm(grad, axis=1, keepdims=True).clip(1e-9), normals(v, f))
mm = (v + lo) * H
which = np.unique(sheet)
sheets = [f[sheet == s] for s in which]
fine = 'line' in z
error = lambda s: (.07 if side in ('stem', 'cerebellum') else .155) if s < 256 else .03 if s // 256 in small or s % 256 in small else .55
sheets = thin(f'skin-{side}', mm, n, sheets, lock, [error(s) for s in which], [(.33 if side in ('left', 'right') else .2) if s < 256 else .15 for s in which])
cut = [(s, x) for s, x in zip(which, sheets) if s >= 256]
g, of = np.concatenate([x for s, x in zip(which, sheets) if s < 256])[:, ::-1], np.repeat([fold(s) for s in which if s < 256], [len(x) for s, x in zip(which, sheets) if s < 256])
say(len(g), 'triangles outside,', sum(len(x) for _, x in cut), 'on cuts')


def lip(v, n, f, old, top):
    """A lip of .015 mm from a part's border onto the next one, so that no crack shows between them where the border runs over
    a crown: the finished file rounds the places of points to .006 mm, in every part by steps of its own. It has points of its own
    along the border too, for in common ones its shade would show on the part. Gives the triangles to add, whose they are, and
    the new points: where, and like which one."""
    e, who = edges(f), np.tile(of, 3)
    s = np.sort(old[e], 1).astype(np.int64)
    order = np.lexsort((who, s[:, 0] * len(top) + s[:, 1]))
    s, w = s[order], who[order]
    i = np.flatnonzero((s[1:] == s[:-1]).all(1) & (w[1:] != w[:-1]) & top[s[1:]].all(1))
    a, b = e[order[i]].T
    way = np.cross(v[b] - v[a], n[a])
    way /= np.linalg.norm(way, axis=1, keepdims=True).clip(1e-9)
    like, new = np.r_[a, b, a, b], len(v) + np.arange(4 * len(a)).reshape(4, -1)
    return np.concatenate([np.stack([new[0], new[2], new[3]], 1), np.stack([new[0], new[3], new[1]], 1)]), np.tile(w[i], 2), v[like] + np.r_[0 * way, 0 * way, .015 * way, .015 * way], like


common = dict(keys=keys, cut_v=mm.astype(np.float32), cut_f=np.concatenate([x for _, x in cut]), cut_sheet=np.repeat([s for s, _ in cut], [len(x) for _, x in cut]))
if fine:                                                          # no picture: the lines between the leaves have points of their own
    more, whose, p, like = lip(mm, n, g, np.arange(len(v)), np.ones(len(v), bool))
    line = B.sample(z['line'].astype(np.float32), v)
    np.savez(f'{B.HERE}/tmp/skin-{side}.npz', v=np.r_[mm, p].astype(np.float32), n=np.r_[n, n[like]].astype(np.float32), line=np.r_[line, line[like]].astype(np.float32), f=np.r_[g, more], of=np.r_[of, whose], **common)
    sys.exit()

# ---- the outside laid flat for its picture: what lies deep in a groove gets less room
low = B.sample(z['cover'].astype(np.float32), v[g].mean(1))
size = 1536 if side == 'cerebellum' else 2048
old, uv, h, scale = charts.flat(mm, g, 1 - .45 * ease(-low, 4, 9), size)
say('laid flat')
more, whose, p, like = lip(mm[old], n[old], h, old, -B.sample(z['cover'].astype(np.float32), v) < 1.2)
np.savez(f'{B.HERE}/tmp/skin-{side}.npz', v=np.r_[mm[old], p].astype(np.float32), n=np.r_[n[old], n[old][like]].astype(np.float32), uv=np.r_[uv, uv[like]].astype(np.float32), f=np.r_[h, more], of=np.r_[of, whose], scale=scale, size=size, **common)
say(len(more), 'triangles in the lips at the borders')
