"""The testes with their coat, lobules, net and epididymis. The left one opens; the right one is its mirror image, a little larger.

Everything is made in the testis's own frame: a outward, b back, c up along its length (frame.py)."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import Delaunay
import forms
from forms import Box, Kit, along, cells, curve, join, least, most, noise, normals, path_field, skin, smooth, split, trim, tube, unit
from frame import EGG, RIGHT_SIDE, TESTIS, egg, place, turned

COAT = .45                                                                   # mm: NIS, P 1942
RIM = lambda b: 2.7 * smooth(b, 6.5, 13.5)                                    # the cut of the coat runs along the middle of the front edge, and beside the bed of the net at the back
FOCUS, FAR = 10.6, 12.5                                                      # the lobules run out from this line at the back edge (b, and half its length)
ALONG = 15                                                                   # long wedges lengthwise (T 853, 854)
NOTCH = (5, 9, np.radians(40))                                               # these leave, from this angle outward to the back


# ------------------------------------------------------------------ the white coat
def shell(side):
    """Half of the coat as a grid of rings about the side it faces: outer points, their way out, and place in the picture."""
    A, B, C = EGG
    t = np.arange(144) / 144 * 2 * np.pi
    end = np.full(len(t), np.pi / 2)
    for _ in range(60):
        end = np.arccos(np.clip(RIM(B * np.sin(end) * np.cos(t)) / A, -1, 1))
    end = end if side > 0 else np.pi - end
    r = np.linspace(0, 1, 40)[1:, None] ** .9 * end
    p = np.stack([side * A * np.cos(r), B * np.sin(r) * np.cos(t), C * np.sin(r) * np.sin(t)], -1)
    if side < 0:
        p[-1] = shell(1)[0][-1]
    else:                                                                    # the halves share this edge: no slit opens between them, also after each has been thinned by itself
        p[-1] = forms.straighten(p[-1], np.stack([np.arange(len(t)), np.roll(np.arange(len(t)), -1)], 1), 1e-6)
    return p, np.stack([r / np.radians(112) * np.cos(t), r / np.radians(112) * np.sin(t)], -1)


def coat(side):
    """(outer skin, inner skin with the cut edge): points, triangles, normals, and for the outer one its place in the picture."""
    p, q = shell(side)
    rows, cols = p.shape[:2]
    mid = np.array([side * EGG[0], 0, 0.])
    i = np.arange(rows * cols).reshape(rows, cols)
    j = np.roll(i, -1, 1)
    f = np.concatenate([np.stack([i[:-1].ravel(), i[1:].ravel(), j[1:].ravel()], 1), np.stack([i[:-1].ravel(), j[1:].ravel(), j[:-1].ravel()], 1), np.stack([np.full(cols, rows * cols), i[0], j[0]], 1)])
    v = np.concatenate([p.reshape(-1, 3), mid[None]])
    n = egg(v)[1]
    uv = np.concatenate([q.reshape(-1, 2), [[0, 0]]])
    uv = np.stack([(.25 if side > 0 else .75) + .25 * uv[:, 0], .75 + .25 * uv[:, 1]], 1)      # the left testis; the right one's place is right below it
    if side < 0:
        f = f[:, ::-1]
    k = np.arange(cols) + (rows - 1) * cols                                  # the cut edge
    inner = v - COAT * n
    edge_v = np.concatenate([v[k], inner[k]])
    way = unit(along(np.concatenate([v[k][-1:], v[k], v[k][:1]]))[1:-1])
    edge_n = np.cross(n[k], way)
    edge_n *= np.sign(np.einsum('ij,ij->i', edge_n, v[k] - v[(rows - 4) * cols + np.arange(cols)]))[:, None]
    a = np.arange(cols)
    b = np.roll(a, -1)
    lip = np.concatenate([np.stack([a, b, b + cols], 1), np.stack([a, b + cols, a + cols], 1)])
    c = np.cross(edge_v[lip[:, 1]] - edge_v[lip[:, 0]], edge_v[lip[:, 2]] - edge_v[lip[:, 0]])
    lip = lip if np.einsum('ij,ij->', c, np.concatenate([edge_n, edge_n])[lip[:, 0]]) > 0 else lip[:, ::-1]
    return (v, f, n, uv), join((inner, f[:, ::-1], -n), (edge_v, lip, np.concatenate([edge_n, edge_n])))


# ------------------------------------------------------------------ the lobules
def fan(a, b, c):
    """The lobules spread from the line of the net like the leaves of a fan: which leaf (0 to 15 from the top), which way across
    (0 to the front, + outward), how far from the line, and how wide a leaf and a radian are there."""
    r = np.sqrt(a ** 2 + (b - FOCUS) ** 2)
    one, two = np.sqrt(r ** 2 + (c - FAR) ** 2), np.sqrt(r ** 2 + (c + FAR) ** 2)
    nu = np.arccos(((two - one) / (2 * FAR)).clip(-1, 1))
    ch = ((one + two) / (2 * FAR)).clip(1)
    return nu / np.pi * ALONG, np.arctan2(a, FOCUS - b), r, FAR * np.sqrt(np.maximum(ch ** 2 - 1 + np.sin(nu) ** 2, 1e-6)) * np.pi / ALONG


def lobules(box, across=None):
    """For every point of a box: how far (mm) it is to the wall of its lobule, and which one it is in. The wedges run from the net to the coat and are
    parted only once more, toward the front edge; or, for those that come out, all along at an angle `across`."""
    a, b, c = np.broadcast_arrays(*box.xyz)
    leaf, turn, r, wide = fan(a, b, c)
    leaf = leaf + .30 * noise(a, b, c, 8, 11) + .10 * noise(a, b, c, 3.5, 12)
    i = np.floor(leaf)
    bend = np.radians(9) * noise(a, b, c, 8, 13)
    if across is None:
        away = turn + bend - np.radians(14 + 14 * np.sin(i * 2.4))
        j, two = np.floor(away / 9), np.abs(away) * r
    else:
        turn = (turn + bend) / across + .5 * (i % 2)
        j = np.floor(turn)
        two = np.minimum(turn - j, j + 1 - turn) * r * across
    one = np.minimum(leaf - i, i + 1 - leaf) * wide
    return np.minimum(one, two).astype(np.float32), (i * 40 + j + 20).astype(np.int32)


def notch(box):
    """Where the loose lobules were: negative inside."""
    a, b, c = np.broadcast_arrays(*box.xyz)
    leaf, turn, r, wide = fan(a, b, c)
    leaf = leaf + .30 * noise(a, b, c, 8, 11) + .10 * noise(a, b, c, 3.5, 12)
    first, last, angle = NOTCH
    return np.maximum(np.maximum(first - leaf, leaf - last - 1) * wide, (angle - turn - .06 * noise(a, b, c, 7, 15)) * r).astype(np.float32)


def patterned(v, f, n, mm=8.0):
    """Points, triangles, normals and places in the repeating picture of packed tubules, each piece of the surface by itself."""
    name = forms.pieces(v, f)
    out = []
    axes = np.eye(3)
    rng = np.random.default_rng(4)
    for k in range(name.max() + 1):
        g = f[name[f[:, 0]] == k]
        if len(g) < 4:
            continue
        side = np.abs(unit(n[g].sum(1)) @ axes).argmax(1)
        shift = rng.random(2)
        for m in range(3):
            h = g[side == m]
            if len(h):
                used, back = np.unique(h, return_inverse=True)
                p, q = [(1, 2), (0, 2), (0, 1)][m]
                out.append((v[used], back.reshape(-1, 3), n[used], v[used][:, [p, q]] / mm + shift))
    return join(*out)


def tubules(kit):
    box = Box((-3.5, -15.5, -23.5), (13, 15.5, 23.5), .2)
    a, b, c = box.xyz
    p = np.stack(np.broadcast_arrays(a, b, c), -1)
    whole = egg(p)[0].astype(np.float32) + COAT + .12
    del p
    wall, name = lobules(box)
    gone = notch(box)
    bed = net_bed(box)
    whole = most(whole - .38 * (1 - np.exp(-(wall / .9) ** 2)) + .33, most(1.5 - bed, .12 - bridge(box), .2), .5)     # each lobule swells a little, but stays within the coat; the net keeps its bed, and the straight tubes their room
    left = most(whole, -gone, .6)
    groove = lambda f, deep: most(f, .30 * smooth(f, -deep, 0) - wall, .25)
    left = box.soften(groove(left, 1.0), .16)
    body = box.surface(left)
    body = trim(*body, body[0][:, 0] + 1.6)[:3]                               # the half that stays covered is left out
    body = trim(*body, box.at(whole, body[0]) + 14)[:3]
    (v, f, n), line = split(body, box.at(wall, body[0]) - .11, .07)
    piece = forms.pieces(v, f)[f[:, 0]]                                      # crumbs of a lobule go with the walls round them
    crumb = np.bincount(piece, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2)[piece] < 1.5
    used, back = np.unique(f[crumb], return_inverse=True)
    shown = np.unique(name[(whole < 0) & (gone > 0)], return_counts=True)[1] * box.step ** 3
    print('lobules', (shown > 20).sum(), 'in this half and a little beyond; on its face', len(np.unique(name[(np.abs(whole) < .2) & (gone > 0) & (box.xyz[0] > -1.6)])))
    return box, whole, gone, (v, f[~crumb], n), join(line, (v[used], back.reshape(-1, 3), n[used]))


LOOSE = [((-4.6, 0, 9.4), 1), ((-4.6, -4.7, -7.2), -1), ((-4.6, 4.7, -7.2), -1)]      # where three of them wait in the hidden half, and which way their wide end points


def loose_lobules(box, whole, gone):
    """Three lobules from the notch, laid flat side by side. They lie in the half that stays covered until the coat opens."""
    wall, name = lobules(box, np.radians(29))
    ids, count = np.unique(name[(gone < -.3) & (whole < 0)], return_counts=True)
    full = np.array([(count[k] * box.step ** 3) / ((name == i) & (whole < 0)).sum() / box.step ** 3 for k, i in enumerate(ids)])
    size = count * box.step ** 3
    good = [i for i in ids[np.argsort(-size)] if full[list(ids).index(i)] > .72 and size[list(ids).index(i)] < 330][:3]
    out = []
    for i, (spot, way) in zip(good, LOOSE):
        at = np.argwhere(name == i)
        lo, hi = at.min(0).clip(3) - 3, at.max(0) + 4
        cut = tuple(slice(*q) for q in zip(lo, hi))
        small = Box(box.low + lo * box.step + 1e-6, box.low + (np.array(whole[cut].shape) + lo - 1) * box.step - 1e-6, box.step)
        field = np.where(name[cut] == i, most(whole[cut], .30 - wall[cut], .5), .6).astype(np.float32)
        v, f, n = forms.without_crumbs(*small.surface(small.soften(field[tuple(slice(0, k) for k in small.shape)], .2)), 5)
        v, f, n, uv = patterned(v, f, n)
        mid = v.mean(0)
        e = np.linalg.svd(v - mid, full_matrices=False)[2]
        base = np.array([0, FOCUS, mid[2] * .6])                             # its narrow end was at the net
        long = e[0] * np.sign(e[0] @ (mid - base))
        turn = np.stack([np.cross(e[1], long * way), e[1], long * way])      # thin across the view, long end up or down
        out.append(((v - (v @ long).mean() * 0 - mid) @ turn.T + spot, f, n @ turn.T, uv))
    return join(*out)


def threads(rng):
    """Four single tubules, coiled tight at the upper end, then pulled loose, each in its own way (T 854). 0.35 mm wide: twice their real width."""
    out = []
    for k, far in enumerate((27, 33, 30, 24)):
        s = np.arange(0, 104 + 14 * (k % 3), .2)
        u = s / s[-1]
        any_ = lambda size, seed: noise(s, 0 * s + 3 * k, 0 * s + 9 * k, size, seed)
        wave = (2.7 + 7.5 * smooth(u, .22, .9)) * (1 + .45 * any_(9, 45))      # no two bends alike
        phase = np.cumsum(.2 / wave) * 2 * np.pi + k * 1.7
        lean = np.interp(u, [0, .3, .7, 1], [2.02, 1.9, 1.35, .8]) * (1 + .30 * any_(7, 46)).clip(0, 1.12)
        a = -np.pi / 2 + lean * np.sin(phase) + .5 * smooth(u, .1, .5) * any_(17, 47)
        p = np.cumsum(np.stack([np.cos(a), np.sin(a)], 1) * .2, 0)
        slow = gaussian_filter1d(p[:, 0], 60, mode='nearest')
        p[:, 0] += 1.6 * smooth(u, .15, .7) * any_(30, 48) - slow             # it wanders, but keeps to its own strip
        p[:, 1] = (p[:, 1] - p[0, 1]) / np.ptp(p[:, 1]) * far + 14.6
        out.append(tube(np.stack([-2.0 + .30 * np.cos(phase) + .5 * (k % 2), p[:, 0] * .95 + (k - 1.5) * 4.6, p[:, 1]], 1), .175, 5, 'round')[:3])
    return join(*out)


# ------------------------------------------------------------------ the net and its bed
def net_bed(box):
    """The white wedge at the back edge that holds the net: 25 long, 6 across, 5 to 6 deep, wider above."""
    a, b, c = box.xyz
    half = (.7 + 2.1 * smooth(b, 7.6, 13.4)) * (1 + .018 * c)
    end = np.maximum(c - 13.2 - .12 * (b - 8), -11.8 - c)
    p = np.stack(np.broadcast_arrays(a, b, c), -1)
    inside = egg(p)[0].astype(np.float32) + COAT + .05
    return most(most(most(np.abs(a) - half, 8.0 - b, 1.2), end, 2.0), inside, .3).astype(np.float32)


def bridge(box):
    """The same white tissue as a thin sheet that goes on under the tips of the lobules; the straight tubes lie on it."""
    a, b, c = box.xyz
    return most(most(np.abs(a + .75) - .4, 5.6 - b, .4), most(np.abs(c - .7) - 12, b - 9.5, .4), .4).astype(np.float32)


def leaf_point(leaf, turn, r):
    """The place in the middle of a lobule, `r` from the line of the net: the other way round than fan()."""
    want = leaf
    for _ in range(6):
        nu = np.clip(leaf, .3, ALONG - .3) * np.pi / ALONG
        p = np.array([r * np.sin(turn), FOCUS - r * np.cos(turn), FAR * np.hypot(1, r / FAR / np.sin(nu)) * np.cos(nu)])
        leaf = want - float(.30 * noise(*p, 8, 11) + .10 * noise(*p, 3.5, 12))
    return p


def net(rng):
    """The net: round tubes, linked with one another, half sunk in the white bed (Gray 1243, T 853, 855), and the straight tubes that lead into it
    from the tips of the lobules, 0.5 mm wide."""
    box = Box((-3.6, 4.6, -14), (3.6, 15, 16), .16)
    face = lambda b, c: (.7 + 2.1 * smooth(b, 7.6, 13.4)) * (1 + .018 * c)      # the outer side of the bed: net_bed
    b, c = np.meshgrid([8.5, 9.9, 11.4, 12.9], np.arange(-10.6, 13.4, 1.75), indexing='ij')
    c = c + .85 * (np.arange(4) % 2)[:, None]
    flat = np.stack([b.ravel(), c.ravel()], 1) + rng.uniform(-.42, .42, (b.size, 2))
    knots = np.column_stack([face(*flat.T) - .06 - .35 * (flat[:, 0] < 9), flat])
    t = Delaunay(flat * [1, .8]).simplices
    links = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [0, 2]]]), 1), axis=0)
    far = np.linalg.norm(knots[links[:, 0]] - knots[links[:, 1]], axis=1)
    links = links[(far < 2.9) & (rng.random(len(links)) > .30)]
    tubes = np.full(box.shape, 3.0, np.float32)
    for i, j in links:
        mid = (knots[i] + knots[j]) / 2 + rng.normal(0, .22, 3) * [.2, 1, 1]
        tubes = np.minimum(tubes, path_field(box, curve([knots[i], mid, knots[j]], step=.2), rng.uniform(.22, .44)))
    way = []
    for leaf in range(ALONG):
        for turn in (-4, 13, 31) if NOTCH[0] <= leaf <= NOTCH[1] else (28, 62):
            turn = np.radians(turn + rng.uniform(-4, 4))
            at = leaf + rng.uniform(.3, .7)
            tip, near = leaf_point(at, turn, 5.4), leaf_point(at, turn, 4.0)
            goal = knots[np.argmin(np.linalg.norm(knots - near, axis=1))]
            if np.linalg.norm(goal - near) < 4.5:
                near[0] = max(near[0], -.12)                                 # on the white sheet, not in it
                tip[0] = max(tip[0], -.05)
                way.append(curve([tip, near, near * .45 + goal * .55 + [.12, 0, 0], goal], step=.2))
    for p in way:
        tubes = np.minimum(tubes, path_field(box, p, .23))
    tubes = box.soften(tubes, .13)
    bed = box.soften(least(net_bed(box) + .16, bridge(box), .5) + .05 * noise(*box.xyz, 1.6, 31), .2)
    inside = egg(np.stack(np.broadcast_arrays(*box.xyz), -1))[0].astype(np.float32) + COAT + .05
    body = box.surface(most(least(bed, tubes, .22), inside, .1))
    body = trim(*body, body[0][:, 0] + 1.2)[:3]                               # the side that stays covered is left out
    body = forms.without_crumbs(*body, .3)
    print('net:', len(links), 'links;', len(way), 'straight tubes')
    return split(body, box.at(bed - tubes, body[0]) - .02, .06)


def ducts_out(rng):
    """The first stretch of ten small ducts: out of the upper end of the net, through the coat, then winding in ever wider turns, each toward its own
    cone in the head of the epididymis (Gray 1244, T 851)."""
    out = []
    for k in range(10):
        s = (k - 4.5) / 4.5
        start = np.array([.7 * np.sin(k * 2.1), 10.6 + .5 * np.cos(k * 1.3), 11.5 + .3 * k])
        top = np.array([1.35 + (1.25 if k % 2 else -1.25), 9.4 - 8.6 * (s * .5 + .5), 0])
        top[2] = EGG[2] * np.sqrt(1 - (top[1] / EGG[1]) ** 2 - (top[0] / EGG[0]) ** 2)
        way = unit(egg(top)[1] + [.16 * (1 if k % 2 else -1) + .06, -.22 * s, 0])
        far = rng.uniform(4.3, 6.2)
        q = curve([start, start * .45 + top * .55 - way * 2.2, top - way * .2, top + way * far * .5, top + way * far + [.25 * np.sin(k), .3 * np.cos(2 * k), 0]], step=.055)
        up = (q - top) @ way
        wide = .34 * smooth(up, -.3, .9) + (.62 + .12 * np.sin(k * 1.9)) * smooth(up, .8, far)
        rough = lambda size, seed: noise(up, 0 * up + 3 * k, 0 * up + seed, size, 35)
        u, w = forms.carried(q)
        turn = np.cumsum(.055 * 2 * np.pi / (1.05 - .30 * smooth(up, .5, far)) * (1 + .35 * rough(.8, 0))) + k      # no two turns alike
        x, y = wide * (1 + .45 * rough(.5, 4)) * np.cos(turn) + .5 * wide * rough(1.2, 8), wide * (1 + .45 * rough(.5, 12)) * np.sin(turn) + .5 * wide * rough(1.2, 16)
        q = q + x[:, None] * u + y[:, None] * w
        out.append(tube(q, .20, 5, 'round')[:3])
    return join(*out)


# ------------------------------------------------------------------ the epididymis
EPI = np.array([  # a, b, c, and half its width and its height over the testis
    (.8, -7.2, 22.6, 1.9, 1.7), (1.1, -3.6, 24.0, 3.9, 3.1), (1.7, 1.8, 24.6, 4.7, 3.9), (2.7, 7.6, 22.9, 4.5, 3.8), (4.0, 12.6, 17.9, 3.3, 3.0), (5.0, 15.6, 10.6, 2.35, 2.0),
    (5.4, 16.5, 1.5, 2.05, 1.85), (5.0, 15.9, -7.5, 2.05, 1.85), (3.9, 13.4, -15.2, 2.35, 2.0), (2.2, 9.4, -20.6, 2.65, 2.3), (.6, 5.2, -23.3, 2.7, 2.35), (-.9, 1.4, -24.2, 2.2, 2.0), (-1.7, -.3, -24.1, 1.5, 1.4)])


def epididymis():
    """Head, body and tail in one: a grid of points, and how long and how big round it is, for the picture of its coils."""
    p = curve(EPI, step=.3)
    s = np.arange(len(p)) * .3
    gap = .18 + .45 * smooth(s, 20, 30) * (1 - smooth(s, 58, 64))              # head and tail lie on the coat, a slit parts the body from it
    far, way = egg(p[:, :3])
    p[:, :3] -= gaussian_filter1d(np.maximum(far - p[:, 4] - gap, 0), 6, mode='nearest')[:, None] * way
    t, q = along(p), p[:, :3]
    up = egg(q)[1]
    up = unit(up - t * np.einsum('ij,ij->i', up, t)[:, None])
    across = np.cross(t, up)
    cols = 48
    turn = np.arange(cols) / cols * 2 * np.pi - np.pi                         # the seam lies on the side of the testis
    x, y = np.sin(turn), np.cos(turn)
    round_off = np.sqrt(np.clip(1 - (1 - np.minimum(s, s[-1] - s) / 2.0).clip(0, 1) ** 2, .02, 1))      # both ends are domes
    w, h = p[:, 3] * round_off, p[:, 4] * round_off
    head = 1 - smooth(s, 19, 26)
    slant = s[:, None] + 1.8 * np.sin(turn)[None] + 1.1 * noise(s[:, None], x[None] * 4, y[None] * 4, 4.5, 41)
    lobes = np.abs(np.sin(np.pi * slant / 2.7))                              # ten cones lie side by side in the head
    small = noise(s[:, None], x[None] * w[:, None], y[None] * h[:, None], 1.7, 42)
    grow = head[:, None] * .30 * (lobes ** .6 - .75) + (.13 + .10 * (1 - head[:, None])) * small
    g = q[:, None] + (w[:, None] * x + grow * x)[..., None] * across[:, None] + (h[:, None] * y + grow * y)[..., None] * up[:, None]
    far, way = egg(g)
    gap = gap[:, None]
    g = g + (np.maximum(gap - far, 0) * smooth(gap - far, -.2, .2))[..., None] * way
    around = np.linalg.norm(np.diff(np.concatenate([g, g[:, :1]], 1), axis=1), axis=2).sum(1)
    return g, s, around


# ------------------------------------------------------------------ all of it
def build():
    kit, rng = Kit(), np.random.default_rng(8)
    skins = {s: coat(s) for s in (1, -1)}
    g, s, around = epididymis()
    ev, ef, en, euv = skin(g)
    for side, word in ((1, 'left'), (-1, 'right')):
        flip = (lambda f: f) if side > 0 else (lambda f: f[:, ::-1])
        group = TESTIS if side > 0 else RIGHT_SIDE
        put = lambda part, name, group, tissue, v, f, n, uv=None: kit.put(part, name, group, tissue, place(v, side), flip(f), turned(n, side), uv, **({'second': forms.stays(v, f)} if 'coat' in tissue else {}))
        for half, (outer, inner) in skins.items():
            part, name = ('right-testis', 'Right testis') if side < 0 else ('left-testis', 'Left testis, inner half') if half < 0 else ('left-testis-cover', 'Left testis')
            put(part, name, group, 'coat', *outer[:3], outer[3] - [0, .5 * (side < 0)])
            if side > 0:                                                     # the right one stays shut: nobody sees its inside
                put(part, name, group, 'coat inside', *inner)
        put(f'{word}-epididymis', f'{word.capitalize()} epididymis', group, 'epididymis', ev, ef, en, euv)
    box, whole, gone, lobe, line = tubules(kit)
    put = lambda part, name, tissue, v, f, n, uv=None: kit.put(part, name, TESTIS, tissue, place(v), f, turned(n), uv, second=forms.stays(v, f))      # corners are known by their places in this frame
    v, f, n, uv = patterned(*lobe)
    put('seminiferous-tubules', 'Seminiferous tubules', 'tubules', v, f, n, uv)
    put('seminiferous-tubules', 'Seminiferous tubules', 'partition', *line)
    tubes, bed = net(rng)
    put('rete-testis', 'Rete testis', 'net bed', *bed)
    put('rete-testis', 'Rete testis', 'small duct', *join(tubes, ducts_out(rng)))
    v, f, n, uv = loose_lobules(box, whole, gone)
    put('tubules-loose', 'Loose lobules of the testis', 'tubules', v, f, n, uv)
    put('tubules-threads', 'Single tubules, pulled loose', 'thread', *threads(rng))
    print('epididymis', round(s[-1], 1), 'mm along,', np.ptp(g[..., 2]).round(1), 'high; around', around.min().round(1), around.max().round(1))
    return kit
