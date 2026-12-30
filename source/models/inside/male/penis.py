"""The penis at rest, as its inner bodies: two flat columns in a white sheath, the flat spongy body with the urethra behind them, and the glans.

The course, the bulb, the place of the legs and the length are those of the body map; the cross-sections are made after look.md, section 2."""
import os, sys
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import forms
from forms import Box, Kit, along, curve, halves, join, least, mesh_field, most, noise, smooth, split, trim, tube, unit
import prostate
from frame import PENIS, PROSTATE

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, f'{ROOT}/tools')
import bp3d  # noqa: E402

COLUMNS = np.array([  # y, z of the middle of the pair; how far each column's middle lies to the side; half its width and depth, sheath included
    (-65.5, 764.6, 28.0, 1.6, 1.8), (-68, 765, 27.0, 3.6, 3.6), (-74, 766.4, 22.8, 5.1, 4.8), (-82, 767.8, 17.9, 5.9, 5.2), (-90, 769.2, 13.8, 6.4, 5.4), (-98, 770.8, 10.7, 7.0, 5.5), (-106, 773, 8.6, 7.5, 5.6),
    (-118, 776.6, 7.1, 7.2, 5.6), (-132, 780, 6.1, 6.2, 5.5), (-147, 781.4, 5.6, 5.6, 5.5), (-159, 779.6, 5.5, 5.5, 5.5), (-169.5, 773.3, 5.5, 5.5, 5.5), (-178, 763, 5.5, 5.5, 5.5), (-183.6, 750, 5.4, 5.4, 5.4),
    (-185.2, 743, 5.2, 5.1, 5.1), (-186.1, 736.6, 4.9, 4.6, 4.6), (-186.3, 731.6, 4.4, 3.6, 3.6), (-186.2, 728, 3.9, 2.0, 2.0)])
SPONGE = np.array([  # y, z of the middle of the spongy body, half its width and depth
    (-74.6, 761.2, 2.2, 1.6), (-77, 761, 6.0, 3.9), (-81, 760.6, 8.7, 5.9), (-86, 760.2, 10.0, 7.0), (-92, 760.1, 10.5, 7.5), (-99, 760.6, 10.2, 7.5), (-106, 762, 9.2, 7.0), (-114, 765.0, 8.0, 5.7), (-122, 768.1, 7.1, 4.6),
    (-132, 771.4, 6.7, 3.9), (-146, 772.7, 6.5, 3.5), (-156.4, 771.1, 6.5, 3.5), (-164.6, 765.9, 6.5, 3.5), (-170.7, 757.9, 6.5, 3.6), (-174.9, 747.8, 6.7, 3.9), (-177.8, 737, 7.2, 4.3), (-180, 727, 7.4, 4.6), (-182, 720, 6.4, 4.2)])
URETHRA = np.array([  # y, z, half its width and depth from the bulb to the opening
    (-88.7, 771.4, 1.95, .85), (-90, 767.6, 2.5, 1.05), (-94.5, 764.9, 4.0, 1.5), (-101, 764.0, 4.5, 1.7), (-108, 765.0, 4.2, 1.6), (-118, 768.2, 3.3, 1.35), (-132, 772.2, 3.0, 1.25), (-146, 773.3, 3.0, 1.25), (-156.4, 771.4, 3.0, 1.25),
    (-164.6, 766.2, 3.0, 1.25), (-170.9, 758.0, 3.0, 1.25), (-175.1, 747.8, 3.0, 1.25), (-178.4, 736, 3.1, 1.4), (-181.2, 724.5, 3.3, 2.3), (-183.2, 716.5, 1.9, 3.2), (-184.7, 710.4, .6, 3.0), (-185.3, 706.5, .4, 3.0)])
JOINT = np.array([-90, 767.6])                                               # y, z where the urethra enters the bulb: its two pieces meet there, with the same outline
CUT = 101.0                                                                  # how far (mm) from the ends of the legs the columns are cut across
TOP, SIDE, BELOW, BETWEEN = 2.2, 1.2, .8, .45                                # the white sheath: HSU
GLANS = np.array([-185.7, 730.5]), np.array([15.0, 11.2, 22.0])              # a point (y, z) of its axis, which runs straight down; half its width, half its depth, and how far below that point its tip is
RIM = np.array([-6., 8.])                                                     # how far below that point its rim lies, on top and on the underside: 28 and 14 from the tip


class Way:
    """Coordinates along a curved body that lies in the middle plane: s along it, h from its middle to the front (or upper) side."""
    def __init__(self, table, step=.4):
        self.p = curve(np.stack([0 * table[:, 0], table[:, 0], table[:, 1], *table[:, 2:].T], 1), step=step)
        self.yz, self.more = self.p[:, 1:3], self.p[:, 3:]
        self.t = unit(np.gradient(self.yz, axis=0))
        self.n = np.stack([self.t[:, 1], -self.t[:, 0]], 1)                   # to the upper side while it runs forward
        self.s = np.append(0, np.cumsum(np.linalg.norm(np.diff(self.yz, axis=0), axis=1)))

    def on(self, box):
        q = np.stack(np.meshgrid(box.y, box.z, indexing='ij'), -1)
        i = cKDTree(self.yz).query(q.reshape(-1, 2), workers=forms.CORES)[1].reshape(q.shape[:2])
        d = q - self.yz[i]
        h = (d * self.n[i]).sum(-1)
        along_it = (d * self.t[i]).sum(-1)
        exact = np.clip(i + along_it / (self.s[-1] / (len(self.s) - 1)), 0, len(self.s) - 1)      # between two points of the course too: else its sides come out in steps
        beyond = np.where(i == 0, np.maximum(-along_it, 0), np.where(i == len(self.yz) - 1, np.maximum(along_it, 0), 0))
        return exact, h.astype(np.float32), beyond.astype(np.float32)

    def get(self, what, exact):
        return np.interp(exact, np.arange(len(what)), what).astype(np.float32)


def oval(x, h, a, b, beyond=0.0, power=2.3):
    """The distance from a flat rounded section, about right near its edge."""
    u, w = np.abs(x) / a, np.abs(h) / b
    k = (u ** power + w ** power) ** (1 / power) + 1e-6
    g = np.sqrt((u ** (power - 1) / a) ** 2 + (w ** (power - 1) / b) ** 2) / k ** (power - 1) + 1e-6
    d = np.maximum((k - 1) / g, -np.minimum(a, b))
    return np.where(beyond > 0, np.hypot(np.maximum(d, 0), beyond), d).astype(np.float32)


columns, sponge, tract = Way(COLUMNS), Way(SPONGE), Way(URETHRA)


def bones(box):
    small = Box(box.low, (box.x[-1], box.y[-1], box.z[-1]), .8)
    d = np.minimum(*(mesh_field(bp3d.arrays(k)[0] * 1000, bp3d.arrays(k)[1], small, 14, 1.0) for k in ('FJ3152', 'FJ3288')))
    d = small.soften(d, 1.8)
    return np.concatenate([ndimage.map_coordinates(d, ((q - small.low) / small.step).T, order=3, mode='nearest') for q in np.array_split(box.points(), 8)]).reshape(box.shape).astype(np.float32)


def pair(box):
    """Outside of the sheath and of the spongy tissue in it."""
    i, h, beyond = columns.on(box)
    cx, a, b = (columns.get(columns.more[:, k], i)[None] for k in range(3))
    x = np.abs(box.xyz[0])
    h, beyond = h[None], beyond[None]
    outer = oval(x - cx, h, a, b, beyond)
    groove = np.exp(-((x) / 1.6) ** 2) * .9 * smooth(h, 0, 4)                 # a shallow furrow on top for the vein, and a wider one below for the spongy body
    middle = oval(x, h, (cx * .9).clip(1), b * .86, beyond) + 7 * smooth(cx - a, -.4, 2.4)      # the two are one where they have met
    outer = least(outer, middle, .8) + groove
    bed = np.exp(-(x / 5.0) ** 2) * .9 * smooth(-h, 0, 4) * smooth(columns.get(columns.s, i), 52, 66)[None]
    outer = outer + bed
    s = columns.get(columns.s, i)
    grow = smooth(s, 4, 16)[None] * smooth(-s, -columns.s[-1] + 1, -columns.s[-1] + 10)[None]
    top, below = .8 + (TOP - .8) * grow, .6 + (BELOW - .6) * grow
    inner = oval(x - cx - (BETWEEN - SIDE) / 2 * smooth(-cx, -9, -7), h + (top - below) / 2, (a - (SIDE + BETWEEN * smooth(-cx, -9, -7) + SIDE * smooth(cx, 7, 9)) / 2).clip(.5), (b - (top + below) / 2).clip(.5), beyond)
    return outer.astype(np.float32), np.maximum(inner, outer + .5).astype(np.float32), i


def soft_body(box):
    """The spongy body, the glans before the tips of the columns are taken out of it, and how far each place lies behind the rim of the glans."""
    x, y, z = box.xyz
    i, h, beyond = sponge.on(box)
    a, b = (sponge.get(sponge.more[:, k], i)[None] for k in range(2))
    s = sponge.get(sponge.s, i)[None]
    body = oval(x, h[None], a, b, beyond[None], 2.15)
    bulb = smooth(-s, -44, -20)
    body = body + bulb * 1.1 * np.exp(-(x / 1.5) ** 2) * smooth(-h[None], 1, 6) - bulb * .5 * np.exp(-((np.abs(x) - 5) / 3) ** 2) * smooth(-h[None], 0, 5)      # two halves
    (cy, cz), (ga, gb, gc) = GLANS
    ahead, under = cz - z, y - cy                                             # toward the tip, and across to the underside
    across = np.clip((under + gb) / 2 / gb, 0, 1.1)
    rim = RIM[0] + np.ptp(RIM) * across ** 2.2                                # at what height the rim lies here: it runs round the columns and drops beside the spongy body
    back = (rim - ahead) / np.hypot(1, np.ptp(RIM) * 2.2 * across ** 1.2 / 2 / gb)
    k = np.sqrt((x / ga) ** 2 + (under / gb) ** 2 + (np.maximum(ahead - rim - 2.0, 0) / (gc - rim - 2.0)) ** 1.8)      # widest at the rim, and from there a dome
    k = np.broadcast_to(k, box.shape).astype(np.float32)
    dome = (k - 1) / np.sqrt(sum(g ** 2 for g in np.gradient(k, box.step))).clip(.02)
    glans = most(dome, back, 4.4)
    glans = glans + np.exp(-(x / 1.4) ** 2) * 1.7 * smooth(under, 5.0, 9.5) * smooth(back, -13, -4)      # the notch on the underside
    glans = glans - .5 * np.exp(-((np.abs(x) - 1.8) / 1.1) ** 2) * np.exp(-((y - tract.yz[-1, 0]) / 3.6) ** 4) * smooth(ahead, 13, 19)      # two low lips beside the opening
    return body.astype(np.float32), glans.astype(np.float32), np.broadcast_to(back, box.shape).astype(np.float32)


def tract_field(box, grow=0.0):
    i, h, beyond = tract.on(box)
    a, b = (tract.get(tract.more[:, k], i)[None] for k in range(2))
    return oval(box.xyz[0], h[None], a + grow, b + grow, beyond[None], 2.0)


SECTION = np.array([-11.6, -6.2, 11.6, 6.2])                                 # what the picture of the cut columns covers: across and upward, from and to


def build():
    kit = Kit()
    box = Box((-33, -196, 722), (33, -62, 790), .4)
    x, y, z = box.xyz
    outer, inner, _ = pair(box)
    bone = bones(box)
    outer = most(outer + .10 * noise(x, y, z, 5, 111), .45 - bone, 2.6)        # the legs lie against the bone
    outer = np.maximum(outer, .15 - soft_body(box)[0])
    outer = box.soften(box.distance(box.soften(outer, .9), 1.6), .5)
    inner = box.soften(np.maximum(box.soften(inner, .45), outer + .6), .35)
    print('columns with legs', round(columns.s[-1]), 'mm long; inside', round((inner < 0).sum() * .4 ** 3 / 1000, 1), 'mL')
    k = int(np.argmin(np.abs(columns.s - CUT)))
    o = np.array([0, *columns.yz[k]])
    ahead = unit(np.array([.30, *columns.t[k]]))                              # the knife, turned a little to his left, where one looks from
    e1 = unit(np.cross(ahead, [1, 0, 0]))
    e1 = e1 if e1[2] > 0 else -e1                                             # up on the cut
    e2 = unit(np.cross(e1, ahead))
    face_uv = lambda v: (np.stack([(v - o) @ e2, (v - o) @ e1], 1) - SECTION[:2]) / (SECTION[2:] - SECTION[:2])
    run = lambda v: unit(np.concatenate([np.sign(v[:, :1]) * np.interp(-v[:, 1], [66, 100, 125], [-.8, -.35, 0])[:, None], columns.t[np.argmin(((v[:, None, 1:] - columns.yz[None, ::4]) ** 2).sum(-1), 1) * 4]], 1))
    chunk = lambda g, v: np.concatenate([g(q) for q in np.array_split(v, max(1, len(v) // 20000))])
    names = (('corpora-cavernosa-front', 'Corpora cavernosa, front'), ('corpora-cavernosa', 'Corpora cavernosa'))
    shell = np.maximum(outer, -inner)
    out, within = box.surface(outer), box.surface(inner)                      # two surfaces of their own: the sheath is too thin for the grid to draw both at once
    wall = join(out, (within[0], within[1][:, ::-1], -within[2]))
    for body, field, tissue in ((wall, shell, 'sheath'), (within, inner, 'column')):
        for ((v, f, n), face), (part, name) in zip(halves(forms.without_crumbs(*body, 5), lambda q: box.at(field, q), o, e2, e1, .9), names):
            if tissue == 'sheath':                                           # its inside and the outside of the spongy tissue are never seen
                f = f[(box.at(outer, v) < .25)[f].all(1) & (box.at(outer, v) > -.25)[f].all(1)]
                used, f = np.unique(f, return_inverse=True)
                v, f, n = v[used], f.reshape(-1, 3), n[used]
                kit.put(part, name, PENIS, tissue, v, f, n, fibre=chunk(run, v))
            kit.put(part, name, PENIS, f'{tissue} cut', *face, uv=face_uv(face[0]))
    p = (np.linspace(*SECTION[[0, 2]], 233)[None, :, None] * e2 + np.linspace(*SECTION[[1, 3]], 125)[:, None, None] * e1 + o).reshape(-1, 3)      # for paint.py
    cut, entries = deep(kit, box, outer, k)
    np.savez(f'{HERE}/tmp/section.npz', at=SECTION, inner=box.at(inner, p).reshape(125, 233).astype(np.float32), arteries=face_uv(cut) * (SECTION[2:] - SECTION[:2]) + SECTION[:2])

    # ---- the spongy body with the glans, in one
    low = Box((-17, -205, 704), (17, -71, 780), .4)
    x, y, z = low.xyz
    body, glans, back = soft_body(low)
    print('bulb', round((most(body, sponge_ahead(low) - 42, .1) < 0).sum() * .4 ** 3 / 1000, 1), 'mL; glans', round((np.maximum(glans, back) < 0).sum() * .4 ** 3 / 1000, 1), 'mL with the tips of the columns')
    whole = least(body, glans, 3.4) + .10 * noise(x, y, z, 7, 112) + .05 * noise(x, y, z, 2.8, 113)
    filled = np.concatenate([box.at(outer, q) for q in np.array_split(low.points(), 6)]).reshape(low.shape)
    cleft = smooth(back, -5, 0) * smooth(body, .5, 3)
    whole = most(whole, .22 + 1.1 * cleft - filled, .3 + 1.8 * cleft)        # a hood over the tips of the columns: it lies on them, and round its rim a cleft of about 1 mm runs in
    hole = tract_field(low, .15)
    ends = np.minimum(np.hypot(y - tract.yz[-1, 0], z - tract.yz[-1, 1]) - 5.5, np.hypot(y - JOINT[0], z - JOINT[1]) - 3.0)      # the channel shows where it enters and where it opens
    hole = np.maximum(hole, ends)
    whole = most(whole, -hole, .35)
    skin = forms.without_crumbs(*low.surface(low.soften(whole, .25)), 5)
    color = lambda v: np.stack([np.clip((low.at(back, v) + 4) / 14, .01, .99), np.full(len(v), .5)], 1)      # along the picture that leads from the color of the glans to that of the spongy body
    lined, skin = split(skin, .3 - low.at(hole, skin[0]))
    for (part, name), sheet, pit in zip((('corpus-spongiosum', 'Corpus spongiosum'), ('glans', 'Glans')), split(skin, low.at(back, skin[0]) - .6), split(lined, lined[0][:, 2] - 740)):      # the border lies in the groove behind the rim
        kit.put(part, name, PENIS, 'spongy body', *sheet, uv=color(sheet[0]))
        kit.put(part, name, PENIS, 'lining', *pit)
    wall = low.surface(back - .6)
    wall = trim(*wall, -low.at(whole, wall[0]) - .2)[:3]
    kit.put('glans', 'Glans', PENIS, 'spongy body', *wall, uv=color(wall[0]))
    kit.put('corpus-spongiosum', 'Corpus spongiosum', PENIS, 'spongy body', wall[0], wall[1][:, ::-1], -wall[2], uv=color(wall[0]))

    # ---- the urethra in it: a thin wall round its channel, thicker where it comes in
    fine = Box((-6, -190, 706), (6, -86, 777), .3)
    channel = tract_field(fine)
    tip = np.concatenate([low.at(whole, q) for q in np.array_split(fine.points(), 6)]).reshape(fine.shape)
    way = unit(tract.t[np.argmin(((tract.yz - JOINT) ** 2).sum(1))])
    start = (JOINT[0] - fine.xyz[1]) * way[0] + (JOINT[1] - fine.xyz[2]) * way[1]
    thick = .5 + (prostate.THIN - .5) * smooth(start, -9, 0)
    wall = np.maximum(np.maximum(channel - thick, -channel - .02), np.where(fine.xyz[2] < 722, tip + .12, np.where(fine.xyz[1] > -100, start, -1)))      # it ends with the surface of the glans
    v, f, n = forms.without_crumbs(*fine.surface(wall), 1)
    inside, outside = split((v, f, n), .25 - fine.at(channel, v))
    kit.put('urethra-penis', 'Urethra, part in the penis', PROSTATE, 'urethra', *outside)
    kit.put('urethra-penis', 'Urethra, part in the penis', PROSTATE, 'lining', *inside)
    print('urethra in the penis', round(tract.s[-1]), 'mm')
    on_top(kit, box, outer, bone, lambda p: low.at(back, p), entries)
    return kit


def sponge_ahead(box):
    return sponge.get(sponge.s, sponge.on(box)[0])[None]


# ------------------------------------------------------------------ vessels and nerves
def deep(kit, box, outer, k):
    """The deep arteries in the middle of the columns: they enter the legs, wave a little at rest, and stand out of the cut. Gives back where the
    cut goes through them, and where they enter."""
    def line(a, b, side):
        i = np.arange(a, b)
        s = columns.s[i]
        cx = columns.more[i, 0]
        p = np.stack([side * (cx - .7 * smooth(s, 30, 60) + .45 * np.sin(s / 2.6 + side) * smooth(s, 25, 45)), columns.yz[i, 0], columns.yz[i, 1]], 1)
        lift = (-.4 + .4 * np.cos(s / 2.6 + side) * smooth(s, 25, 45))[:, None]
        p[:, 1:] += lift * columns.n[i]
        return p[::2]
    enter = int(np.argmin(np.abs(columns.s - 27)))
    rear, front, entries = [], [], []
    for side in (1, -1):
        p = line(enter, k + 19, side)
        p = curve(np.concatenate([[[side * 13.0, -86.4, 777.6], [side * 13.6, -88.2, 773.6]], p[3::3]]), step=.35)
        into = int(np.argmax(box.at(outer, p) < .05))                        # flush with the sheath: its stem goes with the artery it comes from
        entries.append(p[into])
        rear.append(vessel_end(np.concatenate([p[into:into + 1], p[into + 2::2]]), .5))
        front.append(tube(line(k + 2, len(columns.s) - 14, side), .5, 8, 'round')[:3])
    v, f, n = join(*[a for a, _ in rear])
    kit.put('deep-arteries', 'Deep arteries of the penis', PENIS, 'artery', v, f, n)
    v, f, n = join(*[b for _, b in rear])
    kit.put('deep-arteries', 'Deep arteries of the penis', PENIS, 'artery wall', v, f, n)
    v, f, n = join(*front)
    kit.put('corpora-cavernosa-front', 'Corpora cavernosa, front', PENIS, 'artery', v, f, n)
    return np.array([line(k, k + 2, side)[0] for side in (1, -1)]), entries


def vessel_end(p, r):
    """A tube whose far end is cut open: its wall, and the ring and hollow at the cut."""
    outside = tube(p, r, 12)[:3]
    t = along(p)[-1]
    u, w = forms.carried(p[-3:])
    a = np.arange(16) / 16 * 2 * np.pi
    circle = lambda c, q: c + q * (np.cos(a)[:, None] * u[-1] + np.sin(a)[:, None] * w[-1])
    rings = [circle(p[-1] + .02 * t, r), circle(p[-1] + .05 * t, r * .5), circle(p[-1] - 1.0 * t, r * .45)]
    v = np.concatenate(rings + [[p[-1] - 1.0 * t]])
    i = np.arange(16)
    j = np.roll(i, -1)
    f = np.concatenate([np.concatenate([np.stack([i + 16 * m, j + 16 * m, j + 16 * (m + 1)], 1), np.stack([i + 16 * m, j + 16 * (m + 1), i + 16 * (m + 1)], 1)]) for m in (0, 1)] + [np.stack([i + 32, j + 32, np.full(16, 48)], 1)])
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (c[:32] @ t).sum() < 0:
        f = f[:, ::-1]
    return outside, (v, f, forms.normals(v, f))


def on_top(kit, box, outer, bone, behind, entries):
    """Deep dorsal vein in the middle, an artery on each side of it, the nerves outside these and fanning out. The vein goes on under the joint of
    the pubic bones and fans out on the front of the prostate. behind: how far (mm) a point lies behind the rim of the glans; entries: where the
    deep arteries go into the legs."""
    lines = []                                                               # path, how far above the sheath, radius at each point, tissue, and the line it comes out of
    front = Box((-22, -106, 786), (22, -78, 814), .5)
    gland = prostate.outside(front)

    def down(p, off):
        """One step toward a place `off` mm above the sheath, or above the prostate, and clear of the bone."""
        s = np.arange(len(p)) * .9
        d, g = box.at(outer, p), box.slope(outer, p)
        on_it = (p[:, 1] < -112) | (d < off)
        p = p + (np.clip(off - d, -.4, .4) * on_it * smooth(np.minimum(s, 99), 0, 5))[:, None] * g
        d, g = front.at(gland, p), front.slope(gland, p)
        p = p + (np.clip(off - d, -.4, .4) * (p[:, 2] > 787) * ((p[:, 2] > 793) | (d < off)))[:, None] * g
        b = box.at(bone, p)
        p = p + np.maximum(off + .3 - b, 0)[:, None] * box.slope(bone, p)
        p[1:-1] += .15 * (p[:-2] + p[2:] - 2 * p[1:-1])
        if len(lines) < 1 or p.shape == lines[0][0].shape:                   # the great vein keeps to the furrow in the middle
            p[:, 0] *= .8
        return p

    def lay(points, off, radius, tissue, sway, seed, out_of=-1):
        p = curve(np.asarray(points, float), step=.9)
        s = np.arange(len(p)) * .9
        r = np.interp(np.arange(len(p)), *radius(len(p) - 1))
        off = np.minimum(off, r + .1)
        p[:, 0] += sway * noise(s, 0 * s, 0 * s, 11, seed) * smooth(s, 0, 8) * smooth(-s, -s[-1], -s[-1] + 8)
        for _ in range(40):
            p = down(p, off)
        lines.append([p, off, r, tissue, out_of])
        return p, len(lines) - 1
    near = lambda s: int(np.argmin(np.abs(columns.s - s)))
    top = lambda s, x, up=6.5: np.array([x, *(columns.yz[near(s)] + up * columns.n[near(s)])])
    last = columns.s[-1]
    vein, _ = lay([(0, -95.5, 796.5), (0, -97.2, 791), (0, -101, 786.2), (0, -105, 782.4), *(top(s, 0) for s in (48, 56, 70, 85, 100, 115, 130, last - 11, last - 1))], 1.05, lambda n: ([0, 12, n - 20, n - 5], [.95, 1.0, .85, .45]), 'vein', .5, 121)
    trunks = []
    for side in (1, -1):
        for ends in ([(3.6, -94.8, 799.4), (8.4, -93, 801.6), (13, -89.4, 802.6), (16.4, -85, 802.4)], [(4.4, -94, 796.4), (9.2, -91.4, 795), (13.2, -87.4, 793.6)]):      # on the prostate it parts into a net of its own: two branches to each side stand for it
            lay([vein[2], vein[0], *(np.array(q) * [side, 1, 1] for q in ends)], .8, lambda n: ([0, n], [.75, .3]), 'vein', .4, 151 + side + len(ends), 0)
        for a in (.8, 2.4):                                                  # the vein begins in a few small ones that come out of the glans
            lay([vein[-12 - int(8 * a)], top(last - 11, side * (.8 + .6 * a)), top(last - 1, side * (.9 + 1.0 * a))], .45, lambda n: ([0, n], [.45, .3]), 'vein', .2, 122 + int(a * 10), 0)
        # beside the root artery and nerve run along the bone above the sheet in the pubic arch, and pass through it near its tip
        trunks.append(len(lines))
        lay([(side * 26.4, -66.5, 774.2), (side * 21.0, -74, 777.2), (side * 15.4, -82, 778.6), (side * 10.6, -89, 780.0), (side * 7.0, -96, 781.0), (side * 4.4, -103, 781.4), *(top(s, side * x) for s, x in ((50, 3.3), (58, 2.8), (70, 2.7), (85, 2.7), (100, 2.8), (115, 3.0), (130, 3.6), (last - 9.5, 4.8), (last - 1, 5.0)))],
            .72, lambda n: ([0, n], [.72, .5]), 'artery', .55, 130 + side)
        # one nerve comes along the leg; at the root it fans out into six strands
        trunk, k = lay([(side * 29.2, -68.5, 773.4), (side * 24.2, -75.8, 777.6), (side * 18.8, -83.6, 779.4), (side * 14.0, -90, 780.6), (side * 10.2, -96, 781.4), (side * 7.3, -103, 781.6), top(50, side * 7.2)], 1.0, lambda n: ([0, n - 9, n], [1.0, .95, .5]), 'nerve', .3, 139 + side)
        for m in range(6):                                                   # two of them run on into the glans, the others end along the shaft, where they would enter its skin
            wide = 1.35 * m
            ends = [top(last - 10.5, side * (6.2 + 1.2 * m), 4.6 - m), top(last - 1, side * (6.4 + 1.1 * m), 3.5 - m)] if m < 2 else [top(last - (0, 0, 13, 29, 18, 37)[m], side * (5.4 + .8 * wide), 5 - 1.1 * m)]
            lay([trunk[-6], trunk[-1], top(57, side * (5.7 + .5 * m)), top(68, side * (4.9 + .85 * m)), top(80, side * (4.8 + .72 * wide), 5.5 - .5 * m),
                 top(98, side * (4.9 + 1.0 * wide), 5.2 - 1.0 * m), top(116, side * (5.0 + 1.05 * wide), 5.2 - 1.25 * m), *ends], .48, lambda n: ([0, 40, n], [.42, .36, .22 if m < 2 else .14]), 'nerve', .7, 140 + m + 10 * side, k)
    size = [len(l[0]) for l in lines]
    who, at = np.repeat(np.arange(len(lines)), size), np.concatenate([np.arange(n) for n in size])
    mother, r = np.array([l[4] for l in lines])[who], np.concatenate([l[2] for l in lines])
    for _ in range(40):                                                      # none may run through another
        p = np.concatenate([l[0] for l in lines])
        i, j = cKDTree(p).query_pairs(2 * r.max() + .15, output_type='ndarray').T
        start = np.minimum(at[i], at[j]) < 12
        ok = (who[i] != who[j]) & ~(start & ((mother[i] == who[j]) | (mother[j] == who[i]) | ((mother[i] == mother[j]) & (mother[i] >= 0))))
        i, j = i[ok], j[ok]
        d = p[i] - p[j]
        far = np.linalg.norm(d, axis=1).clip(1e-6)
        more = np.maximum(r[i] + r[j] + .15 - far, 0)
        push, count = np.zeros_like(p), np.full(len(p), 1e-9)
        for k, sign in ((i, .5), (j, -.5)):
            np.add.at(push, k, sign * d / far[:, None] * more[:, None])
            np.add.at(count, k, more > 0)
        push = np.split(push / count.clip(1)[:, None], np.cumsum(size)[:-1])
        for l, q in zip(lines, push):
            l[0] = down(l[0] + ndimage.gaussian_filter1d(q, 2, axis=0, mode='nearest') * 1.6, l[1])
    gap = far - r[i] - r[j]
    for l in lines:                                                          # those that reach the glans end a little inside it
        deep_in = np.flatnonzero(behind(l[0]) < -3.4)
        if len(deep_in):
            l[0], l[2] = l[0][:deep_in[0] + 1], l[2][:deep_in[0] + 1]
    print('vessels and nerves on the penis: least gap', round(float(gap.min()), 2), 'mm;', sorted({(int(who[a]), int(who[b]), int(at[a]), int(at[b]), round(float(g), 2)) for a, b, g in zip(i, j, gap) if g < -.1}, key=lambda q: q[-1])[:6])
    stems = []
    for m, e in zip(trunks, entries):                                        # from each artery beside the root a stem goes down into the leg
        p = lines[m][0]
        stems.append(curve([p[np.argmin(np.linalg.norm(p - e - [0, 2, 4], axis=1))], e + [0, .5, 1.8], e], step=.5))
    np.savez(f'{HERE}/tmp/lines.npz', *(np.concatenate([p, radius[:, None]], 1) for p, _, radius, _, _ in lines), *(np.pad(p, ((0, 0), (0, 1)), constant_values=.5) for p in stems))      # for the neighbors, which leave room for them
    made = {'vein': [], 'artery': [], 'nerve': []}
    for p, _, radius, tissue, out_of in lines:
        made[tissue].append(tube(p[::-1], radius[::-1], 12, 'open')[:3] if out_of < 0 and p is not lines[0][0] else tube(p, radius, 7 if out_of >= 0 else 12, 'round')[:3])
    made['artery'] += [tube(p, .5, 8)[:3] for p in stems]
    for tissue in ('vein', 'artery'):
        kit.put('penile-vessels', 'Vessels of the penis', PENIS, tissue, *join(*made[tissue]))
    kit.put('penile-nerves', 'Dorsal nerves of the penis', PENIS, 'nerve', *join(*made['nerve']))
