"""The well-known muscles that BodyParts3D lacks, modelled from published attachments onto this body.

    tools/blender-run.sh -P models/body/muscles/build.py [-- <group> <group> ...]

With names it builds only those groups, takes the other parts from the last run (tmp/cache) and writes tmp/try.glb instead
of muscles.glb. How each muscle is made: fibres are laid from the origin to the insertion on this body's own bones, a
sheet is stretched through them on a fine grid, lifted off what lies beneath, given its thickness, closed, and thinned.
Sources for every course and size: parts.json, sources.json.
"""
import glob
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import *  # noqa: E402,F403

HERE = os.path.dirname(os.path.abspath(__file__))
ONLY = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
t0 = time.time()
say = lambda *a: print(f'MUSCLES {time.time() - t0:5.1f} s', *a, flush=True)
PARTS = {}  # id -> what sheet() returns, in mm and in the real frame, with the fibres it was laid out on
BODY = {s: Body(s) for s in ('left', 'right')}
ALL_BONES = r' rib$|vertebra$|^sacrum|hip bone$|costal cartilage$|scapula$|humerus$|sternum|xiphoid|mandible|temporal bone|zygomatic bone|maxilla|frontal bone|parietal bone|occipital bone|sphenoid|palatine bone|nasal bone|alar cartilage'
BONES = r'rib$|vertebra$|^sacrum|hip bone$|costal cartilage$|scapula$|sternum|xiphoid'
SPINE_MUSCLES = r'iliocost|longiss|spinalis|multifid|semispinalis thor|serratus posterior|interspin'


def store(pid, part):
    PARTS[pid] = part
    side, _, name = pid.partition('-') if pid.startswith(('left-', 'right-')) else (None, '', pid)
    for s, b in BODY.items():
        b.add(name if side in (None, s) else f'other-{name}', part['v'], part['f'])


def keep(name, side, made, p, over=None, fibres=True):
    """Free a sheet from the bones, let none that it lies `over` show through it, and store it back in the real frame."""
    pid, b = f'{side}-{name}' if side else name, BODY[side or 'left']
    v, f, c, pair, at = made
    bones = b.tree(ALL_BONES)
    for k in range(6):
        v = free(v, f, pair, bones, .35 + .1 * k)
        v = cover(v, f, pair, b.tree(over), len(at)) if over else v
        v = np.float32(v / 1000).astype(float) * 1000  # rounded as the file will hold them
        if not len(crossings(v, f)):
            break
        away = point_normals(v, f)  # part the two faces where they cut through each other
        away[:len(at)] = 0
        v = settle(v, f, away)
    cut = crossings(v, f)
    turn = np.array([-1, 1, 1]) if side == 'right' else 1
    store(pid, {'v': v * turn, 'f': f[:, ::-1] if side == 'right' else f, 'c': c, 'at': at, 'grid': p * turn if fibres else np.zeros((0, 0, 3))})
    np.savez(f'{HERE}/tmp/cache/{pid}.npz', **PARTS[pid])
    say(f'{pid}: {len(f)} triangles, {signed_volume(PARTS[pid]["v"], PARTS[pid]["f"]) / 1000:.1f} cm3' + (f', {len(cut)} CROSSINGS' if len(cut) else ''))


def streaks(nu, seed, low, high, k=9):
    """How far a tendon runs out on each fibre: tongues of uneven length and width."""
    rng = np.random.default_rng(seed)
    at = np.concatenate([[0], np.cumsum(rng.uniform(.5, 1.5, k))])
    y = np.where(np.arange(k + 1) % 2 == seed % 2, rng.uniform(.55, 1, k + 1), rng.uniform(0, .4, k + 1))
    return (low + (high - low) * cubic(at / at[-1], y, np.linspace(0, 1, nu)).clip(-.1, 1.1))[:, None]


def skin_room(b, p, n, least=1.0, far=40):
    """Free distance above a grid up to `least` mm under the outer surface of the skin."""
    return far - cast(b.tree('^skin$'), p + n * far, -n, far) - least


SPREAD = lambda k, ease=.35: (lambda q: q + ease * (.5 - .5 * np.cos(np.pi * q) - q))(np.linspace(0, 1, k))  # a little closer at both ends


# --------------------------------------------------------------------------------------------- thoracolumbar fascia
# The outline of its posterior layer, as half-widths in mm at heights in mm: a point at the spine of T12, then, hidden under
# latissimus, out to the side edge of the erector spinae (the lateral raphe) from the twelfth rib down to the iliac crest,
# the back of the crest, and a point over the lower sacrum.
FASCIA = np.array([(836, 9), (848, 22), (864, 32), (888, 40), (910, 49), (930, 67), (948, 79), (960, 79), (975, 77), (990, 74), (1005, 72), (1018, 70), (1030, 64), (1040, 54), (1050, 40), (1062, 22), (1074, 5)], float)
# The line on it where the flesh of latissimus begins.
FLESHY = np.array([(940, 75), (948, 74), (961, 71), (974, 66), (990, 58), (1006, 47.5), (1022, 35.5), (1040, 22), (1058, 9.5), (1070, 1.5)], float)
half_of = lambda table, z: cubic(table[:, 0], table[:, 1], np.ravel(z)).reshape(np.shape(z))


def spine_line(b):
    """A line down the tips of the spinous processes and the crest of the sacrum: a function height -> y."""
    tips = []
    for name in ('sixth thoracic', 'seventh thoracic', 'eighth thoracic', 'ninth thoracic', 'tenth thoracic', 'eleventh thoracic', 'twelfth thoracic', 'first lumbar', 'second lumbar', 'third lumbar', 'fourth lumbar', 'fifth lumbar'):
        v, _ = b.arrays(f'^{name} vertebra$')
        tips.append(v[v[:, 1].argmax(), 2:0:-1])
    v, _ = b.arrays('^sacrum')
    v = v[abs(v[:, 0]) < 4]
    tips += [(z, v[abs(v[:, 2] - z) < 5, 1].max()) for z in (906, 890, 874, 858, 842, 826)]
    z, y = np.array(tips)[::-1].T
    return lambda q: cubic(z, y, np.ravel(q)).reshape(np.shape(q))


def round_trunk(shell, x, z):
    """The angle on the back of a shell at x mm from the midline."""
    a = np.full(np.broadcast_shapes(np.shape(x), np.shape(z)), 180.0)
    for _ in range(40):
        a = .5 * a + .5 * (180 - np.degrees(np.arcsin(np.clip(x / shell(a, z), -.98, .98))))
    return a


def fascia():
    b = BODY['left']
    shell = Shell(b.tree(BONES, SPINE_MUSCLES), (90, 270), (810, 1120), smooth=(1.0, 1.4), taut=5, least=52)
    z = np.linspace(1074, 836, 97)
    half = half_of(FASCIA, z)
    near = np.array([0, .8, 1.7, 2.7, 4, 6, 8.5, 11.5, 15])  # columns close to the midline, in mm
    x = np.zeros((65, len(z)))
    for j, h in enumerate(half):
        side = near * min(1, h / 45)
        side = np.concatenate([side, side[-1] + (h - side[-1]) * np.linspace(0, 1, 25)[1:]])
        x[32:, j], x[:33, j] = side, -side[::-1]
    p = shell.at(round_trunk(shell, x, z[None]), z[None], .5)
    # Between the two columns of muscle it is stretched across, leaving a shallow furrow over the spines.
    beside = [np.array([np.interp(q * min(15, .9 * h), x[:, j], p[:, j, 1]) for j, h in enumerate(half)]) for q in (-1, 1)]
    share = (x / np.minimum(15, .9 * half)).clip(-1, 1)
    bridge = beside[0] * (1 - share) / 2 + beside[1] * (1 + share) / 2 - 1.8 * np.exp(-.5 * (x / 4.5) ** 2) * (1 - share ** 2)
    p[..., 1] = np.where(abs(share) < 1, np.maximum(p[..., 1], blur(bridge, 0, 2)), p[..., 1])
    n = facing(p)
    n = smooth(n * np.sign(n[32, 48, 1]), p, 3)
    p = seat(p, n, b.tree(BONES, SPINE_MUSCLES), .3, 6, 4)
    t = .8 * edge(p, 7, 7) * np.minimum(step(run(p)[0], -4, 8), step(run(p)[1], -4, 8))
    keel = (p[..., 1] - spine_line(b)(p[..., 2]) + .3).clip(0, 14)  # in the midline it reaches down to the tips of the spines
    deep = t + np.maximum(keel - t, 0) * np.exp(-.5 * (x / 1.1) ** 4)
    ridge = np.zeros(t.shape, bool)
    ridge[32, 2:-2:4] = True  # points along that keel, which thinning must not break up
    keep('thoracolumbar-fascia', None, sheet(p, n, t.clip(.08), deep.clip(.08), np.ones(t.shape), 640, pin=ridge, ease=0), p, f'{BONES}|{SPINE_MUSCLES}')


# ------------------------------------------------------------------------------------------------- latissimus dorsi
def crest(b):
    """The top of the iliac crest at each angle round the trunk, as a function: angle -> height."""
    v, _ = b.arrays(r'left hip bone$')
    a, z = angle(v), v[:, 2]
    aa = np.arange(66, 154, 2.0)
    top = np.array([z[abs(a - q) < 2].max() for q in aa])
    return lambda q: np.interp(q, aa, np.convolve(np.pad(top, 1, 'edge'), [.25, .5, .25], 'valid'))


def latissimus(side):
    b = BODY[side]
    wall = (BONES, SPINE_MUSCLES, 'serratus anterior', 'external oblique', 'own:thoracolumbar-fascia')
    trunk = Shell(b.tree(*wall), (70, 200), (900, 1260), smooth=(1.4, 1.8), taut=12, least=52)
    top, m = crest(b), 14
    share = np.linspace(0, 1, m)
    sweep = lambda *rows: cubic(np.linspace(0, 1, len(rows)), np.array(rows, float), share)
    on_fascia = lambda z: (float(round_trunk(trunk, half_of(FLESHY, z), z)), z)
    # Origins: spines of T7 to T12, a line on the fascia, then the outer lip of the iliac crest.
    origin = [(178.6, 1187), (178.6, 1163), (178.6, 1137), (178.6, 1110), (178.6, 1086), *[on_fascia(z) for z in (1062, 1040, 1020, 1001, 983, 967, 953)], (127.5, top(127.5) - 2.5), (123.5, top(123.5) - 3)]
    fan = sweep((113, 1214), (109, 1206), (105, 1203), (101, 1203), (97.5, 1204))  # where the muscle leaves the chest wall
    # The upper border rides over the lower angle of the scapula and the lower edge of teres major.
    q = np.linspace(0, 1, 9)
    over = cubic(np.array([0, .2, .42, .66, .84, 1]), np.array([0, 5.5, 11, 12.5, 9, 0.0]), q)
    # Past the chest wall, across the sheet from its upper to its lateral border: gathered under the lower border of
    # teres major, turned over in front of it, and into the floor of the groove, the lateral border ending highest.
    gather = sweep((148, -52, 1222), (146, -63, 1225), (145, -75, 1223))
    turn = sweep((157.5, -65.5, 1237), (152, -68.8, 1247), (146.5, -69.5, 1255))
    flat = sweep((166, -77, 1244), (163.5, -78, 1260), (160.5, -77.6, 1274), (157, -76.5, 1285))
    end = sweep((169.5, -82.5, 1247), (174, -86, 1257), (174.6, -87.2, 1271), (173.4, -88.2, 1285), (167.8, -87.8, 1294.5))
    rows = []
    for k in range(m):
        a, z = origin[k][0] + q * (fan[k][0] - origin[k][0]), origin[k][1] + q * (fan[k][1] - origin[k][1])
        rows.append(np.concatenate([trunk.at(a, z + over * (1 - share[k]) ** 2.5, .6 + 1.2 * q + 5 * step(q, .5, 1) * (1 - share[k]) ** 2), [gather[k], turn[k], flat[k], end[k]]]))
    p = net(rows, np.linspace(0, 1, 105), SPREAD(161), .3)
    out = lambda g: facing(g) * np.sign(facing(g)[50, 40, 1])
    s, e = run(p)
    tail = 1 - step(e, 70, 95)
    p = seat(p, out(p), b.tree(*wall, 'rhomboid major|teres major|infraspinatus'), .5, 14, 5, step(s, 0, 9) * (1 - tail))
    p = seat(p, out(p), b.tree('left teres major', 'left humerus$'), .8, 7, 4, tail * step(e, 0, 12))
    # The ends: at the spines, out of the fascia, on the crest; and on the bone of the arm.
    first, n = p[:, 0].copy(), out(p)
    high, low = step(first[:, 2], 1058, 1072), 1 - step(first[:, 2], 950, 962)
    down, _ = nearest(b.tree('own:thoracolumbar-fascia', 'left hip bone$'), first)
    down = down - n[:, 0] * (1.1 - .9 * low)[:, None]
    tip = np.stack([np.full(len(first), 1.2), spine_line(b)(first[:, 2]) + .3, first[:, 2]], 1)
    first = down + (tip - down) * high[:, None]
    p = p + smooth((first - p[:, 0])[:, None], p[:, :2], 4) * (1 - step(s, 0, 8))[..., None]
    q, _ = nearest(b.tree('left humerus$'), p[:, -1])
    p = p + smooth((q + .12 * n[:, -1] - p[:, -1])[:, None], p[:, -2:], 3) * (1 - step(e, 0, 14))[..., None]
    n = smooth(out(p), p, 2)
    u = np.linspace(0, 1, 105)[:, None]
    belly = np.interp(e, [0, 12, 30, 52, 78, 110, 170, 260, 400], [2.4, 3.8, 4.4, 8.0, 13.0, 13.0, 10.5, 8.2, 7.0])
    belly *= .5 + .5 * step(u, 0, .28)
    t = belly * np.interp(s, [0, 5, 14, 34, 70], [.03, .1, .3, .66, 1]) * edge(p, 16, 11) * np.interp(e, [0, 5], [.05, 1])
    cover = b.tree('trapezius', 'part of left pectoralis|biceps brachii|coracobrachialis|triceps|axillary artery|brachial artery', '^skin$')
    t = under(t, np.maximum(room(p, n, cover) - .5, .2), p, 5).clip(.05)
    wave = cubic(np.linspace(0, 1, 12), np.random.default_rng(5).uniform(-1, 1, 12), u[:, 0])[:, None]
    wide = np.interp(u, [0, .3, .45, .8, 1], [16, 20, 12, 10, 14]) + 2.5 * wave
    tendon = np.maximum(1 - step(s, .25 * wide, 1.3 * wide), 1 - step(e, 36 + 5 * wave, 66 + 9 * wave))
    keep('latissimus-dorsi', side, sheet(p, n, t + relief(p, t, 11, 13, .09, .2) * (1 - .8 * tendon), .05, tendon, 1160, 590, tint=6, weave=(11, 13, 4)), p, BONES)


# ------------------------------------------------------------------------------------- the wall of the belly
semilunar = lambda z: half_of(SEMILUNAR, z)
# Where the flesh of the external oblique gives way to its aponeurosis, as x at heights: from the ninth costal cartilage to
# the front end of the iliac crest.
FLESH = np.array([(800, 175), (880, 150), (900, 130), (925, 119), (960, 109), (1000, 101), (1050, 93), (1100, 86), (1140, 83), (1215, 80)], float)
# The inguinal ligament, its free lower border, from the pubic tubercle to the front end of the crest: angles seen from the
# upright axis x = 0, y = -55, and heights.
MIDDLE = -55.0
LIGAMENT = np.array([(18.5, 806), (22, 808.5), (26, 812.8), (30, 818), (34, 825), (38, 834.5), (42, 846), (46, 859), (50, 871.5), (54, 884.5), (57.5, 897)], float)
PECTORAL = 'abdominal part of left pectoralis major'


def external_oblique(side):
    """The body's own shape, read off its outer face as a height field, and cut along the linea semilunaris. Its slips and
    bundles stay; its lower border is trimmed to the outer lip of the crest and to an even inguinal ligament; its wall gets a
    published thickness, as far as that leaves room for the two muscles inside it."""
    b, far = BODY[side], 230.0
    a, z = np.arange(14, 112, .75), np.arange(800, 1216, 1.6)
    aa, zz = np.meshgrid(a, z, indexing='ij')

    def seen(*pattern):
        d, c = out_dir(aa), np.stack([0 * aa, 0 * aa + MIDDLE, zz], -1)
        return far - cast(b.tree(*pattern), c + d * far, -d, far)
    top = np.array([z[(np.isfinite(q)) & (z > 880)].max(initial=880) for q in seen('left hip bone$')])
    border = blur(np.where(a < 57.5, np.interp(a, *LIGAMENT.T), top - 4)[:, None], 2, 0)[:, 0]
    # The columns of the grid run along the line where flesh gives way to aponeurosis, so that this shows as one smooth line.
    across = fill(seen('left external oblique')) * np.sin(np.radians(aa))
    line = np.array([np.interp(w, across[a < 75, j], a[a < 75]) for j, w in enumerate(np.interp(z, *FLESH.T))])
    line = blur(np.where(z < 905, line[(z > 905).argmax()], line)[:, None], 4, 0)[:, 0]
    aa = aa + (line - 40)[None] * np.interp(a, [14, 40, 112], [0, 1, 0])[:, None]
    d, c = out_dir(aa), np.stack([0 * aa, 0 * aa + MIDDLE, zz], -1)
    own, bone, rib, chest = seen('left external oblique'), seen('left hip bone$'), seen(' rib$|costal cartilage$'), seen(PECTORAL)
    r = fill(own)
    pad = np.pad(r, 1, 'edge')
    r = np.median([pad[1 + i:len(pad) - 1 + i, 1 + j:pad.shape[1] - 1 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)  # pinholes between its bundles
    x = r * np.sin(np.radians(aa))
    cut = x - semilunar(zz) + 3 + 31 * step(zz, 1080, 1124)  # it laps over the rectus, and above over the lowest slip of pectoralis, which springs from it
    low, slope = (np.interp(aa, a, q) for q in (border, np.gradient(border, a)))
    shape = np.where((aa < 58) & (zz < low + 14), 1.0, np.isfinite(own))  # below the source's own ragged border it is carried on
    g = np.minimum.reduce([6.5 * (blur(shape, 1.5, 1.4) - .5), cut, (zz - low) / np.hypot(1, slope / np.radians(r))])
    # The surface: smoother beside the cut, where the source is stitched together; its bundles a little deeper; clear of
    # ribs, crest and the lowest slip of pectoralis; and under the skin.
    fine, seam = blur(r, .7, .6), 1 - step(cut, 4, 18)
    bundle = (fine - blur(fine, 4, 3.5)).clip(-1.2, 1.2)
    flesh = x - np.interp(zz, *FLESH.T)
    seam = np.maximum(seam, 1 - step(flesh, -12, 6))  # the aponeurosis is a smooth sheet
    r = fine + (blur(r, 4, 3.5) - fine) * seam + .7 * bundle * (1 - seam)
    for wall, gap in ((rib, .9), (bone, .6), (np.where((zz < 1147) & (x < 100), chest, np.nan), .25)):
        r = r + above(np.nan_to_num(np.maximum(wall + gap - r, 0) * (wall > r - 12)), 1.5, 1.4, 8)
    r = r - above(np.nan_to_num(np.maximum(r - seen('^skin$') + 1.2, 0)), 1.5, 1.4, 8)
    p = c + d * r[..., None]
    knob, _ = nearest(b.tree('left hip bone$'), np.array([27.5, -138, 805.5]))  # the pubic tubercle
    corner = p[np.unravel_index((np.hypot((aa - 18.5) * 1.6, zz - 806)).argmin(), aa.shape)]
    off = np.linalg.norm(p - corner, axis=-1)
    p = p + (knob + [0, -.3, .2] - corner) * (1 - step(off, 2, 36))[..., None]
    p = p + (blur(p, 3, 2.5) - p) * (1 - step(off, 8, 30))[..., None]
    n = facing(p)
    n = smooth(n * np.sign(np.einsum('ijk,ijk->ij', n, d).mean()), p, 3)
    in_flesh = flesh + 90 * step(p[..., 1], -135, -95)  # mm past the line; all of the flank is flesh
    m, wide = rim(p, g), 2 + 5 * step(aa, 52, 60)
    t = (1.3 + 4.7 * step(in_flesh, -14, 20)) * np.sqrt(1 - (1 - np.clip(m / wide, 0, 1)) ** 2) * (.45 + .55 * step(cut, 0, 11))
    t = t + .9 * np.exp(-((zz - low) / 5) ** 2) * (1 - step(aa, 50, 57))  # the border itself is a cord
    deep = t + np.einsum('ijk,ijk->ij', p - smooth(p, p, 5), n)  # its inner face is even
    deep = under(deep, room(p, -n, b.tree(' rib$|costal cartilage$', 'left hip bone$', PECTORAL), 30) - .1, p, 2.5).clip(.06)
    deep = under(deep, np.maximum(room(p, -n, b.tree(ORGANS), 60) - 4.5, 2.4), p, 6)  # thinner where the colon lies against the wall
    tendon = 1 - step(in_flesh + 1.5 * bundle, -9, 9)
    keep('external-oblique', side, sheet(p, n, .05, deep, tendon, 3400, 1700, mask=g, tint=8), p, ' rib$|costal cartilage$|hip bone$', fibres=False)


# The top of the rectus as heights at distances from the midline: slips to cartilages 7, 6 and 5, with notches between them.
SLIPS = np.array([(4, 1154), (8, 1155.5), (14, 1156), (20, 1156), (26, 1155), (30, 1150), (33.5, 1140), (37, 1151), (41, 1161), (46, 1163.5), (50.5, 1159), (54, 1146), (57.5, 1162), (62, 1176), (67, 1178), (71, 1173), (75, 1158), (79, 1138), (83, 1126)], float)


def rectus(side):
    """Rebuilt behind the body's own sculpted front: its bellies and furrows stay, the slanting grain of the sheath goes."""
    b = BODY[side]
    x, z = np.arange(0, 96, 1.0), np.arange(800, 1190, 1.5)
    xx, zz = np.meshgrid(x, z, indexing='ij')
    ahead, start = np.array([0, 1.0, 0]), np.stack([xx, 0 * xx - 260, zz], -1)
    seen = lambda *pattern: cast(b.tree(*pattern), start, ahead, 100) - 260
    front = blur(fill(seen('left external oblique')), 1.5, 1.2)
    # The furrows of its tendinous bands: where the sculpted front lies deepest, as a smooth line across the muscle.
    dent, furrows = front - blur(front, 0, 12), []
    for c in (971, 1031, 1093):
        near, across = abs(z - c) < 16, (x > 8) & (x < 72)
        at, deep = z[near][dent[across][:, near].argmax(1)], dent[across][:, near].max(1)
        furrows.append(np.polynomial.Polynomial.fit(x[across], at, 2, w=(deep - .5).clip(1e-3)))
    cage = seen(r'costal cartilage$|xiphoid|sternum|rib$')
    chest = seen(PECTORAL, 'sternocostal part of left pectoralis major')
    behind = chest.copy()
    for _ in range(3):  # through to the back of pectoralis
        more = cast(b.tree(PECTORAL, 'sternocostal part of left pectoralis major'), np.stack([xx, np.nan_to_num(behind, nan=0) + .05, zz], -1), ahead, 25)
        behind = np.where(np.isfinite(more), behind + .05 + more, behind)
    lap = 31 * step(zz, 1080, 1124)
    front = front + (2.2 + 1.2 * (1 - step(zz, 840, 870))) * step(xx - semilunar(zz) + lap, -13, -1)  # its side border rounds back under the external oblique
    deeper = lambda limit, on=True: above(np.nan_to_num(np.maximum(limit - front, 0) * on), 2.5, 2, 10)
    front = front + deeper(behind + .2, (xx > 44) & (zz > 1100))
    front = front + deeper(seen('^skin$') + 1.0 + 1.1 * step(zz, 1118, 1140))
    front = front - above(np.nan_to_num(np.maximum(front - cage + 1.0, 0)), 2.5, 2, 10)
    face = Field(x, z, front)
    # Its inner border lies against the side of the linea alba, as wide as that is in this body.
    zs, ys = np.arange(800, 1176, 5.0), np.arange(-212, -118, 2.0)
    side_of = np.array([np.nanmax(np.append(40 - cast(b.tree('linea alba'), np.stack([0 * ys + 40, ys, 0 * ys + q], -1), np.array([-1.0, 0, 0]), 39.9), 2.6)) for q in zs])
    side_of = blur(side_of[:, None], 1.5, 0)[:, 0] - .3
    levels, off = (971, 1031, 1093), np.array([-7.5, -3.6, 0, 3.6, 7.5])  # rows at fixed distances from the middle of every band
    v = np.concatenate([np.linspace(a, b, max(2, round((b - a) / 1.8)) + 1)[:-1] for a, b in zip(*(lambda q: (q[:-1], q[1:]))([805.8, *np.add.outer(levels, off).ravel(), 1180]))] + [[1180]])
    inner, outer = np.interp(v, zs, side_of), np.minimum(semilunar(v) - .5, 80)
    u = np.concatenate([np.array([0, .35, .8, 1.5, 2.6, 4]) / 70, np.linspace(6, 70, 60) / 70])
    inner = inner + 2.4 * (1 - step(v, 806, 824))
    px = inner + (outer - inner) * u[:, None]
    # Its rows follow the furrows, which wander a little, so that the bands come out as clean lines.
    rng = np.random.default_rng(23)
    wander = [f(px) - c + 1.3 * cubic(np.linspace(0, 82, 9), rng.uniform(-1, 1, 9), px.ravel()).reshape(px.shape) for f, c in zip(furrows, levels)]
    lift = [np.interp(v, *q) for q in (([860, 971, 1031], [0, 1, 0]), ([971, 1031, 1093], [0, 1, 0]), ([1031, 1093, 1142], [0, 1, 0]))]
    pz = v + sum(w * q for w, q in zip(wander, lift))
    p = np.stack([px, face(px, pz), pz], -1)
    foot, _ = nearest(b.tree('left hip bone$'), np.stack([px[:, 0], 0 * u - 138, 0 * u + 806], -1))  # the front of the pubic crest
    foot = blur(foot, 3, 0) + [0, -.9, .6]
    p[..., 1] += (foot[:, 1] - p[:, 0, 1])[:, None] * (1 - step(pz, 806, 834))
    p[..., 2] += (foot[:, 2] - pz[:, 0])[:, None] * (1 - step(pz, 806, 816))
    g = np.interp(px, SLIPS[:, 0], SLIPS[:, 1]) - pz
    m = rim(p, g) + 99 * (pz < 1100)
    t = np.interp(pz, [806, 812, 825, 860, 960, 1095, 1135, 1180], [1.7, 4, 7, 9, 10.3, 10, 7.5, 5]) * edge(p, 3.5, 13) * np.interp(m, [0, 3, 15], [.06, .3, 1])
    wall = b.tree(r'costal cartilage$|xiphoid|sternum|rib$')
    gap = cast(wall, p, ahead, 20)
    t = under(t, np.nan_to_num(gap, nan=99) - .3, p, 2.5).clip(.12)
    p[..., 1] += above(np.nan_to_num((gap - t - .25).clip(0) * (1 - step(m, 1, 14))), 2, 1.5, 4)  # the tips lie down on the cartilages
    n = facing(p)
    n = smooth(n * -np.sign(n[30, 100, 1]), p, 2)
    band = np.max([np.interp(abs(v - c), [0, 3.6, 7.5], [1, .45, 0]) * (1 - fade * step(px, 50, 66)) for c, fade in zip(levels, (0, 0, .85))], 0)
    pin = (abs(np.subtract.outer(np.add.outer(levels, off).ravel(), v)).min(0) < .01) & (np.isin(np.arange(len(u)) % 5, 0) | (np.arange(len(u)) == len(u) - 1))[:, None]
    s = run(p)[0]
    ends = np.maximum(1 - step(s, 12, 40), 1 - step(m, 1, 11))
    lines = relief(p, t, 21, 9, .07) * (1 - .8 * np.maximum(band, ends)) - .5 * band * edge(p, 5, 8)
    p = p + n * lines[..., None]
    keep('rectus-abdominis', side, sheet(p, n, .05, (t + lines).clip(.06), np.maximum(band, ends), 1850, 850, mask=g, back=ends, tint=8, pin=pin), p, r'costal cartilage$|hip bone$')


# -------------------------------------------------------------------------- the two inner sheets of the belly wall
GIRTH = np.radians(118.0)  # mm per degree round the trunk
ORGANS = r'colon|kidney|spleen|liver|stomach|intestin|ileum|jejun|caecum|cecum|bladder|psoas|iliacus|^diaphragm$'
RIBS = ('twelfth', 'eleventh', 'tenth', 'ninth', 'eighth', 'seventh')


def costal_margin(b):
    """The lower borders of the ribs and of the seventh cartilage, joined from tip to tip by a smooth line that never runs
    above them: functions angle -> height, and angle -> radius of the borders that it touches."""
    a, r = np.arange(26, 133, 1.0), np.arange(56, 146, 1.0)
    p = np.array([0, AXIS, 985.0]) + out_dir(a)[:, None] * r[:, None]
    hit = np.fmin.reduce([cast(b.tree(f'left {name} (rib|costal cartilage)$'), p, np.array([0, 0, 1.0]), 150) for name in RIBS])
    hit = np.where(np.isfinite(hit), hit, 1e3)
    low, at = 985 + hit.min(1), r[hit.argmin(1)]
    line = (low[None] + 1.6 * GIRTH * abs(a[:, None] - a[None])).min(1)
    touch = line > low - .5
    line = -above(-line[:, None], 2, 0, 3)[:, 0]
    at = blur(np.interp(a, a[touch], at[touch])[:, None], 2, 0)[:, 0]
    return lambda q: np.interp(q, a, line), lambda q: np.interp(q, a, at)


def rounded(line, mm=5):
    """A closed outline of (angle, height, radius), evenly spaced, with its corners rounded off."""
    q = np.concatenate([line, line[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(q[:, 0]) * GIRTH, np.diff(q[:, 1])))])
    at = np.linspace(0, s[-1], int(s[-1] / 2.5) + 1)[:-1]
    q = np.stack([np.interp(at, s, q[:, k]) for k in range(3)], 1)
    k = int(6 * mm)
    return blur(np.concatenate([q[-k:], q, q[:k]])[:, None], mm / 2.5, 0)[k:-k, 0]


def within(aa, zz, line):
    """How far each place of a grid lies inside a closed outline, in mm (negative: outside), and its distance from every
    point of the outline."""
    x, y, px, py = line[:, 0] * GIRTH, line[:, 1], aa.ravel() * GIRTH, zz.ravel()
    far = np.hypot(px[:, None] - x, py[:, None] - y)
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    hits = ((y > py[:, None]) != (y2 > py[:, None])) & (px[:, None] < (x2 - x) * (py[:, None] - y) / np.where(y2 == y, 1e-9, y2 - y) + x)
    along = (((px[:, None] - x) * (x2 - x) + (py[:, None] - y) * (y2 - y)) / ((x2 - x) ** 2 + (y2 - y) ** 2).clip(1e-9)).clip(0, 1)
    d = np.hypot(px[:, None] - x - along * (x2 - x), py[:, None] - y - along * (y2 - y)).min(1)
    return np.where(hits.sum(1) % 2 == 1, d, -d).reshape(aa.shape), far.reshape(*aa.shape, -1)


def drawn(aa, zz, fibres):
    """Which fibre runs through each place (0 to 1): the fibres are given as pairs of (angle, height), origin and insertion."""
    q = np.array(fibres, float).reshape(-1, 4)
    k = np.linspace(0, 1, 500)
    q = np.stack([np.interp(k, np.linspace(0, 1, len(q)), q[:, i]) for i in range(4)], 1)
    s = np.linspace(-.25, 1.25, 260)[:, None, None]
    way = (q[None, :, :2] * (1 - s) + q[None, :, 2:] * s).reshape(-1, 2) * [GIRTH, 1]
    tree = KDTree(len(way))
    for i, w in enumerate(way):
        tree.insert((*w, 0), i)
    tree.balance()
    return blur(np.array([k[tree.find((x * GIRTH, y, 0))[1] % 500] for x, y in zip(aa.ravel(), zz.ravel())]).reshape(aa.shape), 1.5, 1.5)


def widened(q, k=2):
    """Each value taken down to the least one within k places of it (nan: nothing there)."""
    pad = np.pad(np.nan_to_num(q, nan=1e3), k, 'edge')
    q = np.min([pad[i:i + q.shape[0], j:j + q.shape[1]] for i in range(2 * k + 1) for j in range(2 * k + 1)], 0)
    return np.where(q < 1e3, q, np.nan)


def deep_belly(side):
    """Internal oblique and transversus abdominis: two sheets seen from the trunk's axis, one inside the other, each within
    its own outline, and thinner where the colon lies against the wall."""
    b = BODY[side]
    a, z = np.arange(24, 134, .8), np.arange(798, 1124, 1.7)
    aa, zz = np.meshgrid(a, z, indexing='ij')
    d, c = out_dir(aa), np.stack([0 * aa, 0 * aa + AXIS, zz], -1)
    seen = lambda *pattern: cast(b.tree(*pattern), c, d, 260)
    organs = Field(a, z, np.nan_to_num(260 - cast(b.tree(ORGANS), c + d * 260, -d, 260)))
    margin, rib = costal_margin(b)
    hip = seen('left hip bone$')
    crest_a = np.arange(69, 122, 2.0)
    v, _ = b.arrays('left hip bone$')
    top = np.array([v[abs(angle(v) - q) < 1.5, 2].max() for q in crest_a])
    ridge = np.array([np.hypot(v[i, 0], v[i, 1] - AXIS).mean() for q, h in zip(crest_a, top) for i in [(abs(angle(v) - q) < 1.5) & (v[:, 2] > h - 1.8)]])
    top, ridge = blur(top[:, None], 1, 0)[:, 0], blur(ridge[:, None], 1, 0)[:, 0]
    lip = lambda drop: np.array([np.nanmin(np.append(hip[abs(a - q).argmin(), abs(z - h + drop).argmin()], r)) for q, h, r in zip(crest_a, top, ridge)])
    # The side edge of the fascia, a little way in; the side edge of the rectus; the inguinal ligament.
    zf = np.linspace(956, 1023, 16)
    q, _ = nearest(b.tree('own:thoracolumbar-fascia'), np.stack([half_of(FASCIA, zf) - 3.5, 0 * zf - 30, zf], -1))
    raphe = np.stack([angle(q), zf, np.hypot(q[:, 0], q[:, 1] - AXIS) - .7], 1)
    v, zr = b.arrays('own:rectus-abdominis')[0], np.linspace(1104, 812, 60)
    edge_a = blur(np.array([angle(v[abs(v[:, 2] - q) < 3]).max() for q in zr])[:, None], 4, 0)[:, 0]
    g, h = np.linspace(57.5, 30, 24), cubic(*LIGAMENT.T, np.linspace(57.5, 30, 24))
    mid, way = np.stack([0 * g, 0 * g + MIDDLE, h + 1.5], -1), out_dir(g)
    q = mid + way * (230 - cast(b.tree('own:external-oblique'), mid + way * 230, -way, 230))[:, None]
    groin = np.stack([angle(q), h, np.full(len(g), np.nan)], 1)[np.isfinite(q[:, 0])]
    free = lambda *rows: np.array([(*r, np.nan) for r in rows], float)
    pubis, _ = nearest(b.tree('left hip bone$'), np.array([27.5, -133, 808]))
    pubis = np.array([[angle(pubis), pubis[2] - 5, np.hypot(pubis[0], pubis[1] - AXIS)]])  # rounding the corner takes these 5 mm away again
    ma = np.arange(126.5, 29, -1.5)
    phase = lambda f, seed, count: np.interp(f, np.linspace(0, 1, 1200), bundles(1200, 1, seed, count)[:, 0])

    def sheet_in(name, outer, line, flesh, want, share, ramp, seed, fibres, count, faces, hidden):
        """One of the two: `outer` is the wall it lies against, `flesh` the border of its red part, as angles at heights."""
        wall = Field(a, z, -above(-outer, 1.8, 1.8, 12))
        aa = a[:, None] + (np.interp(z, *np.array(flesh, float)[::-1].T) - 50)[None] * np.interp(a, [24, 50, 120], [0, 1, 0])[:, None]  # its columns run along that border
        d, c = out_dir(aa), np.stack([0 * aa, 0 * aa + AXIS, zz], -1)
        line = np.where(np.isfinite(line), line, np.stack([line[:, 0], line[:, 1], wall(line[:, 0], line[:, 1])], 1))
        held = rounded(line)
        g, far = within(aa, zz, held)
        off = held[:, 2] - wall(held[:, 0], held[:, 1])  # how far its edge has to leave the wall for the bone
        w = 1 / (far ** 2 + 16) ** 2
        r = wall(aa, zz) + (w * off).sum(-1) / w.sum(-1) * (1 - step(g, 0, 26))
        p = c + d * r[..., None]
        n = facing(p)
        n = smooth(n * np.sign(np.einsum('ijk,ijk->ij', n, d).mean()), p, 3)
        red = (aa - np.interp(zz, *np.array(flesh, float)[::-1].T)) * GIRTH  # mm behind the border of the flesh
        t = (1.0 + (want - 1.0) * step(red, -10, 28)) * np.interp(g, *ramp)
        t = under(t, np.maximum((r - organs(aa, zz) - 1.0) * share, .16 * want), p, 5).clip(.08)
        back = far[:, :, np.isin(np.arange(len(held)), np.where(held[:, 0] > 119)[0])].min(-1)  # the edge along the fascia
        tendon = np.maximum(1 - step(red, -8, 8), 1 - step(back, 0, 12))
        f = drawn(aa, zz, fibres)
        lines = np.minimum(.55, .2 * t) * phase(f, seed, count) * (1 - .85 * tendon)
        p = p + n * lines[..., None]
        keep(name, side, sheet(p, n, .05, (t + lines).clip(.06), tendon, faces, hidden, mask=g, tint=8), p, fibres=False)

    # Internal oblique: from the fascia, the crest and the outer half of the ligament up to the lower borders of the ribs and
    # the seventh cartilage, and forwards to an aponeurosis that is tucked in behind the rectus.
    line = np.concatenate([np.stack([ma, margin(ma) - .2, rib(ma) + .2], 1), np.stack([edge_a - 2.2, zr, np.nan * zr], 1), pubis,
                           free((37, 817), (41, 830), (45.5, 840), (50, 845)), groin[groin[:, 0] > 54][::-1] + [0, 2, 0], np.stack([crest_a, top - .2, ridge], 1), raphe])
    wall = np.fmin.reduce([seen('own:external-oblique'), seen('own:latissimus-dorsi'), seen('own:thoracolumbar-fascia'), seen('own:rectus-abdominis')]) - .35
    sheet_in('internal-oblique', wall, line, [(1104, 62), (1075, 60), (1040, 55), (1000, 50), (960, 46), (920, 43.5), (880, 42.5), (850, 41), (825, 38), (800, 37)], 8.6, .68,
             ([0, 3, 10, 24], [.04, .3, .7, 1]), 31, [(121.5, 953, 129, 1029), (118, 955, 120, 1016), (114, 956, 110, 1011), (110, 957, 102, 1018), (105, 957, 94, 1010), (100, 956, 86.5, 1010), (95, 954, 77.5, 1023),
             (90, 950, 67, 1055), (85, 945, 52, 1095), (80, 937, 34, 1102), (75, 926, 32, 1050), (72, 914, 32, 990), (69, 893, 32, 925), (64, 880, 32, 885), (58, 862, 32, 850), (53, 846, 32, 812)], 22, 960, 420)

    # Transversus: from the inner faces of the same ribs, the fascia, the inner lip of the crest and the outer third of the
    # ligament, level round to an aponeurosis behind the rectus.
    line = np.concatenate([np.stack([ma, margin(ma) + 4.5, np.nan * ma], 1), free((28, 1109)), np.stack([edge_a - 4.5, zr, np.nan * zr], 1)[4:], pubis - [0, 0, .6],
                           free((37, 822), (41, 840), (45.5, 853), (50, 860), (54, 863)), groin[groin[:, 0] > 59][::-1] + [0, 3, 0], np.stack([crest_a, top - 3.5, lip(3.5) - .15], 1)[1:-1], raphe - [1.2, 0, np.nan]])
    front = .8 * (1 - step(a[:, None] - np.interp(z, zr[::-1], edge_a[::-1]), 6, 16))  # so that it stays behind the other tendon there
    wall = np.fmin.reduce([wall - front, seen('own:internal-oblique') - .3 - front, widened(seen(' rib$|costal cartilage$')) - .35, hip - .15])
    sheet_in('transversus-abdominis', wall, line, [(1110, 36), (1080, 40), (1040, 47), (1000, 52), (960, 53), (920, 50), (880, 46), (850, 42), (820, 38), (800, 37)], 4.2, 1.0,
             ([0, 2, 8, 18], [.08, .35, .75, 1]), 41, [(48, 1112, 28, 1114), (58, 1083, 28, 1098), (70, 1058, 28, 1084), (78, 1030, 28, 1070), (88, 1015, 29, 1058), (129, 1031, 30, 1046), (127, 1010, 30, 1028), (125, 990, 30, 1010),
             (123, 970, 30, 990), (121, 957, 30, 972), (112, 954, 30, 956), (100, 952, 30, 940), (90, 945, 30, 924), (82, 936, 30, 908), (76, 922, 30, 892), (72, 906, 30, 876), (69, 892, 30, 860), (60, 868, 30, 812)], 26, 800, 350)


def quadratus_lumborum(side):
    """A four-sided muscle in front of the deep back muscles, broader below: from the crest and the side of the fifth lumbar
    vertebra to the inner half of the twelfth rib, with four slips to the tips of the lumbar transverse processes."""
    b = BODY[side]
    tips = []
    for name in ('fourth', 'third', 'second', 'first'):
        v, _ = b.arrays(f'^{name} lumbar vertebra$')
        tips.append(v[v[:, 0].argmax()] + [.3, 0, 0])
    rows = [  # from below upwards, medial border first
        [(43.5, -58, 950.5), *tips, (30, -55, 1069)],
        [(54, -55, 946), (52, -60, 972), (50.5, -60.5, 998), (48.5, -56, 1024), (43.5, -48, 1046), (38.5, -40.5, 1061.5)],
        [(66, -48.5, 947), (63, -56, 970), (60, -57.5, 996), (56.5, -52, 1020), (51.5, -42, 1040), (47.5, -33.5, 1055.5)],
        [(75, -51.5, 950.5), (71.5, -56, 970), (67.5, -55.5, 993), (63, -49, 1014), (58.5, -39.5, 1032), (54.5, -31.5, 1049)],
        [(80, -57, 953), (76, -60, 970), (71.5, -58, 990), (67.5, -50, 1008), (64, -40, 1024), (60.5, -32.5, 1041.5)],
    ]
    p = net(rows, np.linspace(0, 1, 49), SPREAD(97), .4)
    p = tie(p, b.tree('left twelfth rib$'), -1, 14)
    p = tie(p, b.tree('left hip bone$', '^fifth lumbar vertebra$'), 0, 14, 2.5)
    n = facing(p)
    n = n * np.sign(n[24, 48, 1])  # towards the back
    s, e = run(p)
    # Its medial border reaches the vertebrae only at the slips.
    at = np.array([np.linalg.norm(p[0] - q, axis=-1).argmin() for q in tips])
    wide = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=-1), 0)])
    turn = np.interp(np.arange(p.shape[1]), [0, *at, p.shape[1] - 1], [.5, 1, 2, 3, 4, 4.5])
    bay = (7.5 * np.sin(np.pi * turn) ** 2 - 1.2).clip(0)
    g = wide - blur(bay[None], 0, 1.5) + .05
    m = rim(p, g)
    t = 13.5 * np.sqrt(1 - (1 - (m / 15).clip(0, 1)) ** 2) * edge(p, .01, 15) * np.interp(s, [0, 4, 22], [.12, .42, 1]) * np.interp(e, [0, 4, 24], [.1, .4, 1])
    behind = b.tree(SPINE_MUSCLES, 'rib$', 'own:transversus-abdominis', 'own:internal-oblique')
    p = seat(p, -n, behind, t / 2 + .4, 12, 5, step(s, 0, 8) * step(e, 0, 14))  # in front of the transversus
    back = under(t / 2, room(p, n, behind, 40) - .4, p, 4).clip(.06)
    ahead = under(t / 2, room(p, -n, b.tree('left psoas', 'kidney', 'colon', 'vertebra$'), 60) - .4, p, 4).clip(.06)
    slip = np.linalg.norm(p[:, :, None] - np.array(tips), axis=-1).min(-1)
    tendon = np.maximum.reduce([1 - step(s, 2, 12), 1 - step(e, 2, 11), 1 - step(slip, 3, 10)])
    lines = relief(p, back, 51, 6, .08) * (1 - .8 * tendon)
    keep('quadratus-lumborum', side, sheet(p, n, (back + lines).clip(.06), ahead, tendon, 520, 400, mask=g, tint=5), p)


# ----------------------------------------------------------------------------------------------------------- the jaw
SKULL = 'mandible|temporal bone|zygomatic bone|maxilla|frontal bone|parietal bone|occipital bone|sphenoid|palatine bone|nasal bone|lacrimal bone'


def from_left(b, pattern, yz, far=110):
    """The outermost points of some bones seen from the body's side, at places given as (y, z)."""
    yz = np.asarray(yz, float)
    p = np.concatenate([np.full((*yz.shape[:-1], 1), float(far)), yz], -1)
    p[..., 0] -= cast(b.tree(pattern), p, np.array([-1.0, 0, 0]), far)
    return p


def masseter(side):
    b = BODY[side]
    cheek, jaw = 'left zygomatic bone|left temporal bone|left maxilla', 'mandible'
    # Origin: the zygomatic process of the maxilla and the lower border of the arch, from front to back. Insertion: round
    # the angle of the jaw, from the lower border to the back of the ramus.
    start, _ = nearest(b.tree(cheek), np.array([(46, -149, 1482), (50, -142, 1485), (55.5, -134, 1491), (60, -125, 1496), (61.5, -115, 1501), (61.8, -109, 1503)]))
    start = np.concatenate([start, start[-1:] + [-1.0, 2.6, -4.2]])  # rounds off the upper back corner
    end = from_left(b, jaw, [(-126.5, 1449), (-121.5, 1444), (-112, 1445), (-104.5, 1452.5), (-100, 1464), (-99, 1475), (-99.5, 1485)])
    rows = []
    for k, (i, j) in enumerate(zip(start, end)):
        q = np.array([0, .16, .4, .65, .88, 1])[:, None]
        r = i + (j - i) * q
        r[:, 0] += (6.5 - .6 * k) * np.sin(np.pi * q[:, 0] ** .9)
        rows.append(r)
    p = net(rows, SPREAD(57), SPREAD(49))
    n = facing(p)
    n = n * np.sign(n[28, 24, 0])
    s, e = run(p)
    p = seat(p, n, b.tree(jaw), .4, 6, 2.5, step(e, 0, 3) * step(s, 0, 6))
    full = edge(p, 9, 8)
    top = 7.6 * full * np.interp(s, [0, 4, 14, 26], [.12, .4, .85, 1]) * np.interp(e, [0, 5, 18, 30], [.1, .4, .85, 1])
    top = under(top, np.minimum(skin_room(b, p, n, 2.6, 60), room(p, n, b.tree('external ear', 'platysma'), 60) - .8), p, 2.5).clip(.1)
    deep = 14 * full * np.interp(s, [0, 3, 8], [.1, .7, 1]) * np.interp(e, [0, 3, 10], [.1, .6, 1])  # down onto the ramus
    deep = under(deep, room(p, -n, b.tree(SKULL), 60) - .25, p, 1.5).clip(.05)
    tongue = streaks(57, 6, 6, 24, 9)
    tendon = np.maximum(1 - step(s, .45 * tongue, 1.15 * tongue + 3), 1 - step(e, .5, 5))
    keep('masseter', side, sheet(p, n, top + relief(p, top, 61, 8, .16) * (1 - .7 * tendon), deep, tendon, 520, 170, weave=(61, 8, 5)), p)


def temporalis(side):
    b = BODY[side]
    bones = 'parietal bone|frontal bone|left temporal bone|sphenoid'
    # The wall of the fossa as a height field seen from the side; the hollow behind the orbit is bridged, and the arch,
    # which hides the wall below, is left out.
    y, z = np.arange(-152, -34, 1.5), np.arange(1504, 1600, 1.5)
    yy, zz = np.meshgrid(y, z, indexing='ij')
    x = from_left(b, bones, np.stack([yy, zz], -1))[..., 0]
    x[(zz < np.interp(yy, [-116, -111, -104, -99, -95, -91], [1519, 1511.5, 1511.5, 1514, 1516.5, 1515])) | (x < 38)] = np.nan
    wall = Field(y, z, above(x, 2.1, 2.1, 14))
    # The rim of the fan runs along the temporal line from the frontal bone back to above the ear and down to the root of
    # the arch, as (y, z).
    rim = [(-147.5, 1541), (-141, 1557), (-128, 1573), (-111, 1584), (-93, 1587), (-75, 1583), (-59, 1572), (-48.5, 1557), (-45, 1541), (-49, 1527), (-61, 1517.5)]
    # Its fibres gather in the gap inside the zygomatic arch, front to back, and end on the coronoid process.
    share = np.linspace(0, 1, len(rim))
    gate = cubic(np.array([0, .35, .7, 1]), np.array([(44.5, -138, 1511), (47.5, -132, 1510), (49.5, -124, 1510), (50.5, -114.5, 1511)], float), share)
    gate[-1, 0] = max(gate[-1, 0], from_left(b, bones, gate[-1:, 1:])[0, 0] + 1.2)
    end = cubic(np.array([0, .3, .6, .8, 1]), np.array([(41, -138.5, 1481), (41, -137, 1488), (42.5, -132.5, 1493.5), (43.5, -129.5, 1493.5), (43.6, -127, 1490)], float), share)
    end, _ = nearest(b.tree('mandible'), end)
    rows = []
    for o, g, k in zip(rim, gate, end):
        o, over = np.array(o, float), np.array([g[1] + .12 * (o[0] - g[1]), np.interp(o[1], [1517, 1541, 1587], [1515.5, 1519, 1521])])
        yz = o + (over - o) * np.array([0, .25, .5, .75, 1])[:, None]
        rows.append(np.concatenate([np.concatenate([wall(yz[:, 0], yz[:, 1])[:, None], yz], 1), [g, g + (k - g) * [.5, .5, .5] + [1.0, 0, 0], k]]))
    p = net(rows, SPREAD(89), SPREAD(65), .35)
    n = facing(p)
    n = n * np.sign(n[44, 24, 0])
    s, e = run(p)
    high = step(p[..., 2], 1512, 1520)  # the part that lies on the skull
    full = edge(p, 9, 9)
    p = seat(p, n, b.tree(bones), .3, 3, 2.5, high)
    p = clear(p, b.tree(bones), .15, hold=high)
    gather = 1 - step(e, 22, 55)  # where the fibres run together the grid is so close that everything has to be smoothed over more of it
    even = lambda a, across: a + (blur(a, across, 3) - a) * (gather if a.ndim == 2 else gather[..., None])
    n = unit(even(n, 9))
    top = full * np.interp(s, [0, 5, 16, 40], [.08, .5, .85, 1]) * np.interp(e, [0, 6, 16, 30, 48, 70], [1.3, 2.4, 5, 9.5, 11, 9.5])
    top = under(top, np.minimum.reduce([skin_room(b, p, n, 1.3, 60), room(p, n, b.tree('external ear', 'left zygomatic bone|left temporal bone', 'own:masseter'), 60) - .7, hollow(p, n)]), p, 3)
    top = even(top, 4).clip(.12)
    deep = full * np.interp(e, [0, 6, 16, 24, 36], [.8, 1.2, 1.6, 3, 4.5]) * step(s, 2, 14)
    deep = even(under(deep, np.minimum(room(p, -n, b.tree(SKULL), 60) - .25, hollow(p, -n, .5)), p, 2), 8).clip(.05)
    tongue = streaks(89, 8, 8, 30, 5)
    tendon = np.maximum(1 - step(e, .7 * tongue, 1.2 * tongue + 8), .6 * (1 - step(s, .5, 6)))
    keep('temporalis', side, sheet(p, n, top + relief(p, top, 71, 10, .1) * (1 - .8 * tendon), deep, tendon, 860, 260, weave=(71, 10, 4)), p, bones)


def pterygoids(side):
    b = BODY[side]
    # Lateral pterygoid, from above downwards: the upper head from the roof of the infratemporal fossa, the lower head from
    # the outer face of the lateral plate; both run back and outwards to the pit in front of the neck of the condyle.
    start, _ = nearest(b.tree('sphenoid'), np.array([(38, -116, 1504.5), (31, -119.5, 1503), (24, -122.5, 1497), (23.5, -123, 1489.5), (25.5, -121, 1482)]))
    end, _ = nearest(b.tree('mandible'), np.array([(45, -101, 1500.5), (45, -103, 1498.5), (45.5, -105, 1496.5), (45.5, -107, 1494.5), (45, -109, 1492.5)]))
    rows = []
    for i, j in zip(start, end):
        q = np.array([0, .2, .5, .8, 1])[:, None]
        rows.append(i + (j - i) * q + np.array([.35, -.7, 0]) * (4.0 * np.sin(np.pi * q)))
    p = tie(net(rows, SPREAD(41), SPREAD(33)), b.tree('sphenoid'), 0, 9)
    n = facing(p)
    n = n * -np.sign(n[20, 16, 1])
    s, e = run(p)
    u = SPREAD(41)[:, None]
    full = edge(p, 8, 8) * np.interp(s, [0, 4, 11], [.2, .75, 1]) * np.interp(e, [0, 4, 13], [.2, .6, 1])
    split = 1.5 * np.exp(-.5 * ((u - .34) / .075) ** 2) * (1 - step(s, 12, 24))  # the furrow between the two heads
    top = under(11.5 * full, np.minimum(room(p, n, b.tree(SKULL, 'own:temporalis'), 60) - .5, hollow(p, n)), p, 2).clip(.1)
    deep = under(8.5 * full, np.minimum(room(p, -n, b.tree(SKULL), 60) - .4, hollow(p, -n)), p, 2).clip(.1)
    tendon = np.maximum(1 - step(e, 1.5, 7), .8 * (1 - step(s, .5, 3)))
    keep('lateral-pterygoid', side, sheet(p, n, (top + relief(p, top, 81, 6, .14) * (1 - .7 * tendon) - split).clip(.1), (deep - split).clip(.1), tendon, 270, 130, weave=(81, 6, 5)), p)

    # Medial pterygoid: from the fossa between the two plates down, back and outwards to the inner face of the angle; its
    # small front slip comes from the palatine bone and the maxilla below the plate.
    start = np.concatenate([nearest(b.tree('sphenoid'), np.array([(21.5, -112, 1503.5), (23.5, -112.5, 1497), (22.5, -115.5, 1490), (22, -119.5, 1484)]))[0],
                            nearest(b.tree('palatine bone'), np.array([(20, -127.5, 1480)]))[0], nearest(b.tree('left maxilla'), np.array([(26, -128, 1479.5)]))[0]])
    end, _ = nearest(b.tree('mandible'), np.array([(36, -99.5, 1473), (35.5, -101, 1464), (34.5, -104, 1456), (33, -108.5, 1451), (31.5, -113.5, 1448.5), (30.5, -117.8, 1450.3)]))
    mid = np.array([(33.5, -101.5, 1488), (32.8, -105.5, 1481), (31.5, -110.5, 1474.5), (30.3, -115.5, 1469), (29.5, -120.5, 1465), (29.5, -124.5, 1464)])
    rows = [np.array([i, i + (m - i) * .45 + [.4, .8, 0], m, m + (j - m) * .55 + [.5, 0, 0], j]) for i, m, j in zip(start, mid, end)]
    p = net(rows, SPREAD(41), SPREAD(41))
    n = facing(p)
    n = n * np.sign(n[20, 20, 0])
    s, e = run(p)
    p = seat(p, -n, b.tree('mandible'), .4, 6, 2, step(e, 0, 3) * step(s, 0, 8))
    p = p + (smooth(p, p, 3) - p) * step(s, 1, 9)[..., None] * step(e, 1, 9)[..., None]  # irons the bend between its two heads
    n = facing(p)
    n = smooth(n * np.sign(n[20, 20, 0]), p, 3)
    full = edge(p, 6, 6) * np.interp(s, [0, 2, 6], [.2, .8, 1]) * np.interp(e, [0, 3, 10], [.2, .7, 1])
    inner = b.tree('constrictor|veli palatini|internal carotid|stylo|raphe|submandibular', SKULL)
    top = under(12 * full, room(p, n, b.tree(SKULL, 'own:lateral-pterygoid'), 60) - .3, p, 1.5).clip(.1)
    deep = under(12 * full, room(p, -n, inner, 60) - .4, p, 1.5).clip(.1)
    tendon = np.maximum(.9 * (1 - step(s, 2, 8)), 1 - step(e, 2, 9))
    keep('medial-pterygoid', side, sheet(p, n, top, deep + relief(p, deep, 91, 6, .14) * (1 - .7 * tendon), tendon, 220, 220), p)


# ---------------------------------------------------------------------------------------------------------- the scalp
def over_scalp(b, chains, nu, nv, beneath, lift, reach=(-34, 246)):
    """A grid `lift` mm over what lies on the head, through chains of (lon, lat), and its outward normals."""
    g = net([np.array(c, float) for c in chains], np.linspace(0, 1, nu), SPREAD(nv), .5)
    lats = (np.floor(g[..., 1].min()) - 4, np.ceil(g[..., 1].max()) + 4)
    lon, lat = np.moveaxis(g, -1, 0)
    tree = b.tree(*beneath)
    dome = Dome(tree, reach, lats, smooth=(1, 1), taut=3)
    p = Dome.CENTRE + Dome.way(lon, lat) * (dome.r(lon, lat) + lift)[..., None]
    n = facing(p)
    n = n * np.sign(np.einsum('ijk,ijk->ij', n, p - Dome.CENTRE).mean())
    p = seat(p, n, tree, lift, 5, 2.5)
    border = np.minimum.reduce([run(p)[0], run(p)[1], *side_runs(p)])
    low = np.nan_to_num(cast(tree, p, -n, 8), nan=lift) - .12  # its rim lies down on what is beneath
    return p - n * smooth(low.clip(0, 5) * (1 - step(border, 1, 9)), p, 1.5)[..., None], smooth(n, p, 3)


def side_runs(p):
    """Distance across the fibres from either side edge."""
    d = np.linalg.norm(np.diff(p, axis=0), axis=-1)
    s = np.concatenate([np.zeros((1, p.shape[1])), np.cumsum(d, 0)])
    return s, s[-1:] - s


def epicranius():
    """Both bellies of occipitofrontalis on each side, and the aponeurosis that joins all four."""
    b = BODY['left']
    half = [[(12, 0), (60, 0), (110, 0), (160, 0), (213, 0)], [(17, 2.6), (60, 4.5), (110, 5), (160, 4.5), (213, 4)], [(30, 7), (70, 10), (110, 11), (160, 10), (211, 8.5)],
            [(40, 12.5), (75, 17), (115, 18.5), (160, 16.5), (207, 13.5)], [(44, 20), (78, 25), (118, 27), (160, 24), (201, 20)], [(43.5, 28), (80, 35), (118, 38), (160, 35), (201, 28)],
            [(41, 35.5), (77, 44), (118, 48), (160, 45), (204, 36.5)], [(43, 43), (76, 51), (118, 55), (160, 53), (209, 45)], [(52, 49.5), (83, 57), (120, 60.5), (160, 59), (214, 51)]]
    chains = [[(a, -c) for a, c in q] for q in half[:0:-1]] + half
    p, n = over_scalp(b, chains, 121, 121, (SKULL, 'own:temporalis', 'own:other-temporalis'), .3)
    s, e = run(p)
    t = .75 * np.minimum(edge(p, 14, 14), np.minimum(step(s, -2, 10), step(e, -2, 10)))
    keep('epicranial-aponeurosis', None, sheet(p, n, t.clip(.06), .05, np.ones(t.shape), 920, 520, bend=1.4), p, SKULL)

    for side, b in BODY.items():
        # Frontal belly, from the brow to the aponeurosis below the coronal suture; its inner fibres run down to the root of
        # the nose. The two meet above the nose.
        on = (SKULL, 'own:temporalis', 'own:epicranial-aponeurosis')
        chains = [[(-12.5, 3.2), (-6, 2.2), (2, .5), (9, .6), (18, 2.4), (31, 7), (45, 12.5)], [(-12.2, 5.8), (-5.5, 6.6), (3, 6), (14, 6.6), (29, 10), (49, 15)], [(-8.5, 11.5), (-1, 12), (12, 13), (30, 15.5), (51.5, 19)],
                  [(-6.5, 19), (3, 19.6), (14, 20.5), (32, 21.7), (52.5, 23.5)], [(-8, 27.6), (3, 28.6), (14, 29.2), (31, 30), (50, 30.5)], [(-12.5, 34), (-2.5, 36.8), (9, 38.4), (24, 39), (42, 37)]]
        p, n = over_scalp(b, chains, 85, 65, on, .3)
        s, e = run(p)
        t = .75 * edge(p, 9, 14) ** 1.6 * np.interp(s, [0, 8, 16], [.05, .7, 1]) * np.interp(e, [0, 6, 16], [.05, .6, 1])
        t = under(t, skin_room(b, p, n, 1.0), p, 3).clip(.1)
        tongue = streaks(85, 11, 3, 15, 8)
        tendon = 1 - step(e, .5 * tongue, tongue + 6)
        keep('frontal-belly-of-occipitofrontalis', side, sheet(p, n, t + relief(p, t, 101, 11, .2, .5) * (1 - .7 * tendon), .05, tendon, 500, 370), p, SKULL)
        # Occipital belly, from the highest nuchal line and the mastoid up to the aponeurosis.
        chains = [[(209, 16.5), (202, 16.8), (195, 17)], [(214.5, 23), (204.5, 22.5), (194, 22)], [(219, 31), (208, 30.3), (196.5, 29.5)], [(225, 40), (213.5, 39), (201, 37.5)],
                  [(230.5, 47.5), (220, 46.5), (208.5, 45)], [(231, 53), (224.5, 52), (217.5, 50.5)]]
        p, n = over_scalp(b, chains, 65, 41, on, .3)
        s, e = run(p)
        t = 1.7 * edge(p, 7, 7) * np.interp(s, [0, 4, 10], [.08, .6, 1]) * np.interp(e, [0, 6, 13], [.05, .5, 1])
        t = under(t, skin_room(b, p, n, 1.0), p, 3).clip(.1)
        tongue = streaks(65, 12, 2, 9, 7)
        tendon = np.maximum(1 - step(e, .5 * tongue, tongue + 5), 1 - step(s, .5, 4))
        keep('occipital-belly-of-occipitofrontalis', side, sheet(p, n, t + relief(p, t, 111, 7, .14, .35) * (1 - .7 * tendon), .05, tendon, 250, weave=(111, 7, 6)), p, SKULL)


# ----------------------------------------------------------------------------------------------------------- the face
TEETH = 'tooth|incisor|canine|molar|nasal cartilage|alar cartilage|gingiva'
EYE = 'sclera|cornea|lacrimal gland|lacrimal sac'


class Face:
    """The outer surface of the skin of the face, as smooth radii about the upright axis, and the hard things beneath it."""

    def __init__(self, b):
        self.b, self.hard = b, b.tree(SKULL, TEETH)
        self.skin = Shell(b.tree('^skin$'), (-72, 100), (1400, 1600), smooth=(1, 1), by=(.75, 1.0), taut=1, least=50)

    def a(self, x, z):
        """The angle at which the skin lies x mm from the midline at the height z."""
        aa = np.arange(-60, 80, .5)
        return np.array([np.interp(q, self.skin(aa, h) * np.sin(np.radians(aa)), aa) for q, h in zip(np.ravel(x), np.ravel(z))]).reshape(np.shape(x))

    def lay(self, a, z):
        """Points on the skin, and the way out of the head there."""
        up, on = self.skin.at(a, z + 1) - self.skin.at(a, z - 1), self.skin.at(a + 1, z) - self.skin.at(a - 1, z)
        return self.skin.at(a, z), unit(np.cross(on, up))


def ring(face, pairs, u, nv, depth, t, beneath, gap, least, level=1, wrap=12):
    """A ring of muscle between pairs of points (x, z) on its two edges. Its outer face lies `depth` under the surface of the
    skin, or higher, up to `least`, where something beneath leaves no room; if that is not enough, it gets thinner. Where
    `level` is 0 the way inwards is level, however the skin is turned there."""
    q = loop([[(face.a(x, z), z) for x, z in two] for two in pairs], u, nv)
    turn = np.arange(-wrap, nv + wrap) % nv
    a, z = q[..., 0][:, turn], q[..., 1][:, turn]
    depth, t = (np.broadcast_to(k, q.shape[:2])[:, turn] for k in (depth, t))
    p, n = face.lay(a, z)
    n = smooth(n, p, 1.5)
    n = unit(n * np.stack([1 + 0 * z, 1 + 0 * z, np.broadcast_to(level, z.shape)], -1))
    free_to = room(p - 1.0 * n, -n, beneath, 30) + 1.0 - gap  # from the skin to what lies beneath
    lack = smooth(np.maximum(depth + t - free_to, 0), p, 1)
    depth = np.maximum(depth - above(lack, *(2 / np.array(pace(p)))), least)
    t = under(t, free_to - depth, p, 1.5).clip(.1)
    own = np.s_[:, wrap:-wrap]
    return (p - n * (depth + t / 2)[..., None])[own], unit(n)[own], t[own], a[own], z[own]


def orbicularis_oculi(side):
    """From the inner corner of the eye all the way round: over the edge of the orbit, and as a thin sheet over both lids to
    about two millimetres from the slit between them. Pairs of points (x, z): edge of the lid, outer edge."""
    b = BODY[side]
    face = Face(b)
    more = 1.3 if side == 'right' else 0  # the slit between the lids reaches that much further out on this side
    pairs = [((15.6, 1517), (7.8, 1517)), ((17, 1519.4), (7.6, 1526)), ((20, 1521.7), (10.5, 1537)), ((24, 1523.7), (17.5, 1545)), ((28, 1524.7), (26, 1548.6)), ((32, 1525), (35.5, 1548.6)), ((36, 1524.4), (44, 1546)),
             ((40, 1523), (51.5, 1540.5)), ((43.6 + .7 * more, 1521), (57.5, 1532)), ((46.4 + more, 1518.2), (60.5, 1521)), ((43.8 + .7 * more, 1515), (59.5, 1509.5)), ((40, 1512.9), (54.5, 1500)), ((36, 1511.9), (47.5, 1493)), ((32, 1511.4), (39, 1489)),
             ((28, 1511.4), (30, 1487.8)), ((24, 1512.3), (22, 1490)), ((20, 1513.5), (14.5, 1495.5)), ((17, 1514.9), (9.4, 1505.5))]
    u = SPREAD(45)
    t = np.interp(u, [0, .05, .28, .5, .75, .92, 1], [.15, .55, .7, 1.4, 1.7, .9, .1])[:, None]
    depth = np.interp(u, [0, .25, .5, 1], [1.0, 1.2, 2.1, 2.3])[:, None]
    p, n, t, a, z = ring(face, pairs, u, 132, depth, t, b.tree(SKULL, EYE, 'own:frontal-belly-of-occipitofrontalis'), .15, .9)
    x = p[..., 0]
    # Beside the nose its edge is fixed to the maxilla and the frontal bone; above and beside the eye it lies on the brow.
    # Under the eye it lies over the fat of the cheek, and only beside the nose dips towards the origin of the levator.
    low = 1 - step(z[-1], 1500, 1508)
    hold = np.maximum(1 - step(x[-1], 9.5, 16 + 8 * low), step(z[-1], 1505, 1521))
    brow = b.tree(SKULL, 'own:frontal-belly-of-occipitofrontalis', 'own:temporalis')
    pull = (nearest(brow, p[-1])[0] + (.3 + 2.7 * low * step(x[-1], 8, 12))[:, None] * n[-1] - p[-1]) * hold[:, None]
    pull = blur(np.concatenate([pull] * 3), 3, 0)[len(pull):-len(pull)]
    p = p + pull * step(u, .45, 1)[:, None, None]
    turn = np.arange(-12, 144) % 132
    p = seat(p[:, turn], n[:, turn], brow, t[:, turn] / 2 + .15, 6, 2)[:, 12:-12]
    tendon = (1 - step(abs(z - 1517), .5, 3)) * (1 - step(x, 13.5, 18))  # the medial palpebral ligament, from which both halves of the ring spring
    raised = relief(p, t, 121, 6, .13, .3, ring=True) * np.interp(u, [0, .3, .5], [.3, .5, 1])[:, None] * (1 - .7 * tendon)
    keep('orbicularis-oculi', side, sheet(p, n, t / 2 + raised, t / 2, tendon, 840, 400, ring=True, tint=6, weave=(121, 6, 4)), p)


LIPS = lambda x: 1458.4 - 2.2 * (x / 25.2) ** 2  # the line between the lips of this body (FJ2814)


def orbicularis_oris():
    """One muscle: a ring round the closed mouth. Its two free edges follow the line between the lips, a millimetre apart,
    and turn inwards with it; it is widest beside the corners, where the other muscles of the mouth run onto it."""
    b = BODY['left']
    face = Face(b)
    slit = lambda x, s: (x, LIPS(x) + s * .55 * np.sqrt(max(0, 1 - (x / 25.4) ** 2)))
    half = [(slit(0, 1), (0, 1475.4)), (slit(6, 1), (6.6, 1477.4)), (slit(12, 1), (14.5, 1478.2)), (slit(17, 1), (22.5, 1476)), (slit(21, 1), (30, 1471)), (slit(24, 1), (35.6, 1464)), (slit(25.4, 0), (38.2, 1455.6)),
            (slit(24, -1), (36, 1447.2)), (slit(21, -1), (28.6, 1440.4)), (slit(17, -1), (20, 1437.2)), (slit(12, -1), (12.6, 1436)), (slit(6, -1), (6, 1435.7)), (slit(0, -1), (0, 1435.8))]
    pairs = half + [((-i[0], i[1]), (-o[0], o[1])) for i, o in half[-2:0:-1]]
    u = SPREAD(41)
    t = np.interp(u, [0, .06, .3, .55, .8, .94, 1], [.5, 1.9, 3.1, 3.1, 2.1, .9, .1])[:, None]
    depth = np.interp(u, [0, .15, .45, .8, 1], [2.7, 2.4, 3.5, 3.6, 3.4])[:, None]
    p, n, t, a, z = ring(face, pairs, u, 200, depth, t, face.hard, .3, 2.0, step(u, .15, .7)[:, None])
    keep('orbicularis-oris', None, sheet(p, n, t / 2 + relief(p, t, 131, 6, .16, .3, ring=True), t / 2, 0 * t, 740, 360, ring=True, weave=(131, 6, 5)), p)


def strap(face, path, wide, nu, nv, begin=0, end=0):
    """A grid along a path of (angle, height, depth under the skin), as wide as asked at each of its points. Its two ends
    are rounded by as much as `begin` and `end` mm. Also gives the way out of the head."""
    q, mm = np.array(path, float), np.array([1.5, 1.0])
    line = curve(np.concatenate([q[:, :2] * mm, q[:, 2:], np.array(wide, float)[:, None]], 1), np.linspace(0, 1, 200))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line[:, :2], axis=0), axis=1))])
    k = np.linspace(-1, 1, nu)[:, None]
    bow = 1 - np.sqrt(1 - .98 * k ** 2)
    at = begin * bow + (s[-1] - (begin + end) * bow) * SPREAD(nv)[None]
    x, z, depth, w = (np.interp(at, s, line[:, i]) for i in range(4))
    dx, dz = (np.interp(at, s, np.gradient(line[:, i], s)) for i in (0, 1))
    off = k * w / 2 / np.hypot(dx, dz)
    p, n = face.lay((x - dz * off) / 1.5, z + dx * off)
    return p - n * depth[..., None], n


def face_straps(side):
    """The muscles that run to the corner of the mouth, the lips and the chin."""
    b = BODY[side]
    face = Face(b)
    lips = 'own:orbicularis-oris'

    def finish(name, p, n, top, deep, tendon, seed, count, faces, rest=None, least=1.6, strength=.2):
        top = under(top, skin_room(b, p, n, least), p, 1.5).clip(.05)
        deep = under(deep, room(p, -n, rest or face.hard, 40) - .1, p, 1.5).clip(.05)
        keep(name, side, sheet(p, n, top + relief(p, top + deep, seed, count, strength, .35) * (1 - .7 * tendon), deep, tendon, faces, weave=(seed, count, 6)), p)

    def onto_lips(p, n, e, gap, reach, soft=1.5):
        """Lift the end of a strap over the ring round the mouth, and let its last bit sink into it."""
        p = seat(p, n, b.tree(lips), gap, 6, soft, 1 - step(e, reach, reach + 9))
        q, _ = nearest(b.tree(lips), p[:, -1])
        return p + (q - .1 * n[:, -1] - p[:, -1])[:, None] * (1 - step(e, 0, 6))[..., None]

    # Buccinator: from the outer side of both jaws beside the molars, and between them from the pterygomandibular raphe,
    # forward to the corner of the mouth, where it runs in under the ring. It passes on the inner side of the ramus.
    gums, raphe = b.tree('maxilla|mandible|gingiva'), b.tree('left pterygomandibular raphe')
    start = np.concatenate([nearest(gums, np.array([(33.5, -153, 1477.5), (35, -145, 1478), (33.5, -135.5, 1477.5)]))[0], nearest(raphe, np.array([(30.5, -124.5, 1476), (32.5, -127.5, 1469.5), (34.5, -130, 1463)]))[0],
                            nearest(gums, np.array([(35.8, -135, 1456.5), (37.2, -141, 1452), (37.5, -148, 1448.5)]))[0]])
    corner = np.stack([face.skin.at(a, z) - face.lay(a, z)[1] * d for a, z, d in zip(np.linspace(21.5, 22.2, 9), np.linspace(1461.5, 1446.5, 9), np.full(9, 5.4))])
    rows = []
    for k, (i, j) in enumerate(zip(start, corner)):
        q = np.array([.3, .62])[:, None]
        way = i + (j - i) * q
        way[:, 0] += np.array([1.6, 2.2]) * (1 if k < 3 or k > 5 else 1.7)  # it bulges a little over the teeth
        rows.append(np.array([i, *way, j]))
    p = net(rows, SPREAD(49), SPREAD(41), .4)
    p = p + (smooth(p, p, 4) - p) * np.minimum(step(run(p)[0], 0, 6), 1)[..., None]
    n = facing(p)
    n = smooth(n * np.sign(np.einsum('ijk,ijk->ij', n, out_dir(angle(p))).mean()), p, 3)
    s, e = run(p)
    p = seat(p, n, b.tree(TEETH, 'maxilla'), .9, 6, 3, step(s, 0, 7))
    p = clear(p, b.tree('mandible'), .7, hold=step(s, 0, 5))
    full = edge(p, 5, 5) * np.interp(s, [0, 4, 11], [.1, .6, 1]) * np.interp(e, [0, 12], [.25, 1])
    top = under(1.4 * full, room(p, n, b.tree('mandible'), 40) - .3, p, 2)
    finish('buccinator', p, n, top, .9 * full, .85 * (1 - step(s, .5, 3)), 141, 5, 240, strength=.12)

    # Levator labii superioris: from the lower edge of the orbit, under orbicularis oculi, over the ring into the upper lip.
    p, n = strap(face, [(20.6, 1500.5, 6), (18.6, 1491.5, 6.6), (15.4, 1482.5, 4.9), (12.2, 1474, 3.1), (9.8, 1466.6, 2.9)], [17.5, 16.5, 14, 12.4, 11], 41, 49, 2.5, 2)
    p = tie(p, b.tree(SKULL), 0, 9)
    s, e = run(p)
    p = onto_lips(p, n, e, .5, 9)
    full = edge(p, 4, 4) * np.interp(s, [0, 5, 12], [.05, .5, 1]) * np.interp(e, [0, 5, 14], [.05, .35, 1])
    finish('levator-labii-superioris', p, n, 1.7 * full, 1.5 * full, .7 * (1 - step(s, .5, 4)), 151, 5, 210, b.tree(SKULL, TEETH, lips))

    # The two zygomatic muscles: from the cheekbone to the upper lip, and to the corner of the mouth.
    p, n = strap(face, [(34, 1494.5, 6), (31.4, 1489.4, 7), (27.2, 1481.5, 6.2), (22.4, 1474, 4), (18.6, 1469, 3), (15.4, 1465.6, 2.9)], [5, 5.6, 5.4, 5, 4.8, 4.4], 21, 57, 2, 1.6)
    p = tie(p, b.tree(SKULL), 0, 9)
    s, e = run(p)
    p = onto_lips(p, n, e, .4, 8)
    full = edge(p, 2.2, 2.2) * np.interp(s, [0, 4, 10], [.08, .6, 1]) * np.interp(e, [0, 6, 16], [.03, .4, 1])
    finish('zygomaticus-minor', p, n, 1.0 * full, .9 * full, .7 * (1 - step(s, .5, 4)), 161, 3, 130, b.tree(SKULL, TEETH, lips))
    p, n = strap(face, [(43.4, 1490.6, 6), (41, 1485.6, 7), (36.8, 1477, 7.6), (31.4, 1467, 6.8), (26, 1459, 4.2), (22.8, 1455.4, 3.2), (20.2, 1453.4, 3)], [6, 6.8, 6.4, 5.8, 5.2, 4.8, 4.2], 25, 65, 2.4, 1.6)
    p = tie(p, b.tree('left zygomatic bone'), 0, 9)
    s, e = run(p)
    p = seat(p, n, b.tree('own:masseter', 'left zygomatic bone', 'own:buccinator'), 1.0, 5, 3, step(s, 1, 10) * step(e, 4, 14))
    p = onto_lips(p, n, e, .5, 8)
    full = edge(p, 2.8, 2.8) * np.interp(s, [0, 5, 13], [.08, .55, 1]) * np.interp(e, [0, 7, 18], [.03, .4, 1])
    finish('zygomaticus-major', p, n, 1.25 * full, 1.1 * full, .7 * (1 - step(s, .5, 4)), 171, 4, 150, b.tree(SKULL, TEETH, lips))

    # Depressor anguli oris: an even fan from the oblique line of the lower jaw, where it blends with platysma, up over the
    # ring to the corner of the mouth. At its base it lies on the bone, at its tip a few millimetres under the skin.
    q = np.linspace(0, 1, 6)[:, None]
    base = curve(np.array([(11.8, 1433.4), (16.5, 1430.4), (22, 1429.2), (27.5, 1430.2), (32.2, 1433.2), (35.2, 1438.2)]), np.linspace(0, 1, 13))
    on, out = face.lay(base[:, 0], base[:, 1])
    down = blur(room(on - out, -out, b.tree('mandible'), 40) + 1, 1.5, 0) - .2
    rows = []
    for w, (a, z), d in zip(np.linspace(0, 1, 13), base, down):
        i, j = np.array([a, z, d]), np.array([20.4 + 3.8 * w, 1454.2 + 1.4 * w, 2.9])
        rows.append(np.concatenate([i[:2] + (j - i)[:2] * q, j[2] + (i - j)[2] * (1 - q) ** 2.6], 1))
    g = net([r * [1.5, 1, 1] for r in rows], SPREAD(49), SPREAD(41), .3)
    p, n = face.lay(g[..., 0] / 1.5, g[..., 1])
    p = p - n * g[..., 2:]
    s, e = run(p)
    p = seat(p, n, b.tree('left platysma', 'mandible'), .3, 4, 3, step(s, 1, 6) * step(e, 8, 14))
    p = onto_lips(p, n, e, .4, 14, 4)
    full = edge(p, 4, 4) * np.interp(s, [0, 5, 13], [.05, .5, 1]) * np.interp(e, [0, 7, 18], [.03, .45, 1])
    finish('depressor-anguli-oris', p, n, 1.3 * full, .9 * full, .5 * (1 - step(s, .5, 3)), 181, 6, 260, b.tree(SKULL, TEETH, lips))

    # Mentalis: a short cone that springs from the pit below the incisors and swells down over the bone of the chin to the
    # skin. Its last fine slips, which cross the fat to the skin itself, are not drawn.
    k = np.linspace(-1, 1, 37)[:, None]
    v = SPREAD(41)[None]
    bow = 1 - np.sqrt(1 - .97 * k ** 2)
    z = 1441 - 1.2 * bow - (20 - 3.4 * bow) * v
    x = np.interp(v, [0, .5, 1], [8.2, 7.2, 6.9]) + k * np.interp(v, [0, .35, .75, 1], [3.8, 5.4, 6.7, 6.9])
    q, n = face.lay(face.a(x, z), z)
    n = smooth(n, q, 4)
    chin = b.tree(SKULL, TEETH, 'left platysma')
    p = q - n * (smooth(room(q - n, -n, chin, 40) + 1, q, 2.5) - .2)[..., None]
    p = seat(p, n, chin, .15, 5, 2)
    s, e = run(p)
    full = (1 - abs(k) ** 2.4) ** .7 * np.interp(v, [0, .12, .33, .55, .75, .9, 1], [.1, .5, .92, 1, .74, .34, .02])
    top = under(4.6 * full, skin_room(b, p, n, 2.2), p, 2).clip(.05)
    finish('mentalis', p, n, top, .1, np.maximum(.85 * (1 - step(s, .5, 3)), .45 * (1 - step(e, .5, 5))), 191, 5, 230, chin, least=2.2, strength=.26)


# ----------------------------------------------------------------------------------------------------------- write out
def written(part):
    """The share of tendon as the file holds it. Along the edge the hidden lower face is tinted .15 off, and half of that one point
    further in: the body's own thinning (models/body/simplify.mjs --tint 0.12) keeps points where the tissue changes by more
    than that, and without it unfolds the thin edges of these sheets into their upper faces, as dark patches."""
    f, c, low = part['f'], part['c'], part['f'] >= len(part['at'])
    edge = np.zeros(len(c), bool)
    edge[f[low.any(1) & ~low.all(1)]] = True
    edge[:len(part['at'])] = False
    beside = np.zeros(len(c), bool)
    beside[f[low.all(1) & edge[f].any(1)]] = True
    return c + np.where(c > .5, -.15, .15) * np.where(edge, 1, np.where(beside, .5, 0))


def export(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for pid in sorted(PARTS):
        v, f, c = PARTS[pid]['v'], PARTS[pid]['f'], written(PARTS[pid])
        me = bpy.data.meshes.new(pid)
        me.from_pydata((v / 1000).tolist(), [], f.tolist())
        me.validate()
        me.shade_smooth()
        n = me.attributes.new('custom_normal', 'FLOAT_VECTOR', 'POINT')  # by area, or the thin rims would look toothed
        n.data.foreach_set('vector', point_normals(v, f).astype(np.float32).ravel())
        a = me.color_attributes.new('tendon', 'FLOAT_COLOR', 'POINT')
        a.data.foreach_set('color', np.stack([c, 0 * c, 0 * c, 0 * c + 1], 1).astype(np.float32).ravel())
        me.color_attributes.active_color = a
        ob = bpy.data.objects.new(pid, me)
        ob['part'], ob['kind'] = pid, 'muscle'
        bpy.context.scene.collection.objects.link(ob)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_yup=True, export_extras=True, export_normals=True, export_texcoords=False,
                              export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_materials='NONE', export_draco_mesh_compression_enable=False, export_animations=False,
                              export_copyright='External oblique and rectus abdominis adapted from BodyParts3D, (c) The Database Center for Life Science licensed under CC Attribution 4.0 International; the other parts modelled to fit its bones and skin')
    np.savez_compressed(f'{HERE}/tmp/parts.npz', **{f'{pid}/{k}': PARTS[pid][k] for pid in PARTS for k in ('v', 'at', 'grid')})
    divided = lambda pid: pid.endswith(('external-oblique', 'rectus-abdominis'))
    count = lambda want: sum(len(p['f']) for pid, p in PARTS.items() if want(pid))
    say(path, round(os.path.getsize(path) / 1e6, 2), 'MB,', count(lambda q: not divided(q)), 'triangles, and', *(count(lambda q: divided(q) and q.startswith(s)) for s in BODY), 'in the divided originals')


GROUPS = {
    'fascia': fascia,
    'latissimus': lambda: [latissimus(s) for s in BODY],
    'belly': lambda: [(external_oblique(s), rectus(s)) for s in BODY],
    'deep': lambda: [(deep_belly(s), quadratus_lumborum(s)) for s in BODY],
    'jaw': lambda: [(masseter(s), temporalis(s), pterygoids(s)) for s in BODY],
    'scalp': epicranius,
    'face': lambda: [orbicularis_oris()] + [(orbicularis_oculi(s), face_straps(s)) for s in BODY],
}
assert set(ONLY) <= set(GROUPS), ONLY
os.makedirs(f'{HERE}/tmp/cache', exist_ok=True)
for path in glob.glob(f'{HERE}/tmp/cache/*.npz') if ONLY else ():
    store(os.path.basename(path)[:-4], dict(np.load(path)))
for name, make in GROUPS.items():
    if not ONLY or name in ONLY:
        make()
export(f'{HERE}/tmp/try.glb' if ONLY else f'{HERE}/muscles.glb')
