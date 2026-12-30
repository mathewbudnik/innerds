"""Step 2: the four bones, with room for cartilage, and the cartilage on them. Lengths in mm, body axes.

Every bone becomes a block of distances (minus inside) every half millimeter, evened out so that the 5 mm facets of the source are gone.
Changes made to the source, all said on the page: the femur goes up by RAISE; the medial plateau of the tibia, which falls back by 14 degrees in
the source, is filled up to 5 degrees; its tuberosity, worn away in the source, is raised by TUBEROSITY; the patella is that of the Human Reference
Atlas, 45 x 45 mm, moved forward until CLEAR mm lie between it and the femur. Its height: in healthy knees the way from its cartilage down to the front
edge of the tibia is 0.95 times as long as that cartilage (2 SD: 0.29; Arthroscopy 2007;23:170). TIP sets it to about 0.75, as high as our femur allows. Writes tmp/bones.npz (blocks) and tmp/bone-parts.npz (surfaces)."""
import numpy as np
import menisci
from scipy.spatial import cKDTree
from mesh import TMP, Box, blur, distance_over, ease, edges, even_out, far, fill, flip, film, least, loops, mix, nets, noise, normals, stiffness, triangles, unit

H = .5
JOINT = Box((-125, -140, 268), (-20, -35, 478), H)                           # the block all steps share
RAISE, CLEAR = 1.0, 5.2
TIP = 381.                                                                   # lower end of the patella; the joint line is at 372
TUBEROSITY = (-83.5, -113.4, 331.), (11.5, 5.4, 16.)                         # middle and half widths of the bump, after Gray, figure 347
TUBERCLES = {'medial': (-65.5, -79., 376.5), 'lateral': (-76.5, -76.5, 376.)}
THICK = {'groove': 2.2, 'bearing': 2.0, 'behind': 1.7, 'tibia': (1.6, 2.0, 1.5), 'patella': (2.6, 5.0), 'rim': .5}    # look.md, section 2
CONTACT = {'medial': (-49., -76.), 'lateral': (-98.5, -79.)}                 # where the femur rests on the tibia, from the source
most = lambda a, b, k: -least(-a, -b, k)


def block(R, key, s, box=JOINT, scale=1, shift=(0, 0, 0)):
    v = R[key + '|v'] * scale + shift
    return blur(far(fill(box, v, R[key + '|f']), box.h), s, box.h)


def surface(box, d, rounds=8):
    """Triangles about 0.7 mm wide where a block passes 0, lying right on it."""
    v, q = nets(box, d)
    f = flip(v, triangles(v, q))
    for _ in range(rounds):
        v = even_out(f, v, 1)
        n = box.slope(d, v, .5)
        L = np.linalg.norm(n, axis=1).clip(.3)
        v = v - n * (box.at(d, v) / L ** 2)[:, None]
    return v, f



def over(d, box, of=JOINT):
    """The numbers of one block at the places of another."""
    p = box.points()
    return of.at(d.astype(np.float32), p.reshape(-1, 3)).reshape(p.shape[:-1])


def nearest(box, d, reach, tree, x, fill_with):
    """A number given at points of a surface, carried to the places of a block that lie within reach of it."""
    out = np.full(d.shape, fill_with, np.float32)
    i = np.argwhere(np.abs(d) < reach)
    out[tuple(i.T)] = x[tree.query(i * box.h + box.lo, workers=3)[1]]
    return out


def main():
    R = np.load(f'{TMP}/raw.npz')
    x, y, z = JOINT.grid()
    print('femur, tibia, fibula')
    femur = block(R, 'femur', 1.8, shift=(0, 0, RAISE))
    tibia = block(R, 'tibia', 1.8)

    # ---- medial plateau: filled up to a shallow bowl that falls back by 5 degrees and lies one cartilage under the femur
    cx, cy = CONTACT['medial']
    column = femur[int((cx - JOINT.lo[0]) / H), int((cy - JOINT.lo[1]) / H)]
    low = float(z.ravel()[np.argmax(column < 0)])
    need = THICK['bearing'] + THICK['tibia'][1] + .15
    a, b = x - cx, y - cy
    bowl = low - need - np.tan(np.radians(5)) * b + a * a / (2 * 62) + b * b / (2 * 120)
    plan = (tibia[:, :, int((345 - JOINT.lo[2]) / H):int((362 - JOINT.lo[2]) / H)]).min(2)      # the widest outline of the condyle below
    plan = blur(far(plan < 0, H), 1.5, H)[:, :, None]
    body = most(most(plan + .8 + .8 * np.maximum(361 - z, 0) ** 2 / (np.maximum(361 - z, 0) + 8), -63.5 - x, 6.), z - bowl, 5.)    # as far as the ridge in the middle; it slopes in below
    tibia = np.where(z > 338, least(tibia, body, 4.), tibia)
    for tip, tall, wide in (TUBERCLES['medial'], 6.5, 5.5), (TUBERCLES['lateral'], 5.5, 6.):      # the two tips of the ridge, worn away in the source; height and width by eye after Gray, figure 349
        r = np.hypot((x - tip[0]) / wide, (y - tip[1]) / (wide * 1.5))
        tibia = least(tibia, np.maximum(z - tip[2] + (tall + 3) * r ** 1.5 * .9, 355 - z) * .6, 2.5)
    # the ridge in the middle and the lateral field: bone keeps clear of the femur by two cartilages
    gx, gy = np.broadcast_arrays(x[:, :, 0], y[:, :, 0])
    wedge = np.max([(p[3] - .6).clip(0) * (1 - ease(p[2], .75, 1.05)) * (1 - ease(p[0], 2, 7)) for p in (menisci.plan(k, gx, gy) for k in menisci.LINE)], 0)
    room = need + blur(wedge.astype(np.float32), 2.6, H)[:, :, None] - .3    # and by the height of the menisci where they lie
    tibia = most(tibia, np.where(femur > 0, room - femur, room), 1.6)
    tibia = np.where(z > 338, blur(tibia, 1.0, H), tibia).astype(np.float32)
    c, r = TUBEROSITY
    q = np.sqrt(sum(((a - m) / s) ** 2 for a, m, s in zip((x, y, z), c, r)))
    tibia = least(tibia, ((q - 1) * r[1]).astype(np.float32), 4.5)
    fibula = block(R, 'fibula', 1.3)
    fibula = np.maximum(fibula, .15 - tibia)

    # ---- patella
    print('patella')
    pb = Box((-125, -165, 362), (-40, -90, 437), H)
    v = R['h:patella_R|v'].copy()
    s = .90 / float(R['patella-scale'])
    v = (v - v.mean(0)) * s
    # bent by 11 degrees in the atlas together with its femur: here it stands upright
    tilt = np.linalg.svd(v - v.mean(0), full_matrices=False)[2]
    v[:, 2] *= 45 / np.ptp(v[:, 2])
    v += [0, 0, TIP + 22.5 - (v[:, 2].max() + v[:, 2].min()) / 2]
    fem = lambda p: JOINT.at(femur, p)
    best, back = None, v[:, 1] > np.median(v[:, 1])
    for lean in range(-8, 9, 4):
        for turn in range(-12, 13, 4):
            c, q, e, g = np.cos(np.radians(turn)), np.sin(np.radians(turn)), np.cos(np.radians(lean)), np.sin(np.radians(lean))
            w = np.stack([v[:, 0], v[:, 1] * e - (v[:, 2] - TIP - 22) * g, v[:, 1] * g + (v[:, 2] - TIP - 22) * e + TIP + 22], 1)
            w = np.stack([w[:, 0] * c - w[:, 1] * q, w[:, 0] * q + w[:, 1] * c, w[:, 2]], 1)
            for dx in np.arange(-84, -75, 1.5):
                lo, hi = -140., -80.
                for _ in range(12):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if fem(w + [dx, mid, 0]).min() > CLEAR else (lo, mid)
                gap = np.sort(fem(w[back] + [dx, lo, 0]))[:back.sum() // 3].mean()      # it lies best where its back is close all over
                if best is None or gap < best[0]:
                    best = gap, (lean, turn, dx), None, w + [dx, lo, 0]
    print('patella at', best[:2], best[3].min(0).round(1), best[3].max(0).round(1), 'clear of the femur by', fem(best[3]).min().round(2))
    patella = blur(far(fill(pb, best[3], R['h:patella_R|f']), H), 1.1, H)
    np.savez(f'{TMP}/bones.npz', femur=femur.astype(np.float16), tibia=tibia.astype(np.float16), fibula=fibula.astype(np.float16), patella=patella.astype(np.float16), plo=pb.lo, phi=pb.lo + pb.h * (np.array(pb.n) - 1))


if __name__ == '__main__':
    main()
