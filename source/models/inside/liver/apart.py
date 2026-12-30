"""Where the pieces go when the liver is taken apart: measures them, turns each cut face toward the viewer and lays them out in two columns for a phone and in
rows for a wide screen.

    python3 models/inside/liver/apart.py        writes apart.json, which parts.py reads
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import parts  # noqa: E402
from bile import FREE  # noqa: E402
from blocks import unit  # noqa: E402

PLANE = -122.                                                                # the pieces stand near this plane, across the view
SHOW = 30                                                                    # degrees by which a cut face may still look past the viewer
# middle of each piece in the picture, mm: (to the body's left, up)
PHONE = {'coronary-ligament': (-170, 1522), 'falciform-ligament': (148, 1466), 'segment-8': (-170, 1408), 'segment-7': (-173, 1285), 'segment-5': (-160, 1162), 'segment-6': (-174, 1030), 'segment-4a': (152, 1346), 'segment-2': (160, 1238), 'segment-3': (162, 1132), 'segment-4b': (152, 1020),
         'gallbladder': (-188, 922), 'gallbladder-front': (-146, 922)}       # clear of the lobule and its name
WIDE = {'falciform-ligament': (367, 1130), 'coronary-ligament': (367, 1022), 'segment-8': (-297, 981), 'segment-7': (-193, 981), 'segment-5': (-296, 880), 'segment-6': (-194, 879), 'segment-4a': (108, 981), 'segment-2': (205, 981), 'segment-4b': (107, 880), 'segment-3': (203, 880),
        'gallbladder': (-124, 976), 'gallbladder-front': (-82, 976)}
MOVES = {'hepatic-veins': ((0, 0, 278), (-222, 0, 8)), 'hepatic-artery': ((0, 0, 160), (215, 0, 8)), 'capsule': ((0, 0, 412), (420, 180, -262))}      # the trees and the film keep their stand
ALONG = {'bare-area': 'segment-7', 'round-ligament': 'falciform-ligament', 'vena-cava': 'hepatic-veins', 'caudate-lobe': 'hepatic-veins', 'bile-ducts': 'hepatic-artery'}
SAIL = {'falciform-ligament': 45, 'coronary-ligament': 90}                   # degrees these turn to show their broad side


def spin(R):
    """A turn as axis and degrees."""
    a = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a > 179:
        w = np.linalg.svd(R + np.eye(3))[0][:, 0]
    return unit(w), a


def about(w, deg):
    a, K = np.radians(deg), np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def frame(n, a):
    n = unit(n)
    a = unit(a - (a @ n) * n)
    return np.stack([n, a, np.cross(n, a)], 1)


def main():
    pts, cut = {}, {}

    def add(pid, name, group, tissue, v, f, **more):
        pts.setdefault(pid, []).append(v * 1000)
        if tissue == 'liver cut':
            q = v[f] * 1000
            cut.setdefault(pid, []).append(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]).sum(0) / 2)
    parts.make(add)
    pts = {k: np.concatenate(v) for k, v in pts.items()}
    out = {'explode': {}, 'wide': {}, 'turn': {}}
    long = np.array([0, -.87, -.49])
    look = np.array([0, -.8, -.6])
    for pid in PHONE:
        p = np.concatenate([pts[pid], pts['round-ligament']]) if pid.startswith('falci') else pts[pid]
        c = (p.min(0) + p.max(0)) / 2
        if pid.startswith('gall'):
            R = frame(look, np.array([0, -.6, .8])) @ frame(FREE if pid == 'gallbladder' else -FREE, long).T
            w, deg = spin(R)
        elif pid in SAIL:
            w, deg = np.array([0, 0, 1.]), SAIL[pid]
        else:
            n = unit(np.sum(cut[pid], 0))
            to = unit(np.array([.35 if PHONE[pid][0] < 0 else -.35, -.9, .25]))
            deg = max(np.degrees(np.arccos(np.clip(n @ to, -1, 1))) - SHOW, 0)
            w = unit(np.cross(n, to))
            print(f'   {pid:12s} cut faces look', n.round(2), 'turn', round(deg))
        deg = round(float(deg), 1)
        w = w.round(3)
        q = (p - c) @ about(unit(w), deg).T + c
        d = (q.min(0) + q.max(0)) / 2
        size = np.ptp(q, 0)
        for plate, key in ((PHONE, 'explode'), (WIDE, 'wide')):
            x, z = plate[pid]
            out[key][pid] = [round(float(a), 1) for a in (x - d[0], PLANE - d[1], z - d[2])]
        out['turn'][pid] = [w.tolist(), deg, c.round(1).tolist()]
        print(f'   {pid:18s} {size.round()} phone x {PHONE[pid][0] - size[0] / 2:.0f}..{PHONE[pid][0] + size[0] / 2:.0f} z {PHONE[pid][1] - size[2] / 2:.0f}..{PHONE[pid][1] + size[2] / 2:.0f}')
    for pid, (phone, wide) in MOVES.items():
        out['explode'][pid], out['wide'][pid] = list(phone), list(wide)
    for a, b in ALONG.items():
        for k in out:
            if b in out[k]:
                out[k][a] = out[k][b]
    for pid in ('portal-vein', 'hepatic-artery', 'bile-ducts', 'hepatic-veins', 'vena-cava', 'capsule', 'lobule', 'portal-triads'):
        p = pts[pid] + out['explode'].get(pid, (0, 0, 0))
        print(f'   {pid:18s} x {p[:, 0].min():.0f}..{p[:, 0].max():.0f} z {p[:, 2].min():.0f}..{p[:, 2].max():.0f}')
    json.dump(out, open(f'{HERE}/apart.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
