"""Step 7: popliteal artery and vein with their first branches, and the tibial nerve, one behind the other: nerve, vein, artery, capsule.
Course after BodyParts3D, moved back so that the artery keeps the measured distance to the tibia, widths from look.md, section 2. Writes tmp/vessels.npz."""
import numpy as np
from scipy.spatial import cKDTree
from bones import surface
from ligaments import Things, even
from mesh import TMP, Box, ease, least, normals, run, unit
import sys
sys.path.append(TMP + '/../..')
from shapes import smooth_path  # noqa: E402

LOW, HIGH = 274., 470.                                                      # the cut ends
ART, VEIN, NERVE = 3.65, 3.9, 3.0
COURSE = {
    'artery': ([[-63, -84, 480], [-65, -74, 455], [-69, -62, 425], [-72.5, -50, 400], [-73.5, -46.5, 375], [-74.5, -46.5, 355], [-77, -48.5, 335], [-81, -51, 318], [-82.5, -53.5, 300], [-82, -55.5, 285], [-81.5, -57, 266]], ART),
    'artery-front': ([[-80.6, -51, 319], [-88, -56, 310], [-97, -67, 301], [-100.5, -76, 290], [-101, -80, 266]], 2.0),
    'vein': ([[-76, -76, 480], [-78, -66, 455], [-80, -53, 425], [-78, -42, 400], [-74, -38.6, 377], [-69.8, -40, 355], [-67.5, -43.5, 335], [-69.5, -47, 316], [-73.5, -50, 300], [-74, -52, 285], [-73.5, -54, 266]], VEIN),
    'vein-front': ([[-69.5, -46.5, 317], [-78, -46, 306], [-90, -51, 300], [-98, -62, 295], [-105, -73, 286], [-106, -78, 266]], 2.1),
    'nerve': ([[-81, -66, 480], [-82, -56, 455], [-81, -44, 425], [-78, -34, 400], [-75, -31, 377], [-73, -32.5, 355], [-74.5, -37, 335], [-79, -41.5, 315], [-82, -44.5, 300], [-82.5, -47, 285], [-82.5, -49, 266]], NERVE)}


def main():
    T = Things()
    Q = np.load(f'{TMP}/hulls.npz')
    T.b['wide'] = (Box(Q['lo'], Q['hi'], 1.), Q['d2'].astype(np.float32))
    S = np.load(f'{TMP}/sheets.npz')
    cover = cKDTree(np.concatenate([S['oblique-popliteal-ligament|v'], S['fibrous-capsule|v']]))
    line, width = {}, {}
    bones = ['femur', 'tibia', 'fibula']
    for k, (p, r) in COURSE.items():
        p = smooth_path(np.array(p, float), 150)
        R = np.full(150, r)
        if k == 'artery':
            R = r - .95 * ease(-p[:, 2], -322, -306)                         # thinner past its fork
        if k == 'vein':
            R = r - 1.3 * ease(-p[:, 2], -326, -306)
        for _ in range(60):                                                  # clear of the bones, of the capsule and of those already laid
            o = R + .8 - T.d(p, bones)
            p = p + T.slope(p, bones, 1.) * (o.clip(0) * .5)[:, None]
            g, j = cover.query(p)
            o = R + .5 - g
            p = p + unit(p - cover.data[j]) * (o.clip(0) * .5)[:, None]
            for m, q in line.items():
                if m.split('-')[0] == k.split('-')[0]:
                    continue
                g, j = cKDTree(q).query(p)
                o = R + width[m][j] + .45 - g
                p = p + unit(p - q[j]) * (o.clip(0) * .55)[:, None]
            p = even(p[:, None], 2)[:, 0]
        line[k], width[k] = p, R
    out = {}
    B = Box((-114, -96, LOW - 4), (-52, -22, HIGH + 4), .42)
    P = B.points().reshape(-1, 3)
    def tube(k, dr=0.):
        q = smooth_path(line[k], 700)
        d, j = cKDTree(q).query(P, workers=3)
        return (d - np.interp(np.linspace(0, 1, 700), np.linspace(0, 1, 150), width[k])[j] - dr).astype(np.float32)
    ends = np.maximum(P[:, 2] - HIGH, LOW - P[:, 2]).astype(np.float32)
    for name, keys, wall in (('popliteal-artery', ('artery', 'artery-front'), .78), ('popliteal-vein', ('vein', 'vein-front'), .55), ('tibial-nerve', ('nerve',), 0)):
        d = tube(keys[0])
        for k in keys[1:]:
            d = least(d, tube(k), 2.2)
        s = np.maximum(d, ends)
        if wall:                                                             # hollow at the cut ends
            hole = np.maximum(d + max(wall, .7), -(ends + 5))
            s = np.maximum(s, -hole)
        v, f = surface(B, s.reshape(B.n), 3)
        out[f'{name}|v'], out[f'{name}|f'] = v, f
        out[f'{name}|in'] = B.at(d.reshape(B.n), v)                           # mm outside the wall: negative inside the hollow
    np.savez(f'{TMP}/vessels.npz', **out, **{f'{k}|line': q for k, q in line.items()})
    for z in (425, 400, 373, 355, 335):
        print(z, *[f"{k} {q[abs(q[:, 2] - z).argmin()].round(1)}" for k, q in line.items() if '-' not in k])
    tib = lambda z: T.d(line['artery'][[abs(line['artery'][:, 2] - z).argmin()]], ['tibia bone'])[0] - ART
    print('artery to tibia at the plateau', tib(371).round(1), 'and 9 lower', tib(362).round(1))
    tree = {k: cKDTree(out[f'{k}|v']) for k in ('popliteal-artery', 'popliteal-vein', 'tibial-nerve')}
    for a, b in (('popliteal-artery', 'popliteal-vein'), ('popliteal-vein', 'tibial-nerve')):
        print(a, 'to', b, tree[a].query(out[f'{b}|v'])[0].min().round(2))
    print('to the capsule', tree['popliteal-artery'].query(cover.data)[0].min().round(2), 'to bone', {k: T.d(out[f'{k}|v'], bones).min().round(2) for k in tree})


if __name__ == '__main__':
    main()
