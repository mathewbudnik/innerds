"""Step 1: the shapes we start from, in mm, in the body's frame. Writes tmp/raw.npz.

BodyParts3D: right femur, tibia, fibula and popliteal vessels. Our own finished piece models/body/joints-lower: menisci and ligaments.
Our nerves (models/body/nerves): the right tibial nerve. Human Reference Atlas: its right knee, each bone laid over ours (turned, moved
and scaled to fit), for the patella and as a guide to where cartilage begins and ends."""
import glob, sys
import numpy as np
from scipy.spatial import cKDTree
from mesh import ROOT, TMP

sys.path[:0] = [f'{ROOT}/tools', f'{ROOT}/models/body/joints-lower']
import bp3d, glb  # noqa: E402


def weld(v, f, d=.02):
    key, at = np.unique(np.round(v / d).astype(np.int64), axis=0, return_inverse=True)
    f = at.ravel()[f]
    return key * d, f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]


def on(v, f, n, seed=0):
    """n points spread evenly over a surface, and which way it faces there."""
    r = np.random.default_rng(seed)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    w = np.cross(b - a, c - a)
    s = np.linalg.norm(w, axis=1)
    k = r.choice(len(f), n, p=s / s.sum())
    u, t = r.random(n), r.random(n)
    u, t = np.where(u + t > 1, 1 - u, u), np.where(u + t > 1, 1 - t, t)
    return a[k] + u[:, None] * (b - a)[k] + t[:, None] * (c - a)[k], w[k] / s[k, None].clip(1e-9)


def lay_over(src, dst, scale, start=None, rounds=60, keep=.85):
    """Turn, move and scale the first cloud (points, facing) until it lies on the second."""
    p, q = src[0], dst[0]
    R, t = np.eye(3), (q.mean(0) - scale * p.mean(0) if start is None else start)
    tree = cKDTree(q)
    for i in range(rounds):
        x = scale * p @ R.T + t
        d, j = tree.query(x)
        ok = ((src[1] @ R.T * dst[1][j]).sum(1) > .5)
        ok &= d < np.quantile(d[ok], keep)
        a, b = p[ok], q[j[ok]]
        A, B = a - a.mean(0), b - b.mean(0)
        U, S, Vt = np.linalg.svd(B.T @ A)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ D @ Vt
        scale = (S * np.diag(D)).sum() / (A ** 2).sum()
        t = b.mean(0) - scale * R @ a.mean(0)
    x = scale * p @ R.T + t
    return R, t, scale, tree.query(x)[0]


def main():
    out = {}
    for key, name in (('femur', 'Right femur'), ('tibia', 'Right tibia'), ('fibula', 'Right fibula'), ('patella', 'Right patella'), ('artery', 'Right popliteal artery'), ('vein', 'Right popliteal vein'), ('atibial', 'Right anterior tibial artery'), ('ptibial', 'Right posterior tibial artery'), ('ptibialv', 'Right posterior tibial vein'), ('popliteus', 'Right popliteus')):
        v, f = bp3d.arrays(bp3d.find(name))
        out[key + '|v'], out[key + '|f'] = weld(v * 1000, f)
    for n, e, v, f in glb.meshes(f'{ROOT}/models/body/joints-lower/joints-lower.glb'):
        if n in ('right-knee-menisci', 'right-cruciate-ligaments', 'right-knee-collateral-ligaments', 'right-patellar-ligament'):
            out[n[6:] + '|v'], out[n[6:] + '|f'] = weld(v * 1000, f)
    for n, e, v, f in glb.meshes(f'{ROOT}/models/body/nerves/nerves.glb'):
        if 'right-tibial-nerve' in (n, e.get('part')):
            out['nerve|v'], out['nerve|f'] = weld(v * 1000, f)
    hra = {n[5:]: (v * 1000, f) for n, e, v, f in glb.meshes(glob.glob(f'{ROOT}/research/body/atlas/knee-male-right/*.glb')[0])}
    for bone, near in (('femur', 62), ('tibia', 70)):
        v, f = out[bone + '|v'], out[bone + '|f']
        hv, hf = hra[bone + '_R']
        end = (lambda q, z: q[2] < z) if bone == 'femur' else (lambda q, z: q[2] > z)
        a = on(v, f, 200000)
        lo = v[:, 2].min() + near if bone == 'femur' else v[:, 2].max() - near
        m = a[0][:, 2] < lo if bone == 'femur' else a[0][:, 2] > lo
        a = a[0][m][:30000], a[1][m][:30000]
        b = on(hv, hf, 200000)
        lo = hv[:, 2].min() + near / .9 if bone == 'femur' else hv[:, 2].max() - near / .9
        m = b[0][:, 2] < lo if bone == 'femur' else b[0][:, 2] > lo
        b = b[0][m][:12000], b[1][m][:12000]
        R, t, s, d = lay_over(b, a, .9)
        print(bone, 'scale', round(s, 3), 'apart', np.quantile(d, [.5, .95]).round(2))
        for n, (hv, hf) in hra.items():
            if (bone == 'femur') != (n.startswith(('tibia', 'fibula', 'meniscus'))) and not n.startswith('patella_R'):
                out[f'h:{n}|v'], out[f'h:{n}|f'] = s * hv @ R.T + t, hf
        if bone == 'femur':
            hv, hf = hra['patella_R']
            out['h:patella_R|v'], out['h:patella_R|f'] = s * hv @ R.T + t, hf
            out['patella-scale'] = s
    for k, x in out.items():
        if k.endswith('|v'):
            print(f'{k:60}', len(out[k[:-1] + 'f']), x.min(0).round(), x.max(0).round())
    np.savez(f'{TMP}/raw.npz', **out)


if __name__ == "__main__":
    main()
