"""What the steps of the brain share for triangle meshes. Lengths in mm."""
import json, os, subprocess
import numpy as np
from scipy.sparse import coo_matrix

HERE = os.path.dirname(os.path.abspath(__file__))


def edges(f):
    return np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])


def normals(v, f):
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.stack([np.bincount(f.ravel(), weights=np.repeat(n[:, k], 3), minlength=len(v)) for k in range(3)], 1)
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)


def neighbours(n, e):
    """The matrix that takes the mean over the points joined by some edges, and how many there are."""
    e = np.unique(np.sort(e, 1), axis=0)
    a = coo_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(n, n)).tocsr()
    count = np.asarray(a.sum(1)).ravel()
    return a.multiply(1 / count.clip(1)[:, None]).tocsr(), count


def used(v, f, *more):
    """Only the points that the triangles use."""
    keep, g = np.unique(f, return_inverse=True)
    return v[keep], g.reshape(-1, 3), *(None if m is None else m[keep] for m in more)


def thin(name, v, n, sheets, lock, error, bend):
    """Thin several sheets over the same points. error and bend: one number, or one for each sheet."""
    at = f'{HERE}/tmp/{name}'
    f = np.concatenate(sheets)
    v.astype('<f4').tofile(f'{at}.v.bin'); n.astype('<f4').tofile(f'{at}.n.bin'); f.astype('<u4').tofile(f'{at}.f.bin'); lock.astype(np.uint8).tofile(f'{at}.lock.bin')
    start = np.concatenate([[0], np.cumsum([len(s) for s in sheets])])
    error, bend = np.broadcast_to(error, len(sheets)), np.broadcast_to(bend, len(sheets))
    json.dump([{'from': int(a), 'count': len(s), 'error': float(e), 'bend': float(b)} for a, s, e, b in zip(start, sheets, error, bend)], open(f'{at}.json', 'w'))
    print(subprocess.run(['node', f'{HERE}/thin.mjs', name], check=True, capture_output=True, text=True).stdout.strip(), flush=True)
    g, count = np.fromfile(f'{at}.f2.bin', '<u4').reshape(-1, 3).astype(int), json.load(open(f'{at}.f2.json'))
    for end in ('v.bin', 'n.bin', 'f.bin', 'lock.bin', 'json', 'f2.bin', 'f2.json'):
        os.remove(f'{at}.{end}')
    return np.split(g, np.cumsum(count)[:-1])
