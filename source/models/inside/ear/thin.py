"""Thin several pieces of one surface together. simplify.mjs takes every piece by itself, and then the borders between two pieces gape. Here the pieces
of one surface go through as one, so that both sides of a border keep the same points; `lock` then tells simplify.mjs to leave those as they are."""
import os, subprocess, tempfile
import numpy as np


def together(pieces, most, bend=.05, still=None):
    """pieces: [(v, f, n)], whose borders share their points exactly, in mm; `still` marks the points (all pieces in a row) that stay. Gives back [(points that stay, triangles, lock)] for each piece."""
    at = np.concatenate([[0], np.cumsum([len(p[0]) for p in pieces])])
    v = np.vstack([p[0] for p in pieces]).astype('<f4')
    f = np.vstack([p[1] + a for p, a in zip(pieces, at)])
    with tempfile.TemporaryDirectory() as d:
        v.tofile(f'{d}/v.bin')
        np.vstack([p[2] for p in pieces]).astype('<f4').tofile(f'{d}/n.bin')
        f.astype('<u4').tofile(f'{d}/f.bin')
        (np.zeros(len(v), np.uint8) if still is None else still.astype(np.uint8)).tofile(f'{d}/still.bin')
        subprocess.run(['node', f'{os.path.dirname(os.path.abspath(__file__))}/thin.mjs', d, str(most), str(bend)], check=True)
        f = np.fromfile(f'{d}/out.bin', '<u4').reshape(-1, 3).astype(np.int64)
    used = np.unique(f)
    _, place, count = np.unique(v[used], axis=0, return_inverse=True, return_counts=True)
    shared = np.zeros(len(v), bool)
    shared[used] = count[place.ravel()] > 1
    out = []
    for a, b in zip(at[:-1], at[1:]):
        mine = f[(f[:, 0] >= a) & (f[:, 0] < b)]
        keep, back = np.unique(mine, return_inverse=True)
        out.append((keep - a, back.reshape(-1, 3), shared[keep].astype(np.float32)))
    return out
