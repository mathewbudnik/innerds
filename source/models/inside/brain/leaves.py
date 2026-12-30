"""How the leaves of the cerebellum lie: sheets that fan out from a bent line between the roots of the two middle peduncles."""
import numpy as np


def fan(x, y, z):
    """The angle of the sheet through each place, and how far it is from the line; mm."""
    side = np.abs(x)
    y0, z0 = 20 - .55 * np.maximum(side - 6, 0) ** .95, -37 - .03 * side
    return np.arctan2(z - z0, y - y0), np.hypot(y - y0, z - z0)


def along(p, n):
    """Which way the leaves run at points of the surface (p, mm) that faces n."""
    d = [fan(*(p + e).T)[0] - fan(*(p - e).T)[0] for e in np.eye(3) * .5]
    t = np.cross(np.stack([(a + np.pi) % (2 * np.pi) - np.pi for a in d], 1), n)
    return t / np.linalg.norm(t, axis=1, keepdims=True).clip(1e-9)
