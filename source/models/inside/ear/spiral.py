"""The cochlea by rule: where the shelf runs and how high and wide the ducts are, turn by turn. Read from the cast of OpenEar
ZETA for the first one and a half turns; above that the scan blurs, so the rest is closed by hand to 2 3/4 turns (Gray p. 1050).
Local axes of a cross section: rho outward from the axis, zeta along it toward the tip; and in the tube itself `al` outward
along the line of the shelf and `be` toward the tip, from its middle. All in mm."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from frame import AX, O, U, W

START = np.radians(5)
TURNS = 2.75
# turn: middle of the line of the shelf (rho, zeta), half the width, tilt in degrees, height above and below the line, how much farther inward the lower half reaches
TABLE = np.array([
    [-.05, 5.30, -1.10, .95, 34, 1.30, 1.75, .60], [0, 5.00, -1.00, .93, 28, 1.25, 1.70, .58], [.0625, 4.50, -.90, .93, 18, 1.17, 1.58, .55], [.125, 4.00, -.85, .90, 5, 1.00, 1.40, .50],
    [.1875, 3.64, -.93, .88, -7, .95, 1.24, .40], [.25, 3.36, -1.06, .87, -10, .97, 1.04, .34], [.375, 3.02, -.73, .76, -10, .90, 1.06, .24], [.5, 2.64, -.42, .70, -6, .95, .98, .24],
    [.625, 2.30, -.37, .76, -6, .97, .96, .26], [.75, 1.92, -.30, .80, -8, .98, 1.00, .14], [.875, 1.76, -.08, .83, -5, .98, 1.00, .10], [1, 1.54, .06, .80, 3, .98, .86, .08],
    [1.125, 1.38, .12, .78, 2, .98, .74, .06], [1.25, 1.30, .28, .72, 0, .94, .70, .04], [1.375, 1.22, .55, .62, -6, .78, .68, .04], [1.5, 1.10, .86, .54, -8, .62, .62, .04],
    [1.625, 1.00, 1.10, .50, -8, .54, .52, .04], [1.75, .92, 1.28, .47, -6, .48, .45, .04], [2, .80, 1.58, .43, -4, .43, .38, .04], [2.25, .69, 1.82, .39, -2, .39, .34, .03],
    [2.5, .58, 2.05, .35, 0, .35, .30, .03], [2.75, .47, 2.26, .31, 0, .31, .27, .02], [2.85, .43, 2.34, .30, 0, .30, .26, .02]])
_rule = PchipInterpolator(TABLE[:, 0], TABLE[:, 1:])


def shape(turn):
    """rho, zeta, half, tilt (radians), up, low, reach at a turn."""
    out = _rule(np.clip(turn, TABLE[0, 0], TABLE[-1, 0]))
    out[..., 3] = np.radians(out[..., 3])
    return np.moveaxis(out, -1, 0)


def outward(turn):
    a = START + 2 * np.pi * np.asarray(turn, float)
    return np.cos(a)[..., None] * U + np.sin(a)[..., None] * W


def spot(turn, al, be):
    """The point `al`, `be` of the cross section at a turn."""
    rho, zeta, _, tilt, *_ = shape(turn)
    al, be = np.asarray(al, float), np.asarray(be, float)
    return O + (rho + al * np.cos(tilt) - be * np.sin(tilt))[..., None] * outward(turn) + (zeta + al * np.sin(tilt) + be * np.cos(tilt))[..., None] * AX


def locate(p, first=-.05, last=TURNS):
    """For points: the turn whose cross section they lie nearest to, and where in it (al, be)."""
    r = np.asarray(p, float) - O
    turn0 = (np.arctan2(r @ W, r @ U) - START) / 2 / np.pi
    rho0, zeta0 = np.hypot(r @ U, r @ W), r @ AX
    best = np.full(rho0.shape, 1e9)
    turn, al, be = np.zeros_like(best), np.zeros_like(best), np.zeros_like(best)
    for k in range(-1, 4):
        t = turn0 + k
        c = np.clip(t, first, last)
        rho, zeta, half, tilt, up, low, _ = shape(c)
        off = 2 * np.pi * (t - c)
        x, y = rho0 * np.cos(off) - rho, zeta0 - zeta
        a, b = x * np.cos(tilt) + y * np.sin(tilt), -x * np.sin(tilt) + y * np.cos(tilt)
        d = np.where(abs(off) < 2.2, np.hypot(np.hypot(a / half, b / np.where(b > 0, up, low)), rho0 * np.sin(np.clip(off, -1.57, 1.57)) / half), 1e9)
        new = d < best
        best, turn, al, be = np.where(new, d, best), np.where(new, t, turn), np.where(new, a, al), np.where(new, b, be)
    return turn, al, be


def tube(turn, al, be, power=2.5):
    """Below zero inside the round bony tube that holds all three ducts; about the distance to its wall in mm."""
    rho, _, half, _, up, low, reach = shape(turn)
    wide, tall = np.where((be < 0) & (al < 0), half + reach, half), np.where(be > 0, up, low)
    beyond = np.maximum(turn - TURNS, 0) * 2 * np.pi * rho
    q = ((abs(al) / wide) ** power + (abs(be) / tall) ** power + (beyond / half) ** power) ** (1 / power)
    return (q - 1) * np.minimum(wide, tall)
