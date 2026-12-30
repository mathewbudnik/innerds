"""The valve of a lymph vessel, in widths of the vessel (1 = .25 mm in life), after 74 rat vessels [Wi in look.md]: the wall bulges to 1.65 widths
over 5.8 widths of its length; the two cusps are fixed to it along a curve from 0 to 2.4; the middle of their free edge hangs back at 1.4;
open, they leave a slot .65 wide. t runs downstream."""
import numpy as np
BULGE, LONG, FIXED, HANG, SLOT = 1.65, 5.8, 2.4, 1.4, .65
wall = lambda t, bulge=BULGE: .5 * (1 + (bulge - 1) * np.sin(np.pi * np.clip(np.asarray(t, float) / LONG, 0, 1)) ** 2)


def cusp(slot, rows=9, cols=17, bulge=BULGE, end=np.pi):
    """One cusp as a grid of points [from the wall to the free edge, from side to side]: x from side to side, y toward its own wall, t downstream."""
    a = np.linspace(0, end, cols)[None]
    v = np.linspace(0, 1, rows)[:, None]
    s = np.sin(a)
    ta = FIXED * (1 - s ** .75)
    ra = wall(ta, bulge)
    tf = FIXED - (FIXED - HANG) * s ** 1.3
    xf, yf = np.cos(a) * wall(FIXED, bulge), slot / 2 * s ** .8
    x = ra * np.cos(a) * (1 - v) + xf * v
    shut = 1 - slot / SLOT
    y = ra * s * ((1 - v) ** (1 + .9 * shut)) + yf * (1 - (1 - v) ** (1 + .9 * shut))
    t = ta * (1 - v) + tf * v - .42 * shut * np.sin(np.pi * v ** .8) * s
    y = y + .05 * (1 - shut) * np.sin(np.pi * v) * s
    room = np.sqrt(np.maximum((wall(t, bulge) * .995) ** 2 - y ** 2, 0))       # never outside the wall
    return np.stack([np.clip(x, -room, room), y, t], -1)
