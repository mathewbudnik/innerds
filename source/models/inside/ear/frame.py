"""What several modules of the ear must agree on, in mm."""
import numpy as np

SPLIT = -.5                                                                  # the plane y where the two halves of the bone part
BONE_FACE = (-31., 17.4, -13.6, 13.6)                                        # x from, to; z from, to: what the picture of the cut bone covers
SIDES = {'cut lateral': ((0, 0), 1, 2), 'cut medial': ((0, 27.2), 1, 2), 'cut back': ((37.8, 0), 0, 2), 'cut below': ((37.8, 27.2), 0, 1)}      # the picture of the other sides: where each has its lower left corner in it, and which two axes it shows
SIDE_LOW, SIDE_SIZE = np.array([-31., -13.2, -13.6]), np.array([37.8 + 48.4, 27.2 + 37.8])      # what the axes start from; the size of the whole picture, in mm
SECTION = (-5.6, 5.6, -2.9, 3.7)                                             # along W and AX of the cochlea (spiral.py): what the picture of its section covers
DRUM = 13.                                                                   # the picture of the drum, square

# the cochlea's own axes
O = np.array([1.788, -3.094, -.516])                                         # a point of the axis, fitted to the cast
AX = np.array([-.4775, -.8785, .0146]) / np.linalg.norm([-.4775, -.8785, .0146])      # from base to tip
U = np.array([-.851, .524, 0])
U -= AX * (U @ AX)
U /= np.linalg.norm(U)
W = np.cross(AX, U)                                                          # straight down, near enough; seen from the front, base to tip runs counterclockwise


def kidney(x, y, long_, high):
    """The outline of the oval window and of the plate in it: nearly straight below, convex above [Gray p. 1040, fig. 918 B]. Below zero inside; x along it, y up."""
    e = x / long_
    return (np.sqrt(e ** 2 + ((y + .42 * e ** 2 - .10) / high) ** 2) - 1) * high
