"""The four enlarged steps in one go, each with its origin: a small copy of the piece it is taken from, the spot in question lighter, and hair-thin lines from there to the big piece.
Everything in the steps' own frame: middle at 0, seen from -y. parts.py puts them beside the muscle."""
import bundle, fiber, rods, sarcomere
from cells import rounded
from common import *
from sarcomere import circle, gather, sweep
from scipy.spatial import ConvexHull

SMALL = .2                                                                  # the copies: a fifth of the big piece
PLACE = np.array([-62., 0, 178])                                            # the middle of a copy
HAIR = .26
SPECK = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1.]]), np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])


def small(big, store, part, group, thin=.3, bend=.05, membrane=2):
    """The coarse variant of a step, a fifth as large."""
    by = {}
    for s in big.shapes:
        by.setdefault(s['tissue'], []).append(s)
    for t, l in by.items():
        full = lambda k, w: None if any(s[k] is None for s in l) else np.concatenate([s[k] for s in l])
        v, f = join(*[(s['v'], s['f']) for s in l])
        store.add(part, group, t, v * SMALL + PLACE, f, full('second', 1), full('fibre', 3), full('uv', 2), None, thin=thin * {'membrane': membrane, 'store': 2}.get(t, 1), bend=bend)


def upright(o, low, high):
    """A short rod with a many-sided section, both ends closed."""
    m, n = o.mean(0), len(o)
    p = np.array([np.c_[mix(m, o, k), np.full(n, h)] for h, k in ((low, .96), (low + .15, 1), (high - .15, 1), (high, .93))])
    v = np.vstack([p.reshape(-1, 3), [*m, low], [*m, high]])
    i, j = np.arange(n), (np.arange(n) + 1) % n
    f = np.concatenate([rings(p), np.stack([j, i, np.full(n, 4 * n)], 1), np.stack([i + 3 * n, j + 3 * n, np.full(n, 4 * n + 1)], 1)])
    return v, f


def lines(store, part, group, pairs):
    l = [sweep(np.array([a, b], float), circle(4)[None] * HAIR * np.ones((2, 1, 1)), np.repeat(unit(np.subtract(b, a, dtype=float))[None], 2, 0)) for a, b in pairs]
    v, f, w = gather(l)
    store.add(part, group, 'line', v, f)


def beam(store, part, group, spot, front, ends):
    """Two lines from the lower corners of the lighter spot to the edges of the big piece. They start so many mm in front of it that nothing of the copy hides them."""
    lo, hi = spot.min(0), spot.max(0)
    lines(store, part, group, [((lo[0] if e[0] < lo[0] else hi[0], lo[1] - front, lo[2] + .27 * front), e) for e in ends])          # a little higher too: the page looks down on them by 15 degrees


def build(tip):
    """tip: where the lighter bundle of the muscle ends, in this frame."""
    out = Store()
    # one bundle
    b = Store()
    cells, tops = bundle.build(b)
    out.shapes += b.shapes
    lines(out, 'fascicles', 'The bundle, enlarged', [(tip, (-113, -10, 84)), (tip, (-113, -10, -112))])
    # one fiber, and the bundle it is taken from
    f = Store()
    inner = fiber.build(f)
    out.shapes += f.shapes
    c = Store()
    bundle.build(c, fine=False)
    small(c, out, 'fascicles-copy', 'One fiber')
    at = min((i for i in tops if abs(cells[i][0].mean(0)[0] + 12) < 30), key=lambda i: cells[i][0].mean(0)[1])        # one in the front row
    o = rounded(cells[at][0], 2)
    o = (o - o.mean(0)) * 1.05 + o.mean(0)
    v, g = upright(o, -9.5, 9.5)                                            # as long as the piece enlarged: 0.1 mm
    out.add('fascicles-copy', 'One fiber', 'spot', v * SMALL + PLACE, g)
    beam(out, 'fascicles-copy', 'One fiber', v * SMALL + PLACE, 6, [(-96, 0, 74), (96, 0, 74)])
    # a few myofibrils, and the fiber they are taken from
    r = Store()
    rods.build(r)
    out.shapes += r.shapes
    c = Store()
    fiber.build(c, fine=False)
    small(c, out, 'fiber-copy', 'Myofibrils', membrane=.6)                  # finer, or the rods come through it
    at = min(range(len(inner)), key=lambda i: np.hypot(*(inner[i][0].mean(0) - [8, -88])))
    o = rounded(inner[at][0], 2)
    o = (o - o.mean(0)) * 1.12 + o.mean(0) - [0, 1.4]
    v, g = upright(o, 14, 14 + 2 * fiber.STRIPE)
    out.add('fiber-copy', 'Myofibrils', 'spot', v * SMALL + PLACE, g)
    beam(out, 'fiber-copy', 'Myofibrils', v * SMALL + PLACE, 5, [(-76, -10, 100), (76, -10, 100)])
    # one sarcomere, and the rod it is taken from
    s = Store()
    out.pull = sarcomere.build(s)
    out.shapes += s.shapes
    c = Store()
    rods.build(c, fine=False)
    small(c, out, 'myofibrils-copy', 'One sarcomere')
    disc = np.concatenate([k['v'] for k in s.shapes if k['part'] == 'z-discs'])
    ring = [(SPECK[0] * .02 + [x, y, h], SPECK[1]) for h in disc[:, 2].max() * np.array([-1, 1]) for x, y in disc[ConvexHull(disc[:, :2]).vertices, :2]]
    out.add('myofibrils-copy', 'One sarcomere', 'speck', *join(*ring))      # where the sarcomere ends at rest: so the picture keeps its scale at the last stop, and one sees the sarcomere shorten
    c = rods.RODS[2] + [0, -rods.R_ROD + 2.0]
    o = c + np.stack([np.cos(np.arange(10) * .6283) * 4.4, np.sin(np.arange(10) * .6283) * 4.0], 1)
    v, g = upright(o, -rods.SARC + 1.5, -1.0)
    out.add('myofibrils-copy', 'One sarcomere', 'spot', v * SMALL + PLACE, g)
    # they end where the Z disc stands at rest, also when it has moved in: so one sees by how much
    beam(out, 'myofibrils-copy', 'One sarcomere', v * SMALL + PLACE, 2, [(-62, 0, 113), (62, 0, 113)])
    # what holds something clear throws no shade on other parts (models/body/build.py): the kit would let these pieces darken the muscle although they are not there yet
    for part, group in dict.fromkeys((s['part'], s['group']) for s in out.shapes):
        k = next(s for s in out.shapes if s['part'] == part)
        out.add(part, group, 'speck', SPECK[0] * .02 + k['v'][k['f'][0]].mean(0), SPECK[1])
    return out


if __name__ == '__main__':
    import parts
    s = build(parts.there(parts.SHAPE['tip']))
    print(s.pull)
    s.save('steps')
