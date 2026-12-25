"""The video model smears a head that turns fast: for half a second the drawn pictures of a clip have half their fine detail,
and enlarging keeps them that soft. Here a picture that is softer than its clip usually is, while she moves fast, gets its fine
detail raised back to the clip's own. Nothing is invented: only what the picture already has is made stronger."""
import cv2
import numpy as np

MOST = 1.8                      # never more than this much more fine detail: beyond it the smear turns into grit
MOVES = (1.5, 3.5)              # how much she moves from one picture to the next (0-255, small and grey): from where it counts, to where fully


def fine(x):
    """How much fine detail there is where her face is."""
    g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
    n = g.shape[0]
    f = g[int(n * .12):int(n * .62), int(n * .27):int(n * .73)]
    return float(np.abs(f - cv2.GaussianBlur(f, (0, 0), n / 512)).mean())


def moving(xs):
    """How much each picture differs from the one before, where her face is."""
    s = np.stack([cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (192, 192), interpolation=cv2.INTER_AREA) for x in xs]).astype(np.float32)
    return np.concatenate([[0], np.abs(np.diff(s, axis=0))[:, 20:130, 50:142].mean((1, 2))]) if len(xs) > 1 else np.zeros(len(xs))


def gains(detail, moves, most=MOST):
    """For each picture of one clip, how much more fine detail it should have: 1 where it is as sharp as the clip, or stands still."""
    detail, moves = np.asarray(detail, np.float32), np.asarray(moves, np.float32)
    if len(detail) < 12:
        return np.ones(len(detail), np.float32)
    want = np.percentile(detail, 60)
    fast = np.clip((np.maximum(moves, np.roll(moves, -1)) - MOVES[0]) / (MOVES[1] - MOVES[0]), 0, 1)       # a smear is between two pictures
    wide = np.pad(fast, 2, "edge")
    fast = np.max([wide[i:i + len(fast)] for i in range(5)], 0)                                           # and a little before and after
    g = 1 + (np.clip(want / np.maximum(detail, 1e-3), 1, most) - 1) * fast
    wide = np.pad(g, 2, "edge")
    return np.sum([wide[i:i + len(g)] * w for i, w in enumerate((.1, .2, .4, .2, .1))], 0).astype(np.float32)        # no picture alone: that would flicker


def crisp(x, gain):
    """The picture with `gain` times its fine detail. What is only noise stays as small as it was."""
    if gain < 1.04:
        return x
    f = x.astype(np.float32)
    h = f - cv2.GaussianBlur(f, (0, 0), 1.2 * x.shape[0] / 512)
    h *= np.minimum(1, np.abs(h) / 1.2)
    return np.clip(f + (gain - 1) * 1.3 * h, 0, 255).astype(np.uint8)


def crisped(xs):
    """One whole clip of drawn pictures -> the same, with its smeared moments as sharp as the rest of it."""
    g = gains([fine(x) for x in xs], moving(xs))
    return [crisp(x, float(k)) for x, k in zip(xs, g)]
