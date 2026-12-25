"""The part of a generated clip that can be shown. Asked to turn a head, the video model often first throws the whole person out
of the middle of the picture and back, and only then makes the movement that was asked for."""
import cv2
import numpy as np

FAR, FAST = 34, 8               # how unlike its first picture (0-255) a clip may become, and how fast at that


def calm(v, least=14):
    """v from where the last such lurch is over; None when hardly anything is left."""
    g = np.stack([cv2.cvtColor(cv2.resize(np.ascontiguousarray(f), (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in v]).astype(np.float32)
    d, step = np.abs(g - g[0]).mean((1, 2)), np.concatenate([[0], np.abs(np.diff(g, axis=0)).mean((1, 2))])
    far = d > FAR
    wild = [i for i in np.flatnonzero(far) if step[max(0, i - 8):i + 9].max() > FAST]
    if not wild:
        return v
    i = wild[-1] + 1
    while i < len(v) and (d[i] > FAR / 2 or step[i] > FAST / 2):       # she is back and has come to rest
        i += 1
    return v[i:] if len(v) - i >= least else None
