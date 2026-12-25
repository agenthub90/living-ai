"""Her hands over the live picture: clips of a gesture (gestures.py), cut out of what is behind them, laid over the finished pictures while she
speaks. Only what moves in front of her is taken; her face, her shoulders and the room stay the live ones.
The file (made by bench/hands_make.py): names; for each <name>: at (x, y, w, h in pixels of the finished picture), rgb and alpha as JPEGs in
one row of bytes, and their sizes."""
import cv2
import numpy as np


CROP = (.11, .22, .78)                  # x, y, side of what gestures.py makes, as parts of the portrait: the chest and most of the face


def pack(jpegs):
    return np.frombuffer(b"".join(jpegs), np.uint8), np.array([len(x) for x in jpegs])


class Hands:
    def __init__(self, path):
        z, self.clips = np.load(path), {}
        for n in z["names"]:
            n = str(n)
            row = []
            for k in ("rgb", "alpha"):
                b, o = z[f"{n}.{k}"], np.concatenate([[0], np.cumsum(z[f"{n}.{k}.sizes"])])
                row.append([b[o[i]:o[i + 1]] for i in range(len(o) - 1)])
            self.clips[n] = tuple(int(v) for v in z[f"{n}.at"]), *row

    @property
    def sizes(self):
        return {n: len(c[1]) for n, c in self.clips.items()}

    def apply(self, img, name, i):
        """Picture i of the gesture over img, which is changed."""
        if name not in self.clips or not 0 <= i < len(self.clips[name][1]):
            return img
        (x, y, w, h), rgb, alpha = self.clips[name]
        a = cv2.imdecode(alpha[i], 0)
        ys, xs = np.nonzero(a.max(1))[0], np.nonzero(a.max(0))[0]
        if not len(ys):
            return img
        s = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        c, a = cv2.imdecode(rgb[i], 1)[s].astype(np.float32), a[s].astype(np.float32)[..., None] / 255
        o = img[y + ys[0]:y + ys[-1] + 1, x + xs[0]:x + xs[-1] + 1]
        o[:] = (o * (1 - a) + c * a).round().astype(np.uint8)
        return img
