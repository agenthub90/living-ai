"""Her hands over the live picture: clips of a gesture (gestures.py), cut out of what is behind them, laid over the finished pictures while she
speaks. Only what moves in front of her is taken; her face, her shoulders and the room stay the live ones.
The file (made by bench/hands_make.py): names; for each <name>: at (x, y, w, h in pixels of the finished picture), rgb and alpha as JPEGs in
one row of bytes, and their sizes."""
import cv2
import numpy as np


CROP = (.11, .22, .78)                  # x, y, side of what gestures.py makes, as parts of the portrait: the chest and most of the face


def pack(jpegs):
    return np.frombuffer(b"".join(jpegs), np.uint8), np.array([len(x) for x in jpegs])


MIRROR = {"talk": "shrug"}             # the same movement by her other hand, when she has none of that name
STEP = 90                               # pixels a picture, of a hand on its way in from below the picture or out of it


class Hands:
    def __init__(self, path, side=1536):
        """side: that of the finished picture."""
        z, self.clips, self.side, self.flip = np.load(path), {}, side, set()
        for n in z["names"]:
            n = str(n)
            row = []
            for k in ("rgb", "alpha"):
                b, o = z[f"{n}.{k}"], np.concatenate([[0], np.cumsum(z[f"{n}.{k}.sizes"])])
                row.append([b[o[i]:o[i + 1]] for i in range(len(o) - 1)])
            self.clips[n] = tuple(int(v) for v in z[f"{n}.at"]), *row
        for new, old in MIRROR.items():
            if old in self.clips and new not in self.clips:
                (x, y, w, h), *row = self.clips[old]
                self.clips[new] = (side - x - w, y, w, h), *row
                self.flip.add(new)
        # A clip that begins or ends with her hand already in the picture: it would be there, or gone, at once. It comes in from
        # below and leaves there. For each: how much lower the first picture is shown before it begins, and the last one after.
        ways = {n: (self._way(c, 0), self._way(c, -1)) for n, c in self.clips.items()}
        self.ways, self.tops = {n: (a[0][::-1], b[0]) for n, (a, b) in ways.items()}, {n: (a[1], b[1]) for n, (a, b) in ways.items()}

    def _way(self, clip, i):
        (x, y, w, h), _, alpha = clip
        rows = np.nonzero(cv2.imdecode(alpha[i], 0).max(1) > 40)[0] if alpha else ()
        if not len(rows) or y + h < self.side - 2:          # nothing to see; or an arm that does not go on below the picture
            return [], 0
        need = self.side - y - int(rows[0])
        k = -(-need // STEP) if need > 12 else 0
        return [round(need * j / (k + 1)) for j in range(1, k + 1)], int(rows[0])       # and where her hand begins in it

    @property
    def sizes(self):
        return {n: len(c[1]) + sum(map(len, self.ways[n])) for n, c in self.clips.items()}

    def apply(self, img, name, i):
        """Picture i of the gesture over img, which is changed."""
        if name not in self.clips:
            return img
        (x, y, w, h), rgb, alpha = self.clips[name]
        before, after = self.ways[name]
        i, down, top = i - len(before), 0, 0
        if i < 0:
            i, down, top = 0, before[i], self.tops[name][0]
        elif i >= len(rgb):
            if i - len(rgb) >= len(after):
                return img
            i, down, top = len(rgb) - 1, after[i - len(rgb)], self.tops[name][1]
        a = cv2.imdecode(alpha[i], 0)
        a[:max(0, top - 6)] = 0                             # the faint rest of the cut above her hand would travel with it
        if name in self.flip:
            a = cv2.flip(a, 1)
        y, a = y + down, a[:max(0, min(a.shape[0] - down, img.shape[0] - y - down)), :max(0, img.shape[1] - x)]
        if not a.size or not a.any():
            return img
        ys, xs = np.nonzero(a.max(1))[0], np.nonzero(a.max(0))[0]
        s = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        c = cv2.imdecode(rgb[i], 1)
        c, a = np.ascontiguousarray((cv2.flip(c, 1) if name in self.flip else c)[s]), a[s].astype(np.float32) / 255
        o = img[y + ys[0]:y + ys[-1] + 1, x + xs[0]:x + xs[-1] + 1]
        o[:] = cv2.blendLinear(c, np.ascontiguousarray(o), a, 1 - a)
        return img
