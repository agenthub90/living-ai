"""Makes the avatar's 512 x 512 pictures sharp at three times the size: NVIDIA's Video Super Resolution (nvidia-vfx)
enlarges, and the real details come from the portrait (detail.py).
Runs on Windows from .venv-vfx (scripts/sharpen_setup.ps1): under WSL its driver interface is missing.

stdin/stdout, as service.py: uint32 LE json length, uint32 LE binary length, json, binary.
  -> {"op":"ready"};  {"sizes":[...]} + JPEGs -> {"sizes":[...],"ms":t} + JPEGs of the same moments
  {"op":"face","cut":[x,y,side],"lids":file or null} + the portrait's file -> {"sizes":[],"ms":t}: whose pictures come from now on. cut: the
  part of the portrait that is drawn, in pixels of OUT; {"sizes":[...],"cut":true} are pictures of that part, and come
  back within the portrait. With "lids" (detail.py) her eyes stay sharp, and "blink":[0 or which picture of the blink, ...] says when she blinks
  {"sizes":[...],"own":true}: one whole clip all of her was drawn in; where its drawn blinks smear, her own eyes blink (detail.moments),
  and where a fast move smears all of her, the picture gets its fine detail back (crisp.py)
  "hands": a file of gestures (hands.py) or null; "hand":[null or [name, which picture of it], ...] lays them over the finished pictures
"""
import ctypes, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
import cupy as cp
import cv2
import numpy as np
from nvvfx import VideoSuperRes as V
from crisp import crisped
from detail import Detail, moments, unstriped
from hands import Hands

SIDE, SMALL, OUT = 512, 384, 1536
CUT = {SIDE: 1024, SMALL: 1152}         # how large a drawn part is made, before it is put in its place
# a renderer short of time sends SMALL pictures; anything else comes to SIDE


def effect(level, side):
    v = V(quality=V.QualityLevel[level])
    v.output_width = v.output_height = side
    v.load()
    return v


def main(rx, tx, clean="DEBLUR_ULTRA", much=.5):
    fx = {n: (effect(clean, n), effect("HIGH", OUT)) for n in (SIDE, SMALL)}
    cuts = {n: effect("HIGH", m) for n, m in CUT.items()}
    pool, face, part, hands, tail = ThreadPoolExecutor(8), None, None, None, 0.0

    def read(j, face, drawn=False):
        x = cv2.imdecode(np.frombuffer(j, np.uint8), 1)
        if drawn:
            x = unstriped(x)
        if x.shape[0] != x.shape[1] or x.shape[0] not in fx:
            x = cv2.resize(x, (SIDE, SIDE), interpolation=cv2.INTER_CUBIC if x.shape[0] < SIDE else cv2.INTER_AREA)
        return x, face, face and face.look(x)

    def one(x, face=None, seen=None, eyes=None):
        a, b = fx[x.shape[0]]
        x = cp.ascontiguousarray(cp.asarray(x)[..., ::-1].transpose(2, 0, 1).astype(cp.float32) / 255)
        if seen is None:                                         # without a portrait, sharpening has to do
            x = x + (cp.from_dlpack(a.run(x).image) - x) * much  # all of it draws halos round the hair
            x = cp.ascontiguousarray(x.clip(0, 1))
        y = cp.from_dlpack((cuts[x.shape[1]] if face and face is part else b).run(x).image)
        if seen is not None:
            out = cp.asnumpy(face.give(y, seen))
            return out if eyes is None else face.lids.apply(out, face.at, seen[2][0], *eyes)
        return cp.asnumpy(cp.ascontiguousarray((y.clip(0, 1) * 255 + .5).astype(cp.uint8).transpose(1, 2, 0)[..., ::-1]))

    def pack(x, hand=None):
        if hand and hands:
            hands.apply(x, *hand)
        return cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def steps(seen, blink, tail):
        """For every picture: which eyes of hers, and how much of them. Drawn ones that are bad for a moment are replaced from a
        little before to a little after. tail: how much the last picture before these had, it fades from there."""
        bad = np.array([1 - s[2][1] for s in seen], np.float32)
        near = np.max([np.pad(bad, 3, "edge")[i:i + len(bad)] for i in range(1, 6)], 0)
        soft = np.pad(near.clip(0, 1), 1, "edge")
        soft = (soft[:-2] + 2 * soft[1:-1] + soft[2:]) / 4
        much = np.maximum(np.minimum(1, 3 * soft), tail - .2 * np.arange(1, len(soft) + 1))
        return [(int(b), 1.0 if b else float(m)) for b, m in zip(blink, much)]

    def send(d, blob=b""):
        j = json.dumps(d).encode()
        tx.write(struct.pack("<II", len(j), len(blob)) + j + blob)
        tx.flush()

    for side in fx:
        one(np.zeros((side, side, 3), np.uint8))
    send({"op": "ready"})
    while len(h := rx.read(8)) == 8:
        nj, nb = struct.unpack("<II", h)
        m, blob, t, o = json.loads(rx.read(nj)), rx.read(nb), time.time(), 0
        if m.get("op") == "face":
            p = cv2.imdecode(np.frombuffer(blob, np.uint8), 1)
            p = None if p is None or p.shape[0] != p.shape[1] else p
            face, part = None if p is None else Detail(p, OUT, lids=m.get("cut") and m.get("lids")), None if p is None or not m.get("cut") else Detail(p, OUT, cut=m["cut"], lids=m.get("lids"))
            hands = Hands(m["hands"], OUT) if m.get("hands") else None
            send({"sizes": [], "ms": round((time.time() - t) * 1000), "blink": len(part.lids) if part and part.lids else 0, "hands": hands.sizes if hands else {}})
            continue
        js = []
        for n in m["sizes"]:
            js.append(blob[o:o + n])
            o += n
        xs = list(pool.map(lambda j: read(j, part if m.get("cut") else face, not m.get("own")), js))
        if m.get("own"):                                             # a head that turns fast comes smeared from the video model (crisp.py);
            xs = [(y, *x[1:]) for y, x in zip(crisped([x[0] for x in xs]), xs)]      # she was looked at as she was drawn
        if m.get("cut") and part and part.lids:
            es = steps([x[2] for x in xs], m.get("blink") or [0] * len(xs), tail)
            xs, tail = [(*x, e) for x, e in zip(xs, es)], es[-1][1] if es else 0.0
        elif m.get("own") and face and face.lids:
            es = moments([x[2][2][1] for x in xs], [float(np.abs(x[2][2][0][0]).max()) for x in xs], len(face.lids), face.lids.reach)
            xs = [(*x, e) for x, e in zip(xs, es)]
        out = [f.result() for f in [pool.submit(pack, one(*x), h) for x, h in zip(xs, m.get("hand") or [None] * len(xs))]]
        send({"sizes": [len(x) for x in out], "ms": round((time.time() - t) * 1000)}, b"".join(out))


if __name__ == "__main__":
    if os.environ.get("LIVING_AI_FIRST"):
        k = ctypes.WinDLL("kernel32")
        k.SetPriorityClass(ctypes.c_void_p(-1), 0x8000)
    tx = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                       # anything a library prints goes to the log
    main(sys.stdin.buffer, tx, *sys.argv[1:])
