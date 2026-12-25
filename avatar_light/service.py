"""The light way of drawing, for a computer without a strong graphics card: her prepared pictures, and in them only the mouth moves with the
voice. Runs on Windows as a child of the backend, on any graphics chip (DirectML) or on the processor; same messages as avatar_service/service.py:
  {"op":"avatar"}                    -> {"op":"avatar_ok","sizes":[...],"acts":[[name,at,n]]} + the waiting pictures, then those of the acts
  {"op":"gen","idle":k,"more":m} + s16le 16 kHz audio (15360 samples = 24 pictures, then m that follow, if they are known: up to 220 ms count)
                                     k: start talking from waiting picture k; null: go on -> {"op":"chunk","ms":t,"sizes":[...]} + JPEGs
The models: hear.onnx (HuBERT large) and mouth.onnx (wav2lipLS 192, twelve pictures at once).
"""
import argparse, io, json, logging, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, onnxruntime as ort

log = logging.getLogger("light")
CHUNK, SPF, R, AT_ONCE = 24, 640, 192, 12
PAST, MORE = 16 * SPF, 6 * SPF                  # what is heard before and after the chunk
SLOW = .028                                     # seconds a mouth may take: slower, and every second one is drawn, the others lie between two
soft = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)


class Models:
    def __init__(self, folder, device):
        self.folder = folder
        ways, best = [device] if device else ["0", "1", "cpu"], None
        sound, face = np.zeros((AT_ONCE, 10, 1024), np.float32), np.zeros((AT_ONCE, 6, R, R), np.float32)
        for w in ways:                          # measured, not guessed: the first chip is not always the quick one
            try:
                s = self.open("mouth", w)
                s.run(None, {"sound": sound, "face": face})
                t = time.perf_counter()
                for _ in range(2):
                    s.run(None, {"sound": sound, "face": face})
                t = (time.perf_counter() - t) / 2 / AT_ONCE
            except Exception as e:
                log.info("not on %s: %s", w, str(e)[:160])
                continue
            log.info("%s: %.1f ms a mouth", w, t * 1000)
            if best is None or t < best[0]:
                best = t, w, s
            if t < .012:
                break
        if best is None:
            raise RuntimeError("the light engine runs on nothing here")
        self.took, self.way, self.mouth = best
        self.hear = self.open("hear", self.way)
        self.half = self.took > SLOW

    def open(self, name, way):
        o = ort.SessionOptions()
        o.log_severity_level, o.intra_op_num_threads = 3, min(8, max(2, (os.cpu_count() or 4) // 2))
        if way != "cpu":
            o.enable_mem_pattern = False
        return ort.InferenceSession(os.path.join(self.folder, name + ".onnx"), o, providers=["CPUExecutionProvider"] if way == "cpu" else
                                    [("DmlExecutionProvider", {"device_id": int(way)}), "CPUExecutionProvider"])


class Mouth:
    """Her pictures, and where the mouth is in them."""
    def __init__(self, folder):
        z = np.load(os.path.join(folder, "pictures.npz"))
        o, d = np.concatenate([[0], np.cumsum(z["sizes"])]), z["data"]
        self.j, self.acts = [d[o[i]:o[i + 1]].tobytes() for i in range(len(o) - 1)], json.loads(str(z["acts"]))
        m = np.load(os.path.join(folder, "marks.npz"))
        self.box, self.like, self.n = m["box"], m["like"].astype(np.float32), len(m["box"])
        self.jaw, self.lips, self.nose, self.cheeks = (m[k].astype(np.float32) for k in ("jaw", "lips", "nose", "cheeks"))
        self.edge = np.ones((R, R), np.float32)
        self.edge[:3] = self.edge[-3:] = self.edge[:, :3] = self.edge[:, -3:] = 0
        self.edge = soft(self.edge, 2) ** 2

    def cut(self, i):
        x = cv2.imdecode(np.frombuffer(self.j[i], np.uint8), 1)
        a, b, c, d = self.box[i]
        return x, cv2.resize(x[a:b, c:d], (R, R), interpolation=cv2.INTER_AREA).astype(np.float32)

    def shapes(self, i):
        """What of the drawn square is used (the lower face), and where the lips and the chin under them move."""
        a, b, c, d = self.box[i]
        to = lambda q: (q - (c, a)) * (R / (d - c), R / (b - a))
        nose, jaw, lips, cheeks = (to(q[i]) for q in (self.nose, self.jaw, self.lips, self.cheeks))
        h = jaw[10, 1] - nose[1]
        jaw[:, 1] += (1 - np.abs(np.linspace(-1, 1, len(jaw)))) * .10 * h
        jaw = nose + (jaw - nose) * (.93, 1)
        up = np.array([[cheeks[1, 0], nose[1] - .35 * h], [nose[0], nose[1] + .02 * h], [cheeks[0, 0], nose[1] - .35 * h]])
        m, n = np.zeros((R, R), np.float32), np.zeros((R, R), np.float32)
        cv2.fillPoly(m, [np.vstack([jaw[2:-2], up]).round().astype(np.int32)], 1)
        lips = lips.mean(0) + (lips - lips.mean(0)) * (1.2, 1.9) + (0, .06 * h)
        cv2.fillPoly(n, [lips.round().astype(np.int32)], 1)
        return soft(m, 3.5) * self.edge, soft(n, 3)

    def lay(self, i, x, small, pic, much=1.0):
        """The drawn mouth into picture i, in its colours, with the grain of the skin where the skin only moves along."""
        a, b, c, d = self.box[i]
        cut, (m, lips) = x[a:b, c:d].astype(np.float32), self.shapes(i)
        w = np.clip(1 - soft(lips, 2) * 1.6, 0, 1) ** 2 + 1e-3
        w[:2] = w[-2:] = 1e-3
        w = w * np.clip(soft(m, 6) * 3, 0, 1) + 1e-4
        q = lambda v: cv2.resize(v, (R // 4, R // 4), interpolation=cv2.INTER_AREA)         # a wide blur, so small is enough
        off = soft(q((small - pic) * w[..., None]), 6.5) / soft(q(w), 6.5)[..., None]
        big = lambda v, how=cv2.INTER_LINEAR: cv2.resize(v, (d - c, b - a), interpolation=how)
        y = big(pic, cv2.INTER_LANCZOS4) + big(off)
        y += .45 * (y - soft(y, 1.8))
        y += (cut - soft(cut, 2.2)) * (1 - np.clip(big(lips) * 1.6, 0, 1))[..., None] * .8
        k = (big(m) * much).clip(0, 1)[..., None]
        x[a:b, c:d] = (cut * (1 - k) + y * k).clip(0, 255)
        return cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


class Light:
    def __init__(self, models, folder):
        self.m, self.her = Models(models, os.environ.get("LIVING_AI_LIGHT")), Mouth(folder)
        self.pool = ThreadPoolExecutor(min(6, max(2, (os.cpu_count() or 4) // 2)))
        self.at, self.step, self.past, self.told, self.held = 0, 1, np.zeros(PAST, np.float32), 0, None

    def path(self, n):
        """The next n waiting pictures: on to the end, and back again."""
        out = []
        for _ in range(n):
            out.append(self.at)
            if not 0 <= self.at + self.step < self.her.n:
                self.step = -self.step
            self.at += self.step
        return out

    def sound(self, x):
        """What is heard, ten steps of 20 ms for each picture."""
        s = x[x != 0]                           # as loud as the voice, not as the pauses
        y = np.concatenate([x / max(.02, float(np.sqrt((s**2).mean())) if len(s) else 1), np.zeros(80, np.float32)])
        f = self.m.hear.run(None, {"wave": y[None].astype(np.float32)})[0][0]
        k = PAST // 320 + 1
        return np.stack([f[k + 2 * i:k + 2 * i + 10] for i in range(CHUNK)])

    def gen(self, idle, pcm, more=()):
        if idle is not None:
            self.at, self.step, self.past, self.told, self.held = min(idle, self.her.n - 1), 1, np.zeros(PAST, np.float32), 0, None
        ids = self.path(CHUNK)
        after = np.zeros(MORE, np.float32)
        after[:len(more[:MORE])] = more[:MORE]
        ears = self.pool.submit(self.sound, np.concatenate([self.past, pcm, after]))
        cuts = list(self.pool.map(self.her.cut, ids))
        ears, self.past = ears.result(), np.concatenate([self.past, pcm])[-PAST:]
        want = range(1, CHUNK, 2) if self.m.half else range(CHUNK)
        faces = np.stack([cuts[i][1] for i in want]).transpose(0, 3, 1, 2)
        like, out = np.broadcast_to(self.her.like.transpose(2, 0, 1), faces.shape), {}
        hidden = faces.copy()
        hidden[:, :, R // 2:] = 0
        for a in range(0, len(want), AT_ONCE):
            y = self.m.mouth.run(None, {"sound": ears[list(want)[a:a + AT_ONCE]], "face": (np.concatenate([hidden, like], 1)[a:a + AT_ONCE] / 255).astype(np.float32)})[0]
            for i, p in zip(list(want)[a:], (y * 255).clip(0, 255).transpose(0, 2, 3, 1).astype(np.float32)):
                out[i] = p
        if self.m.half:                         # between two mouths, each against its own picture
            before = self.held if self.held is not None else out[1] - cuts[1][1]
            for i in range(0, CHUNK, 2):
                now = out[i + 1] - cuts[i + 1][1]
                out[i], before = cuts[i][1] + (before + now) / 2, now
            self.held = before
        much, self.told = [min(1.0, (self.told + i + 1) / 4) for i in range(CHUNK)], self.told + CHUNK
        return list(self.pool.map(lambda i: self.her.lay(ids[i], cuts[i][0], cuts[i][1], out[i], much[i]), range(CHUNK)))


def main(a, rx, tx):
    def send(d, blob=b""):
        j = json.dumps(d).encode()
        tx.write(struct.pack("<II", len(j), len(blob)) + j + blob)
        tx.flush()
    r = Light(a.models, a.pictures)
    r.gen(9, np.zeros(CHUNK * SPF, np.float32))
    t = time.time()
    r.gen(9, np.zeros(CHUNK * SPF, np.float32))
    log.info("on %s, %.1f ms a mouth, %s; %.2f s a chunk", r.m.way, r.m.took * 1000, "every second one" if r.m.half else "every one", time.time() - t)
    send({"op": "ready", "fps": 25, "chunk": CHUNK, "way": r.m.way, "half": r.m.half})
    while len(h := rx.read(8)) == 8:
        nj, nb = struct.unpack("<II", h)
        m, blob, t = json.loads(rx.read(nj)), rx.read(nb), time.time()
        try:
            if m["op"] == "gen":
                x = np.frombuffer(blob, "<i2").astype(np.float32) / 32768
                if len(x) != CHUNK * SPF + m.get("more", 0):
                    raise ValueError("wrong audio length")
                j, d = r.gen(m["idle"], x[:CHUNK * SPF], x[CHUNK * SPF:]), {"op": "chunk"}
            elif m["op"] == "avatar":
                j, d = r.her.j, {"op": "avatar_ok", "acts": r.her.acts}
            else:                               # "awake": nothing sleeps here
                j, d = [], {"op": m["op"] + "_ok"}
            send(d | {"sizes": [len(x) for x in j], "ms": round((time.time() - t) * 1000)}, b"".join(j))
        except Exception as e:
            log.exception("request failed")
            send({"op": "error", "error": repr(e)})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--models", default="models/light")
    p.add_argument("--pictures", default="data/light")
    tx = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    main(p.parse_args(), sys.stdin.buffer, tx)
