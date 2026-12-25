"""What the waiting screen shows: a silent film of the character minding her own business, that can be repeated; and one of
her falling asleep, for when nobody came for long: from `asleep_from` on it can be repeated.

Made once per face, so nothing runs on the PC while nobody is talking."""
import hashlib, itertools, json, os, threading
from fractions import Fraction
import av
import cv2
import numpy as np
from . import nvenc
from .timeline import BLEND, FPS, MOTION, _mix


def _decode(j):
    return cv2.imdecode(np.frombuffer(j, np.uint8), 1)


LONG = (14, 30)                                             # seconds of something she goes on with: the film is short, and shows many things


def frames(idle, seconds):
    """A stretch of random life whose last frame leads back into its first."""
    n, t, k, rest = int(seconds * FPS), 0, MOTION, []
    g = idle.path(MOTION + BLEND, lambda: t < n or k is None, long=LONG)       # in the end she begins nothing new
    d = np.abs(idle.t - idle.t[MOTION]).mean(1) + 1000 * idle.busy
    near = np.percentile(d, 10)                             # end where she looks almost as she did at the start
    for t in range(n * 2):
        j, k = next(g)
        if t < n:
            yield j
            continue
        rest.append((j, d[k] if k is not None else np.inf))
        if rest[-1][1] <= near:
            break
    last = min(range(len(rest)), key=lambda i: rest[i][1])             # or at the best moment there was
    yield from (x[0] for x in rest[:last + 1])
    j = rest[last][0]
    for i in range(BLEND):
        yield _mix(j, idle.f[MOTION + i], (i + 1) / (BLEND + 1))      # what comes before the first frame


LEAD = 25                                                   # pictures before she begins to fall asleep


def asleep_from(idle):
    """Milliseconds into the second film."""
    return (min(LEAD, idle.doze[1]) + len(idle.doze[2])) * 1000 // FPS


def sleeping(idle, seconds):
    _, at, c = idle.doze
    yield from idle.f[max(0, at - LEAD):at]
    yield from c
    if idle.sleep:
        for _ in range(max(1, round(seconds * FPS / len(idle.sleep)))):
            yield from idle.sleep


def key(idle):
    h = hashlib.sha256(b"rest7")
    more = [c for _, rounds in idle.stays.values() for _, c in rounds]
    for j in (idle.f[0], idle.f[-1], *(c[len(c) // 2] for _, _, c in idle.acts), *(c[len(c) // 2] for c in more), *(idle.doze[2][-1:] if idle.doze else ())):
        h.update(j)
    return h.hexdigest()[:12]


def what(idle, shown):
    """For every picture of the film: (act or "", which picture of it), so a conversation can go on from there. A picture on the
    way between two is counted to the one it leads to."""
    where = {id(j): ("", k) for k, j in enumerate(idle.f)} | {id(j): (n, k) for n, _, c in idle.acts for k, j in enumerate(c)}
    where |= {id(j): (n, k) for _, rounds in idle.stays.values() for n, c in rounds for k, j in enumerate(c)}
    out = [where.get(i) for i in shown]
    for i in range(len(out) - 2, -1, -1):
        if out[i] is None and out[i + 1]:
            out[i] = (out[i + 1][0], max(0, out[i + 1][1] - 1))
    return [x or ("", MOTION) for x in out]


def moment(path, film, ms):
    """What the film shows `ms` after its beginning, or None when the device has another one than ours (film: its number)."""
    if not (os.path.exists(path + ".map") and os.path.exists(path)) or int(os.path.getmtime(path)) != film:
        return None
    with open(path + ".map") as f:
        m = json.load(f)
    return tuple(m[int(ms * FPS / 1000) % len(m)]) if m else None


ONE = threading.Lock()                                      # two that write one film at a time leave a broken one


def make(idle, path, seconds=150, card=None):
    """Writes `path` unless it already shows this movement, and the one of her sleeping next to it. Returns whether it was written."""
    with ONE:
        return _make(idle, path, seconds, card)


def _make(idle, path, seconds, card):
    mark, k = path + ".key", key(idle)
    if os.path.exists(path) and os.path.exists(mark):
        with open(mark) as f:
            if f.read() == k:
                return False
    card = nvenc.works() if card is None else card
    if idle.doze:
        _write(sleeping(idle, 40), path.replace("rest", "sleep"), card)
        with open(path.replace("rest", "sleep") + ".from", "w") as f:
            f.write(str(asleep_from(idle)))
    shown = []

    def noted():
        for j in frames(idle, seconds):
            shown.append(id(j))
            yield j
    if os.path.exists(path + ".map"):
        os.remove(path + ".map")                                # it belongs to the film before
    _write(noted(), path, card)
    with open(path + ".map", "w") as f:
        json.dump(what(idle, shown), f)
    with open(mark, "w") as f:
        f.write(k)
    return True


def _write(pictures, path, card):
    first = next(pictures)
    h, w = _decode(first).shape[:2]
    with av.open(path + ".tmp", "w", format="mp4", options={"movflags": "+faststart"}) as c:
        if card:                                            # the card's own encoder: seconds instead of minutes
            s = c.add_stream("h264_nvenc", rate=FPS, options={"rc": "constqp", "qp": "25", "preset": "p6", "tune": "hq"})
        else:
            s = c.add_stream("libx264", rate=FPS, options={"crf": "20", "preset": "medium"})
        x = s.codec_context
        x.width, x.height, x.pix_fmt, x.time_base, x.thread_count = w, h, "yuv420p", Fraction(1, FPS), 4
        x.gop_size, x.max_b_frames = 50, 2
        for t, j in enumerate(itertools.chain([first], pictures)):
            f = av.VideoFrame.from_ndarray(_decode(j), "bgr24")
            f.pts, f.time_base = t, Fraction(1, FPS)
            c.mux(s.encode(f))
        c.mux(s.encode())
    os.replace(path + ".tmp", path)
