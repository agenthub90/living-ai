"""The output clock. Audio and video leave through one 25 fps pacer, so they cannot drift apart.

While nobody talks, prepared idle movement is shown and the GPU rests. Speech is rendered in chunks that
continue from the exact idle frame that will be on screen when they are ready. After speech (or a barge-in)
the picture melts within a few frames into the most similar idle moment.

Left alone for a while (`free`), the character minds her own business: at random moments a prepared clip is
played (a look around, reading, a sip of coffee). Each begins and ends on one idle frame. Addressed in the
middle of one, she finishes it the shortest natural way (the book goes down, the mug is put away), looks at the user and
nods. While an answer is being thought of (`thinking`) she thinks: a hand at the chin, a note on paper, for as long as it
takes. Alone for long (`tired`) she falls asleep, and wakes up when somebody turns to her.

Some things she goes on with for long (reading, writing): clips called `read~1`, `read~2` begin and end on one picture in the
middle of `read`, and are shown there one after the other, in any order, for as long as `LONG` says.

A conversation that begins on the waiting screen goes on from the very picture of its film (`set_idle(at=...)`), and she
notices the user only once the phone shows the live picture (`seen`)."""
from __future__ import annotations
import asyncio, logging, random, threading, time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
import cv2
import numpy as np
from .trace import note

log = logging.getLogger("timeline")
FPS, OUT_SR, OUT_SPF, SR16, SPF16 = 25, 48000, 1920, 16000, 640


def resample(x, a, b):
    """Band-limited enough for speech: windowed-sinc through FFT, whole buffer at once."""
    if a == b or not len(x):
        return x.astype(np.float32)
    n = int(round(len(x) * b / a))
    pad = a // 50                                   # avoid wrap-around ringing at the edges
    y = np.concatenate([np.zeros(pad, np.float32), x, np.zeros(pad, np.float32)])
    m = int(round(len(y) * b / a))
    f = np.fft.rfft(y)
    g = np.zeros(m // 2 + 1, f.dtype)
    k = min(len(f), len(g))
    g[:k] = f[:k]
    z = np.fft.irfft(g, m) * (m / len(y))
    s = int(round(pad * b / a))
    return z[s:s + n].astype(np.float32)


def tight(a, sr, after=.26, before=.03):
    """A sentence without the silence her voice puts around it: 0.13 s before every one and 0.35 to 0.6 s after, a quarter of a
    short sentence. Left in, an answer began that much later, every sentence waited half a second and more for the next, and
    all of it was drawn. after: how much of the silence at the end stays, which is the pause before what comes next."""
    n = max(1, int(sr * .005))
    if len(a) < 8 * n:
        return a
    e = np.sqrt((a[:len(a) // n * n].reshape(-1, n) ** 2).mean(1))
    on = np.nonzero(e > .01 * e.max())[0]               # the silence is 46 dB under her voice: 40 is still none of her
    if not len(on):
        return a
    return a[max(0, on[0] * n - int(before * sr)):min(len(a), (on[-1] + 1) * n + int(after * sr))]


MOTION, BLEND = 9, 7
HOLD = b""                                      # a moment of sound without a picture of its own: the last one stays
_pool = ThreadPoolExecutor(BLEND)


def _thumb(jpeg):
    g = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    return cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def _blinks(t):
    """Which thumbnails show something small and brief, as a blink is: two pictures must not be melted together there."""
    n = len(t)
    if n < 30:
        return np.zeros(n, bool)
    g, x = t.reshape(n, 48, 48), np.empty(n, np.float32)
    for i in range(n):
        d = np.abs(g[i] - np.median(g[max(0, i - 12):i + 13:4], 0))
        x[i] = cv2.blur(d, (5, 3))[2:-2, 2:-2].max()
    hit = x > max(4.0, 2.5 * float(np.median(x)))
    return np.convolve(hit, np.ones(5), "same") > 0


_own, FLOW = threading.local(), 192


def _mix(a, b, w):
    """A picture on the way from a to b: what moved is moved, not shown twice."""
    a, b = (cv2.imdecode(np.frombuffer(x, np.uint8), 1) for x in (a, b))
    h, wide = a.shape[:2]
    if h >= FLOW and b.shape == a.shape:
        if getattr(_own, "size", None) != (h, wide):
            _own.dis, _own.size = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST), (h, wide)
            y, x = np.mgrid[:h, :wide].astype(np.float32)
            _own.grid = np.dstack((x, y))
        s = [cv2.cvtColor(cv2.resize(x, (FLOW, FLOW), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for x in (a, b)]
        f = cv2.GaussianBlur(_own.dis.calc(*s, None), (0, 0), 3)
        f = cv2.resize(cv2.multiply(f, (wide / FLOW, h / FLOW, 0, 0)), (wide, h))
        a = cv2.remap(a, cv2.scaleAdd(f, -w, _own.grid), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        b = cv2.remap(b, cv2.scaleAdd(f, 1 - w, _own.grid), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.imencode(".jpg", cv2.addWeighted(a, 1 - w, b, w, 0), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def _way(a, to):
    """The pictures from a into the moving pictures `to`, being made side by side: `_now` waits for one."""
    return [_pool.submit(_mix, a, b, (i + 1) / (len(to) + 1)) for i, b in enumerate(to)]


def _now(j):
    return j.result() if isinstance(j, Future) else j


class Idle:
    """The prepared movement of one face; `path` is endless. `acts`: (name, idle frame it leaves from and returns to, frames)."""
    WAKE = 3.0                                      # waking up: falling asleep backwards, this many times as fast
    HURRY = 1.9                                     # finishing something because somebody turned to her: pictures per tick
    QUICK = 2.2                                     # what moves about this fast by itself (0-255 a picture) is not hurried: a phone put down, a head coming up
    THINK, NOD = ("think", "jot"), "attend"         # what she does while an answer is thought of, and when she is turned to
    LONG = (20, 55)                                 # seconds she goes on with something that has rounds, by herself: at most.
    # And no more rounds than there are different ones to see: one kind of round twice at most, four kinds some ten times.

    def __init__(self, frames, acts=()):
        self.made = len(acts)
        self.by = by = {a[0]: a for a in acts}
        self.stays = {}                                 # an act -> (its picture the rounds leave from and return to, [(name, pictures)])
        for name, at, c in acts:
            if "~" in name and name.split("~")[0] in by and len(c):
                self.stays.setdefault(name.split("~")[0], (at, []))[1].append((name, c))
        acts = [a for a in acts if "~" not in a[0]]
        self.doze, self.sleep = by.get("sleep"), by.get("asleep", ("", 0, []))[2]        # falling asleep, and asleep: a round
        self.think, self.nod = [by[n] for n in self.THINK if n in by], by.get(self.NOD)
        self.f, self.acts = frames, [a for a in acts if a[0] not in ("sleep", "asleep", self.NOD, *self.THINK)]
        with ThreadPoolExecutor(8) as p:                # one after the other they were most of the wait for another character
            self.t = np.stack(list(p.map(_thumb, frames, chunksize=1)))
            self.ct = {a[0]: np.stack(list(p.map(_thumb, a[2], chunksize=1))) for a in (*self.acts, *self.think)}
            self.ct |= {n: np.stack(list(p.map(_thumb, c, chunksize=1))) for _, more in self.stays.values() for n, c in more}
            self.cb = {n: _blinks(t) for n, t in self.ct.items()}       # where she blinks in each of them
            if self.nod:
                self.cb[self.NOD] = _blinks(np.stack(list(p.map(_thumb, self.nod[2], chunksize=1))))
        self.end = len(frames)
        self.blink = _blinks(self.t)                    # two pictures melted together in a blink: one eye shut, one half open
        b = np.concatenate([[0], np.cumsum(self.blink)])
        i = np.arange(self.end)
        self.busy = b[np.minimum(i + BLEND, self.end)] - b[i] > 0       # a blink within the frames melted from here
        self.bridge, self.back = self.melt(frames[-1], len(frames) // 2)
        self.bridge = [_now(j) for j in self.bridge]

    thumb = staticmethod(_thumb)

    def melt(self, jpeg, until=None, since=MOTION):
        """Frames leading from any picture into the idle movement, and the idle frame that follows them."""
        since = max(MOTION, since)
        d = np.abs(self.t[since:max(since + 1, (until or self.end - 30) - BLEND)] - _thumb(jpeg)).mean(1)
        d = d + 1000 * self.busy[since:since + len(d)]
        k = since + int(d.argmin())
        return _way(jpeg, self.f[k:k + BLEND]), k + BLEND

    def _from(self, name, i):
        """Where an act is gone into: from its picture i on, the first moment without a blink in the pictures melted into."""
        b = self.cb.get(name)
        return next((j for j in range(i, min(i + 30, len(b) - BLEND)) if not b[j:j + BLEND].any()), i) if b is not None else i

    def _before(self, k, at):
        """From idle frame k to a moment shortly before frame `at`: the pictures between, and where that is."""
        return ([], k) if k <= at <= k + 2 * FPS else self.melt(self.f[k], at, at - 2 * FPS)

    def path(self, k, free=lambda: False, rnd=random, tired=lambda: False, asleep=False, thinking=lambda: "", nod=lambda: False, at=None, unseen=lambda: False,
             long=None):
        """(picture, its idle number or None), from idle frame k on, forever. asleep: she sleeps when it begins; at: (what she
        is in the middle of, which picture of it), and goes on with while `unseen`. thinking: "" or one of THINK, or "any".
        long: instead of LONG."""
        for j, k in self.moving(k, free, rnd, tired, asleep, thinking, nod, at, unseen, long):
            yield _now(j), k

    def moving(self, k, free, rnd=random, tired=lambda: False, asleep=False, thinking=lambda: "", nod=lambda: False, at=None, unseen=lambda: False,
               long=None):
        """As `path`, but a picture may still be in the making (a Future)."""
        act, wait, recent = None, None, []
        stay = lambda: free() or unseen()
        if at and at[0] in self.ct:
            c, p = self.by[at[0].split("~")[0]], at[1]
            if "~" in at[0]:                            # in the middle of a round: to its end, and on with what it belongs to
                p, more = self.stays[c[0]]
                for j in self._round(next(x for x in more if x[0] == at[0]), stay, at[1]):
                    yield j, None
                p += 1
            for j in self._play(c, stay, p, rnd=rnd, long=long):
                yield j, None
            k = c[1]
        if asleep and self.doze:
            for j in self._night(stay, True):
                yield j, None
            k = self.doze[1]
        while True:
            if self.think and k < self.end and not self.blink[k] and (what := thinking()):
                c = self.by[what] if what in self.THINK and what in self.by else rnd.choice([a for a in self.think if a is not self.thought] or self.think)
                self.thought, i = c, self._from(c[0], 2)    # from wherever she is, not in a blink: they all begin with her usual look
                for j in _way(self.f[k], c[2][i:i + BLEND]):
                    yield j, None
                for j in self._play(c, thinking, i + BLEND, True):
                    yield j, None
                k, act, wait = c[1], None, None
            if self.nod and k < self.end and not self.blink[k] and nod():
                i = self._from(self.NOD, 1)
                for j in _way(self.f[k], self.nod[2][i:i + BLEND]):
                    yield j, None
                for j in self.nod[2][i + BLEND:]:
                    yield j, None
                k, act, wait = self.nod[1], None, None
            if self.doze and k < self.end and free() and tired():
                x, k = self._before(k, self.doze[1])
                for j in x:
                    yield j, None
                while k < self.doze[1]:
                    yield self.f[k], k
                    k += 1
                for j in self._night(free):
                    yield j, None
                act = wait = None
            if k >= self.end:
                for x in self.bridge:
                    yield x, None
                k, act = self.back, None
                continue
            if not (self.acts and free()):
                act = wait = None
            elif act is None:
                wait = int(rnd.uniform(0.6, 4.5) * FPS) if wait is None else wait - 1
                if wait <= 0:
                    act = rnd.choice([a for a in self.acts if a[0] not in recent] or self.acts)
                    x, k = self._before(k, act[1])
                    for j in x:
                        yield j, None
                    continue
            elif k == act[1]:
                for j in self._play(act, free, rnd=rnd, long=long):
                    yield j, None
                recent = (recent + [act[0]])[-(len(self.acts) // 2):] if len(self.acts) > 1 else []
                act = wait = None
            yield self.f[k], k
            k += 1

    def _night(self, free, asleep=False):
        """Falls asleep, sleeps until somebody turns to her, and opens her eyes again."""
        c, i = self.doze[2], 0
        if not asleep:
            while i < len(c) and free():
                yield c[i]
                i += 1
        if i == len(c) or asleep:
            i, n = len(c), 0
            while free():
                j = (self.sleep or c[-1:])[n % max(1, len(self.sleep))]
                yield j
                n += 1
            if n and self.sleep and n % len(self.sleep):
                yield from _pool.map(lambda w: _mix(j, c[-1], w / 4), (1, 2, 3))
        p, v = i - 1.0, .5
        while p >= 0:
            yield c[int(p)]
            v = min(self.WAKE, v + .15)
            p -= v

    thought = None                                  # the last one of THINK

    def _play(self, act, stay, p=0.0, again=False, rnd=random, long=None):
        """An act from picture p on, while `stay`; again: its middle goes to and fro for as long as that is. What has rounds
        goes through them in its middle, for `long` (two numbers) seconds."""
        name, _, c = act
        v, way, n, b = 1.0, 1, len(c), self.cb.get(name)
        at, more = self.stays.get(name, (None, ()))
        while 0 <= p < n:
            yield c[int(p)]
            if not stay() and not (b is not None and b[int(p)] and abs(v) > .5):       # out of it after the blink, not in the middle of one
                if n - 1 - p > 3:
                    yield from self._leave(self.ct[name], c, int(p))
                    return
                again = False
            elif more and p == at and not again:
                left, last = min(rnd.uniform(*(long or self.LONG)) * FPS, (3 * len(more) - rnd.randint(1, 2)) * len(more[0][1])), None
                while left > 0 and stay():
                    one = rnd.choice([x for x in more if x[0] != last] or more)
                    last, left = one[0], left - len(one[1])
                    yield from self._round(one, stay)
            if again:
                way = -1 if p > .68 * n else 1 if p < .32 * n else way
                v += max(-.07, min(.07, way - v))
            p += v

    def _round(self, one, stay, p=0):
        """One round of something she goes on with, from its picture p; turned to, she is out of it the shortest way."""
        name, c = one
        b = self.cb.get(name)
        for i in range(int(p), len(c)):
            yield c[i]
            if not stay() and not (b is not None and b[i]) and len(c) - 1 - i > 3:
                yield from self._leave(self.ct[name], c, i)
                return

    def _leave(self, t, c, p):
        """Out of an act the shortest natural way: on to its end or back to its beginning, a little faster than life. What
        looks alike is skipped: from the middle of a page to where the book goes down."""
        i, n = np.arange(len(c)), len(c)
        d = np.abs(t - t[p]).mean(1)
        cost = np.minimum(i, n - 1 - i) / self.HURRY + 3 * np.maximum(0, d - 1) + BLEND * (np.abs(i - p) > 4) + 1000 * (d > 7)
        if name := next((x for x, y in self.ct.items() if y is t), None):
            cost = cost + 1000 * (np.convolve(self.cb[name], np.ones(2 * BLEND + 1), "same") > 0) * (np.abs(i - p) > 4)     # nothing is melted into a blink
        q = int(cost.argmin())
        way, v = (-1 if q < n - 1 - q else 1), .7
        if abs(q - p) > 4:
            to = [min(n - 1, max(0, q + way * k)) for k in range(BLEND)]
            yield from _way(c[p], [c[k] for k in to])
            q = to[-1]
        q = float(q + way)
        while 0 <= q < n:
            yield c[int(q)]
            left = q if way < 0 else n - 1 - q
            k = int(q)
            quick = np.abs(np.diff(t[max(0, k - 2):k + 3], axis=0)).mean(1).max()
            v = min(self.HURRY, v + .15, max(.8, left / 5), max(1, self.QUICK / max(quick, .1)))     # neither starts nor stops with a jerk
            q += way * v


class Timeline:
    def __init__(self, avatar, on_tick, still: bytes = b""):
        self.avatar, self.on_tick, self.last = avatar, on_tick, still
        self.idle: Idle | None = None
        self.ahead: deque = deque()                 # frames already decided, before any talking: (jpeg, idle number[, sound])
        self.recent: deque = deque(maxlen=3)        # the last short words, not to be repeated
        self.path = None
        self.free = self.tired = False              # nobody is talking to her: she may look busy; for long: fall asleep
        self.thinking, self.nod = "", False         # an answer is being thought of (see Idle.path); she was just turned to
        self.unseen = 0.0                           # until then the phone still shows its film, and she goes on as in it
        self.buf: deque = deque()                   # talking frames ready to play: (jpeg, 48 kHz samples, tag)
        self.held: list = []                        # sound that goes on over the last picture of the chunk now being sharpened
        self.speech: deque = deque()                # sound waiting for a picture: (16 kHz, 48 kHz, tag)
        self.join = 0                               # tick at which talking frames take over; 0: not talking
        self.more_speech = False                    # another piece of this answer is on its way
        self.epoch = 0
        # running estimates: from asking for a chunk until it can be played, and between one chunk and the next
        # (sharpening overlaps the next drawing)
        # head_s: until the first pictures of an answer; rest_s: how much sooner the first half of a chunk is ready than all of it;
        # extra: what the last answers halted for, waited before the next one instead
        self.gen_s, self.draw_s, self.head_s, self.rest_s, self.extra = getattr(avatar, "pace", (1.3, 1.0, 1.15, 0.0, 0.0))
        self.working, self.finishing = 0, None      # chunks being made, and the last one being sharpened
        self.early = 0                              # pictures of that one that are in the queue already
        self.moves = {}                             # the tag of a sentence -> what her hand does with it
        self.voiced = 0                             # those of them with words in them
        self.wake = asyncio.Event()
        # The voice (0.2 s a sentence) and the drawing (0.5 s a chunk) take turns on the graphics card. Both at once, a chunk took
        # 1.2 s, and she halted at the beginning of her answers.
        self.card = asyncio.Lock()
        self.stalls = self.ticks = 0
        self.at = None                              # which picture of her idle movement is on the screen, when it is one
        self.doing, self.stuck = "", None           # which part of the work runs now; since when nothing was ready, and why
        self.opening = False                        # the first moment of an answer is being drawn
        self.fallback = False                       # avatar engine down: idle picture, voice goes on
        self.gen_times: deque = deque(maxlen=2000)
        self.tasks: list[asyncio.Task] = []

    # -- control ---------------------------------------------------------------------------------
    def _nod(self):
        was = self.nod and time.time() >= self.unseen
        self.nod = self.nod and not was
        return was

    def _path(self, k, asleep=False, at=None):
        return self.idle.moving(k, lambda: self.free, tired=lambda: self.tired, asleep=asleep, thinking=lambda: self.thinking,
                                nod=self._nod, at=at, unseen=lambda: time.time() < self.unseen)

    def set_idle(self, idle, asleep=False, at=None):
        """at: (act or "", which picture of it): what the waiting screen shows right now."""
        self.interrupt()
        self.idle = idle
        k = at[1] if at and not at[0] and at[1] < idle.end else min(24, len(idle.f) // 2)      # the first pictures are still settling
        self.unseen = time.time() + 6 if at or asleep else 0
        self.path = self._path(k, asleep, at)
        self.ahead.clear()

    def seen(self):
        """The phone shows the live picture: now she may notice whoever is there."""
        if time.time() < self.unseen:
            self.unseen, self.nod = 0, True

    def say(self, pcm, sr, tag, move=None):
        """Queue audio. `tag` comes back from on_tick when its frames are played. move: what her hand does from its first picture."""
        if move:
            self.moves[tag] = move
        lo, hi = resample(pcm, sr, SR16), resample(pcm, sr, OUT_SR)
        n = max(1, int(np.ceil(len(hi) / OUT_SPF)))
        lo, hi = np.pad(lo, (0, n * SPF16 + 8))[:n * SPF16], np.pad(hi, (0, n * OUT_SPF))[:n * OUT_SPF]
        self.opening = self.opening or not (self.join or self.fallback)
        self.speech.extend((lo[i * SPF16:(i + 1) * SPF16], hi[i * OUT_SPF:(i + 1) * OUT_SPF], tag) for i in range(n))
        self.wake.set()

    async def room(self, most=8):
        """Before the next sentence is made: her first pictures are being drawn on the same graphics card, and everybody waits
        for those. Comes back when she is well ahead, or when the words are used up but for the chunk drawn after this."""
        end, epoch, N = time.perf_counter() + most, self.epoch, self.avatar.chunk
        while epoch == self.epoch and not self.fallback and time.perf_counter() < end and \
                (len(self.speech) >= N if self.opening else len(self.speech) >= 2 * N and len(self.buf) < 2 * N):
            await asyncio.sleep(.03)

    @property
    def speaking(self):
        return any(f[2] is not None for q in (self.speech, self.held, self.buf) for f in q)

    CLOSE = 14                                      # how different (0-255) a picture may be for a clip to start from it

    @property
    def reacting(self):
        return any(len(a) > 2 for a in self.ahead)

    @property
    def blinking(self):
        """The picture on the screen is one of a blink of hers."""
        return bool(self.idle and self.at is not None and self.at < self.idle.end and self.idle.blink[self.at])

    def react(self, clips):
        """One of the prepared short words, now. Only from a pose like the one it was made in, and not out of a blink; returns the word or None."""
        if self.join or self.speaking or self.reacting or self.blinking or not (self.idle and self.last):
            return None
        now = _thumb(self.last)
        fit = sorted(((float(np.abs(c.first - now).mean()), i) for i, c in enumerate(clips) if c.word not in self.recent))
        fit = [x for x in fit if x[0] < self.CLOSE]
        if not fit:
            return None
        c = clips[random.choice([i for d, i in fit if d < fit[0][0] + 1.5])]
        self.recent.append(c.word)
        start = _way(self.last, c.frames[:BLEND])
        self.ahead.clear()
        self.ahead.extend((j, None, s) for j, s in zip(start + c.frames[BLEND:], c.sounds))
        self.ahead.extend((j, None) for j in c.tail)
        self.path = self._path(c.next)
        return c.word

    def hush(self):
        """The user goes on talking: the short word stops."""
        if self.reacting:
            self._rest(self.last)

    def interrupt(self):
        """Silence now, and the mouth closes over the next frames."""
        was = self.speaking
        self.moves.clear()
        if f := getattr(self.avatar, "gesture", None):
            f(None)
        self.speech.clear()
        self.buf.clear()
        self.held.clear()
        self.more_speech = self.opening = False
        self.epoch += 1
        if self.join and self.ticks >= self.join:
            self._rest(self.last)
        elif not self.join:
            self.hush()
        self.join = 0
        self.wake.set()
        return was

    def _rest(self, jpeg):
        if self.idle and jpeg:
            x, k = self.idle.melt(jpeg)
            self.ahead.clear()
            self.ahead.extend((j, None) for j in x)
            self.path = self._path(k)

    async def start(self):
        self.tasks = [asyncio.create_task(self._render()), asyncio.create_task(self._pace())]

    async def stop(self):
        self.tasks += [self.finishing] if self.finishing else []
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks, self.finishing = [], None
        self.avatar.pace = self.gen_s, self.draw_s, self.head_s, self.rest_s, self.extra                      # the next conversation starts from what is known

    # -- rendering -------------------------------------------------------------------------------
    def _peek(self, n):
        """Decide the next idle frames up to n; returns n moved on to a frame speech can start from."""
        self.free, self.thinking, self.nod, self.unseen = False, "", False, 0         # she is about to speak
        while len(self.ahead) <= n or not (self.ahead[n][1] or 0) >= MOTION:
            if len(self.ahead) <= n:
                self.ahead.append(next(self.path))
            else:
                n += 1
        return n

    LEAD, STILL = 0.8, 14                           # seconds; pictures (a longer wait is better silent, between sentences)
    SOON = 0.4                                      # seconds: a still picture between two sentences, before a silent chunk is drawn
    HEAD = 10                                       # pictures: an answer starts when these are sharp, the rest of the chunk follows while she speaks

    def _keep_up(self):
        """The voice does not wait for pictures: what will be heard before the next chunk can be ready is played over the last
        picture, and the drawing goes on from that very picture with the sound after it."""
        N = self.avatar.chunk
        ahead = max(0, self.join - self.ticks) + len(self.buf) + len(self.held) + N * self.working - self.early
        n = min(int(np.ceil((self.gen_s - self.rest_s) * FPS)) + 1 - ahead, len(self.speech), self.STILL)
        if n <= 0:
            return
        x = [(HOLD, *self.speech.popleft()[1:]) for _ in range(n)]
        if self.working:
            self.held.extend(x)                                         # after the chunk that is still being sharpened
        else:
            self.buf.extend(x)
        note("held", ms=n * 1000 // FPS)

    async def _render(self):
        N = self.avatar.chunk
        while True:
            await asyncio.sleep(0)                                      # whatever happens below, the others get their turn
            self.wake.clear()
            margin = int(np.ceil(self.gen_s * 1.1 * FPS)) + 1
            talking = self.join > 0
            if not self.speech and not (talking and self.more_speech):
                await self.wake.wait()
                continue
            if talking and len(self.speech) < N and self.more_speech and len(self.buf) > margin:
                try:                                                    # a fuller chunk may come
                    await asyncio.wait_for(self.wake.wait(), (len(self.buf) - margin) / FPS)
                except asyncio.TimeoutError:
                    pass
                continue
            if len(self.buf) > 4 * N:                                   # bounded: never far ahead of playback
                await asyncio.sleep(0.2)
                continue
            if talking and not self.fallback:
                self._keep_up()
                if not self.speech:
                    if not self.more_speech:
                        continue
                    try:                                                # the next sentence is on its way: it goes on from there
                        await asyncio.wait_for(self.wake.wait(), self.SOON)
                        continue
                    except asyncio.TimeoutError:
                        pass                                            # it is not: she goes on moving in silence
            epoch, t, frm = self.epoch, time.perf_counter(), None
            take = [self.speech.popleft() for _ in range(min(N, len(self.speech)))]
            last = not self.speech and not self.more_speech
            pcm = np.concatenate([x[0] for x in take] + [np.zeros((N - len(take)) * SPF16, np.float32)])
            if not talking:
                if not self.fallback:
                    # a renderer slower than real time needs a head start, and goes on moving meanwhile; what is still
                    # missing later is only pictures (_keep_up): nobody should wait long for that
                    lead = int(min(self.LEAD, max(0.0, self.draw_s - 0.86) * min(8, len(self.speech) / N + 2 * self.more_speech)) * FPS)
                    if hasattr(self.avatar, "finish"):                  # only the head of it is waited for
                        margin = int(np.ceil(self.head_s * 1.05 * FPS)) + 1
                        if len(self.speech) or self.more_speech:        # and the second chunk has to be there when the first is used up
                            short = self.gen_s - self.rest_s + self.draw_s - self.head_s - N / FPS
                            lead = max(lead, int(min(self.LEAD, max(0.0, short) + self.extra) * FPS))
                            self.extra *= .7
                    n = self._peek(margin + lead)
                    frm = self.ahead[n][1]
                    self.join = self.ticks + n
                else:
                    self.join = self.ticks + 1
            self.working += 1
            self.voiced += bool(take)
            self.doing = "drawing"
            spare = len(self.buf)
            try:
                if self.fallback:
                    raise ConnectionError
                async with self.card:
                    began = time.perf_counter()
                    if len(take) < N and self.speech and epoch == self.epoch:       # the next sentence was made meanwhile: no chunk for a tail
                        take += [self.speech.popleft() for _ in range(min(N - len(take), len(self.speech)))]
                        last = not self.speech and not self.more_speech
                        pcm = np.concatenate([x[0] for x in take] + [np.zeros((N - len(take)) * SPF16, np.float32)])
                    if after := getattr(self.avatar, "hears", 0):       # what comes next already shapes the mouth
                        after = np.concatenate([x[0] for x in islice(self.speech, after)] or [pcm[:0]])
                        imgs = await self.avatar.generate(frm, pcm, after)
                    else:
                        imgs = await self.avatar.generate(frm, pcm)
                drew = time.perf_counter() - began
                self.draw_s = max(0.15, 0.7 * self.draw_s + 0.3 * drew)
                self.doing = "sharpening"
                if self.finishing and not self.finishing.done():        # never more than two at once
                    await self.finishing
                note("chunk", draw_ms=round(drew * 1000), spare_ms=spare * 1000 // FPS, sound_ms=len(take) * 1000 // FPS, first=not talking)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._voice_only(e)
                imgs = None
                if self.finishing and not self.finishing.done():        # its sound comes before this one's
                    await self.finishing
            self.opening = False
            self.finishing = asyncio.create_task(self._finish(imgs, take, last, epoch, t, not talking))
            if imgs is None or not hasattr(self.avatar, "finish"):
                await self.finishing

    def _voice_only(self, why):
        if not self.fallback:
            log.error("avatar engine failed, going on with voice only: %r", why)
            self.fallback = True

    async def _finish(self, imgs, take, last, epoch, t, first=False):
        """The last touch on a chunk, and into the queue: one after the other, in order."""
        N = self.avatar.chunk
        quiet, split = np.zeros(OUT_SPF, np.float32), 0
        keep = min(N, len(take) + 6) if last else N                     # let the mouth close, then rest

        def queue(a, b, pics):
            self.buf.extend((im, take[i][1], take[i][2]) if i < len(take) else (im, quiet, None)
                            for i, im in zip(range(a, min(b, keep)), pics or [None] * N))
        try:
            if imgs is not None and epoch == self.epoch:
                try:
                    for i, x in enumerate(take if self.moves else ()):
                        if name := self.moves.pop(x[2], None):          # her hand, with the first picture of its sentence
                            self.avatar.gesture(name, i)
                    if hasattr(self.avatar, "finish"):
                        n = self.HEAD if first else N // 2 if len(self.buf) < N else 0      # not far ahead: the first half is played at once
                        if 0 < n < len(imgs):
                            head = await self.avatar.finish(imgs[:n])
                            if epoch != self.epoch:
                                return
                            split = time.perf_counter()
                            if first:
                                self.head_s = max(0.15, 0.6 * self.head_s + 0.4 * (split - t))
                            note("head_ready", ms=round((split - t) * 1000))
                            queue(0, n, head)
                            self.early, imgs = n, imgs[n:]
                        imgs = await (self.avatar.finish(imgs, True) if last else self.avatar.finish(imgs))
                    dt = time.perf_counter() - t
                    if split and not first:
                        self.rest_s = min(N / 2 / FPS, .7 * self.rest_s + .3 * (dt + t - split))
                    note("chunk_ready", ms=round(dt * 1000))
                    self.gen_times.append(dt)
                    self.gen_s = max(0.15, 0.7 * self.gen_s + 0.3 * dt)
                except Exception as e:
                    self._voice_only(e)
                    imgs = None
            if epoch != self.epoch:
                return                                                  # interrupted meanwhile: not wanted any more
            queue(self.early, N, imgs)
            self.buf.extend(self.held)
            self.held.clear()
        finally:
            self.early = 0
            self.working -= 1
            self.voiced -= bool(take)

    @property
    def _over(self):
        return not (self.buf or self.held or self.speech or self.more_speech or self.working)

    def _why(self):
        """What the clock is waiting for."""
        return self.doing if self.working else "speech" if not self.speech else "queue"

    def _stuck(self, now):
        if now and not self.stuck:
            self.stuck = time.perf_counter(), self._why()
        elif self.stuck and not now:
            (t, why), self.stuck = self.stuck, None
            took = time.perf_counter() - t
            if why in ("drawing", "sharpening"):
                self.extra = min(self.LEAD, self.extra + took)
            note("stall", ms=round(took * 1000), why=why)

    # -- playback --------------------------------------------------------------------------------
    async def _pace(self):
        t, silence = time.perf_counter(), np.zeros(OUT_SPF, np.float32)
        while True:
            snd, tag, stuck = silence, None, False
            if self.join and self.ticks >= self.join and self.buf:
                img, snd, tag = self.buf.popleft()
                self.last = img or self.last
                if img is None and self.idle:                           # voice only: keep the idle movement
                    self._next_idle()
                if self._over:
                    self.join = 0
                    if img is not None:
                        self._rest(self.last)
            elif self.join and self.ticks >= self.join and self._over:
                self.join = 0
                self._rest(self.last)
            elif self.join and self.ticks >= self.join:
                self.stalls += 1                                        # not ready: hold picture and sound
                stuck = True
            else:
                snd = self._next_idle(silence)
            self._stuck(stuck)
            self.ticks += 1
            self.on_tick(self.last, snd, tag)
            t += 1 / FPS
            d = t - time.perf_counter()
            if d < -0.12:
                note("server_late", ms=round(-d * 1000))                # everything here stood still: not the drawing, not the network
            if d < -0.5:
                t = time.perf_counter()                                 # the PC was suspended or overloaded
            await asyncio.sleep(max(0, d))

    def _next_idle(self, sound=None):
        if self.idle:
            j, self.at, *s = x = self.ahead.popleft() if self.ahead else next(self.path)
            if isinstance(j, Future) and not j.done() and self.last:
                self.ahead.appendleft(x)                                # still being made: the clock does not wait for it
                return sound
            self.last = _now(j)
            return s[0] if s else sound
        return sound
