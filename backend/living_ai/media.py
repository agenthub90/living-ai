"""WebRTC tracks: the engine's ticks out, the microphone in."""
import asyncio, time
from collections import deque
from fractions import Fraction
import av
import numpy as np
from aiortc import MediaStreamTrack
from aiortc.codecs import h264, vpx
from aiortc.mediastreams import MediaStreamError
from . import nvenc  # noqa: F401  the video is encoded by the graphics card where there is one
from .trace import note

vpx.DEFAULT_BITRATE, vpx.MAX_BITRATE = 12_000_000, 20_000_000        # a local network: picture quality first
h264.DEFAULT_BITRATE, h264.MAX_BITRATE = 14_000_000, 20_000_000


class _Out(MediaStreamTrack):
    def __init__(self):
        super().__init__()
        self.q: asyncio.Queue = asyncio.Queue(maxsize=12)
        self.lost, self.taken, self.given = 0, False, 0

    def put(self, x):
        if self.q.full():
            self.q.get_nowait()
            self.lost += self.taken
        elif self.lost:
            note("not_sent", what=self.kind, n=self.lost)           # nobody took them in time: this PC or the line was busy
            self.lost = 0
        self.q.put_nowait(x)

    async def _next(self):
        if self.readyState != "live":
            raise MediaStreamError
        self.taken = True
        x = await self.q.get()
        self.given += 1
        return x


class VideoOut(_Out):
    kind = "video"

    def __init__(self):
        super().__init__()
        self.jpeg = av.CodecContext.create("mjpeg", "r")
        self.jpeg.thread_count = 1                                  # more would hold frames back

    async def recv(self):
        n, jpeg, made = await self._next()
        t = time.perf_counter()
        if t - made > nvenc.SLOW and self.given > 50:               # the first ones waited for the connection
            note("picture_late", why="queue", ms=round((t - made) * 1000), wait=self.q.qsize())
        f = (await asyncio.to_thread(self.jpeg.decode, av.Packet(jpeg)))[0]     # stays in the encoder's own colour form
        if (took := time.perf_counter() - t) > nvenc.SLOW:
            note("picture_late", why="opening", ms=round(took * 1000), wait=self.q.qsize())
        f.pts, f.time_base = n * 3600, Fraction(1, 90000)
        return f


class AudioOut(_Out):
    kind = "audio"

    async def recv(self):
        n, pcm = await self._next()                                 # 20 ms at 48 kHz
        f = av.AudioFrame.from_ndarray((np.clip(pcm, -1, 1) * 32767).astype("<i2")[None], "s16", "mono")
        f.sample_rate, f.pts, f.time_base = 48000, n * 960, Fraction(1, 48000)
        return f


class Output:
    """Both tracks are stamped from one tick counter, so the receiver keeps them together."""

    def __init__(self):
        self.video, self.audio, self.n = VideoOut(), AudioOut(), 0

    def tick(self, jpeg, pcm):
        if jpeg:
            self.video.put((self.n, jpeg, time.perf_counter()))
        self.audio.put((2 * self.n, pcm[:960]))
        self.audio.put((2 * self.n + 1, pcm[960:]))
        self.n += 1


async def pump_mic(track, feed):
    rs, t = av.AudioResampler("s16", "mono", 16000), None
    while True:
        try:
            f = await track.recv()
        except MediaStreamError:
            return
        now = time.perf_counter()
        if t and now - t > .3:
            note("mic_gap", ms=round((now - t) * 1000))             # nothing came from the phone's microphone meanwhile
        t = now
        for g in rs.resample(f):
            feed(g.to_ndarray().reshape(-1).astype(np.float32) / 32768)


_closing = set()


async def shut(pc, wait=2.0):
    """Closes a connection. On Windows a socket's end is now and then never told, and then the close itself never returns:
    nobody may wait for that, least of all the phone that is connecting again."""
    t = asyncio.create_task(pc.close())
    _closing.add(t)
    t.add_done_callback(_closing.discard)
    if not (await asyncio.wait([t], timeout=wait))[0]:
        note("close_hangs")
