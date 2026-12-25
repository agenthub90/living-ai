"""H.264 made by the graphics card's own encoder instead of the processor: a picture of 1536 x 1536 costs the software
encoder several cores, 25 times a second, also while nobody talks. Without such a card everything stays as aiortc does it."""
import ipaddress, logging, time
from fractions import Fraction
import av
from aiortc import rtcrtpsender
from aiortc.codecs import get_capabilities, get_encoder
from aiortc.codecs.h264 import H264Encoder

from .trace import note

log = logging.getLogger("nvenc")
SLOW = .08                                              # seconds: two pictures' time, worth a line in the log
FAR, NEAR = 1_500_000, 14_000_000                       # bits a second at least. The other side only knows how much came, and while
least = FAR                                             # she sits still little does: it asked for less and less, and then every quick move was mud.
# At home the most she may use is what counts: sitting still she takes 6 million of them whatever is allowed, and of the fine lines
# about her eyes while she moves, 7 million kept 79% (65% at worst) and 14 keep 94% (86%): data/shots/rate_try.py measures it.
BT601 = 6                                               # what the frames are converted to; said in the stream, or a phone guesses 709


def _codec(w, h, bits):
    c = av.CodecContext.create("h264_nvenc", "w")
    c.width, c.height, c.pix_fmt = w, h, "yuv420p"
    c.framerate, c.time_base = Fraction(25), Fraction(1, 25)
    c.bit_rate, c.max_bit_rate, c.gop_size, c.max_b_frames = bits, bits, 1500, 0        # whole pictures come when the phone asks
    c.color_primaries = c.color_trc = c.colorspace = BT601
    c.color_range = 1
    c.options = {"preset": "p4", "tune": "ull", "rc": "vbr", "cq": "21", "delay": "0", "zerolatency": "1", "forced-idr": "1", "profile": "baseline"}
    return c


_spare = {}                                             # size: an encoder at work already, and how many pictures it has made


def warm(size=1536):
    """One is made before anybody comes: with her first pictures being drawn at the same time it took .9 s."""
    if works() and (size, size) not in _spare:
        c = _codec(size, size, NEAR)
        c.open()
        _spare[size, size] = c, 0


class CardEncoder(H264Encoder):
    bits = n = 0

    def __del__(self):
        if self.codec and self.codec.width > 1000:      # for the next conversation
            _spare[self.codec.width, self.codec.height] = self.codec, self.n

    def _encode_frame(self, frame, *, force_keyframe, target_bitrate):
        t = time.perf_counter()
        c, target_bitrate = self.codec, max(least, target_bitrate)
        if c is None or (frame.width, frame.height) != (c.width, c.height):
            c, self.n = _spare.pop((frame.width, frame.height), None) or (_codec(frame.width, frame.height, target_bitrate), 0)
            self.codec, self.bits, force_keyframe = c, 0, True
        if not self.bits or not .6 < target_bitrate / self.bits < 1.8:        # each change costs a whole picture
            c.bit_rate = c.max_bit_rate = self.bits = target_bitrate        # it follows at the next picture; a new encoder halted her for .15 to .9 s
            note("video_rate", kbit=target_bitrate // 1000)
        f = frame.reformat(format="yuv420p", dst_colorspace="ITU601", dst_color_range="MPEG", threads=1)       # by itself: 24 threads for 3 ms of work, and on a busy PC 0.2 s of waiting for the last of them
        f.pts, f.time_base, self.n = self.n, c.time_base, self.n + 1
        f.pict_type = av.video.frame.PictureType.I if force_keyframe else av.video.frame.PictureType.NONE
        ready = time.perf_counter()
        out = b"".join(bytes(p) for p in c.encode(f))
        if (end := time.perf_counter()) - t > SLOW:
            note("picture_late", why="encoding", ms=round((end - t) * 1000), card_ms=round((end - ready) * 1000), whole=bool(force_keyframe))
        yield from self._split_bitstream(out)


def reach(pc):
    """The connection is up: at home the line carries good pictures whatever the other side guesses."""
    global least
    try:
        pair = next(iter(pc.getTransceivers()[0].sender.transport.transport._connection._nominated.values()))
        least = NEAR if ipaddress.ip_address(pair.remote_addr[0]).is_private else FAR
    except (LookupError, StopIteration, AttributeError, ValueError):
        least = FAR
    return least


_works, _unseen = None, False


def unseen(sent, decoded):
    """What the phone says of its pictures. True once, when it was sent plenty of these and could show none: from then on
    the video goes out as it did before, and the caller connects again."""
    global _unseen
    if _unseen or decoded or sent < 150:
        return False
    log.warning("the phone shows none of %d H.264 pictures: back to VP8", sent)
    _unseen = True
    return True


def works():
    global _works
    if _works is None:
        try:
            e = CardEncoder()
            _works = bool(list(e._encode_frame(av.VideoFrame(256, 256, "yuv420p"), force_keyframe=True, target_bitrate=10 ** 6)))
        except Exception as x:
            log.info("no hardware encoder: %r", x)
            _works = False
    return _works


def prefer(pc):
    """The video of this connection as H.264 from the card, when there is one and the phone takes it."""
    if works() and not _unseen:
        a = get_capabilities("video").codecs
        for t in pc.getTransceivers():
            if t.kind == "video":
                t.setCodecPreferences(sorted(a, key=lambda c: c.mimeType != "video/H264"))


def first(sdp):
    """The codec the video of an answer is sent in."""
    x = sdp[sdp.index("m=video"):].split("\r\n")
    return next((l.split()[1].split("/")[0] for l in x if l.startswith(f"a=rtpmap:{x[0].split()[3]} ")), "")


def _encoder(codec):
    if codec.name in ("H264", "VP8"):
        log.info("video: %s by the %s", codec.name, "graphics card" if codec.name == "H264" and works() else "processor")
    return CardEncoder() if codec.name == "H264" and works() else get_encoder(codec)


rtcrtpsender.get_encoder = _encoder
