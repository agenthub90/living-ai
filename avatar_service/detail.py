"""Gives the drawn pictures the real skin, hair and eyelashes of the portrait back.

The renderer draws 512 (or 384) pixels, and enlarging can only guess what is missing. The portrait has it, so for every
picture: find where each point of it lies in the portrait (optical flow), and where the two agree take the finest
details from there, and the colours of a slightly coarser grain (the renderer lets pupils turn blue). Where they do not
agree - an open mouth, a closed eye, a shadow - the drawn picture stays as it is.

The mouth and the eyes are each taken whole or not at all: lips that part a little still resemble closed ones, and point
by point they were closed again by the portrait's; half an eye was sharp and half was not.

The renderer may draw only a square cut out of the portrait, round the face, so that eyes and lips get more of its pixels
(`cut`). Towards the edge of the cut the movement fades to none and the portrait takes over, and round it the portrait is
simply there.

Everything but the details themselves is coarse, so it is worked out in small on the CPU (`look`); the graphics card
only puts it together in full size (`give`)."""
import os
import threading
import cv2
import cupy as cp
import numpy as np
from cupy.cuda import runtime as rt, texture as tx

WORK, FLOW = 512, 384           # the size of the coarse layers; the movement is looked for at this one

EYES = 96                       # and at this one, what is only wanted roughly round the eyes

PUT = cp.RawKernel("""
extern "C" __global__ void put(const float* y, int big, unsigned char* out, int x0, int y0, int full, cudaTextureObject_t fine, cudaTextureObject_t coarse,
                               cudaTextureObject_t move, int side, float work, float flow, float up) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= side || j >= side) return;
    float u = (i + .5f) / side, v = (j + .5f) / side;
    float4 c = tex2D<float4>(coarse, u * work, v * work);
    float2 d = tex2D<float2>(move, u * flow, v * flow);
    float4 f = tex2D<float4>(fine, (u + d.x) * side * up, (v + d.y) * side * up);
    float add[3] = {c.x + c.w * f.x, c.y + c.w * f.y, c.z + c.w * f.z};
    size_t n = (size_t) (y0 + j) * full + x0 + i, all = (size_t) big * big;
    float a = fminf(fmaxf(u * big - .5f, 0.f), big - 1.f), b = fminf(fmaxf(v * big - .5f, 0.f), big - 1.f);
    int a0 = (int) a, b0 = (int) b, a1 = min(a0 + 1, big - 1), b1 = min(b0 + 1, big - 1);
    a -= a0; b -= b0;
    for (int k = 0; k < 3; k++) {
        const float* p = y + (2 - k) * all;
        float x = ((p[(size_t) b0 * big + a0] * (1 - a) + p[(size_t) b0 * big + a1] * a) * (1 - b)
                   + (p[(size_t) b1 * big + a0] * (1 - a) + p[(size_t) b1 * big + a1] * a) * b) * 255.f * (1.f - c.w) + add[k];
        out[n * 3 + k] = (unsigned char) fminf(fmaxf(x + .5f, 0.f), 255.f);
    }
}""", "put")


class _Layer:
    """A picture the graphics card reads between the pixels of."""

    def __init__(self, n, channels, kind=np.float32):
        b = np.dtype(kind).itemsize * 8
        d = tx.ChannelFormatDescriptor(b, b, *((b, b) if channels == 4 else (0, 0)), rt.cudaChannelFormatKindFloat)
        self.a = tx.CUDAarray(d, n, n)
        self.t = tx.TextureObject(tx.ResourceDescriptor(rt.cudaResourceTypeArray, cuArr=self.a), tx.TextureDescriptor(
            (rt.cudaAddressModeClamp,) * 2, rt.cudaFilterModeLinear, rt.cudaReadModeElementType, normalizedCoords=0))

    def set(self, x):
        self.a.copy_from(np.ascontiguousarray(x).reshape(len(x), -1))
        return self.t


def _to(p, n):
    return p if p.shape[0] == n else cv2.resize(p, (n, n), interpolation=cv2.INTER_AREA if p.shape[0] > n else cv2.INTER_CUBIC)


def _level(q):
    """Without the light of the place, so a face that went a little darker still agrees."""
    q = cv2.GaussianBlur(q, (0, 0), 1.1)
    return q - cv2.resize(cv2.GaussianBlur(cv2.resize(q, (96, 96), interpolation=cv2.INTER_AREA), (0, 0), 3), (FLOW, FLOW))


NO_LIGHT, LIGHT = (np.eye(3) - 1 / 3).astype(np.float32), np.full((1, 3), 1 / 3, np.float32)


def _most(x):
    a, b, c = cv2.split(x)
    return cv2.max(cv2.max(a, b), c)


def _hue(soft):
    """The colour of a grain between the finest details and an iris, without the brightness."""
    h = cv2.transform(soft, NO_LIGHT)
    return cv2.subtract(h, cv2.resize(cv2.GaussianBlur(cv2.resize(h, (128, 128), interpolation=cv2.INTER_AREA), (0, 0), 1.25), h.shape[:2]))


def _places(portrait, eye=(.30, .19, 0), mouth=(.72, .52), model=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "yunet.onnx")):
    """Where the mouth and the two eyes are in the portrait: soft spots, FLOW x FLOW, 0..1. None when no face is found."""
    if not os.path.exists(model):
        return None
    p = _to(portrait, 640)
    d = cv2.FaceDetectorYN.create(model, "", (640, 640), .6).detect(p)[1]
    if d is None:
        return None
    q = max(d, key=lambda r: r[2] * r[3])[4:14].reshape(5, 2) * FLOW / 640      # eyes, nose, corners of the mouth
    eyes, wide = np.linalg.norm(q[0] - q[1]), np.linalg.norm(q[3] - q[4])

    def spot(c, a, b):
        m = np.zeros((FLOW, FLOW), np.float32)
        cv2.ellipse(m, (tuple(map(float, c)), (2 * float(a), 2 * float(b)), 0), 1, -1)
        return cv2.GaussianBlur(m, (0, 0), max(1, eyes * .035))
    return spot((q[3] + q[4]) / 2, mouth[0] * wide, mouth[1] * wide), *(spot(p + (0, eye[2] * eyes), eye[0] * eyes, eye[1] * eyes) for p in q[:2])


def _inside(n, far, a, b):
    """0 up to `a` from the edge of the cut, 1 from `b` on (parts of its side); an edge that is the portrait's own does not count."""
    t = (np.arange(n, dtype=np.float32) + .5) / n
    r = lambda d: (lambda q: q * q * (3 - 2 * q))(((d - a) / (b - a)).clip(0, 1))
    x = (r(t) if far[0] else 1) * (r(1 - t) if far[2] else 1) * np.ones(n, np.float32)
    y = (r(t) if far[1] else 1) * (r(1 - t) if far[3] else 1) * np.ones(n, np.float32)
    return np.minimum(y[:, None], x[None])


_ramp = lambda x, a, b: float(np.clip((x - a) / (b - a), 0, 1))
STRIPES = np.array([1, -6, 15, 44, 15, -6, 1], np.float32) / 64


def unstriped(x):
    """The renderer leaves upright stripes two pixels apart in all it draws. Where the portrait gives the details they go
    anyway; on her teeth and on parted lips nothing covers them, and enlarged they are a lattice. Exactly those go: lines
    four pixels apart keep seven eighths."""
    return cv2.sepFilter2D(x, -1, STRIPES, np.ones(1, np.float32))
_own = threading.local()


def _flow(a, b):
    if not hasattr(_own, "dis"):                        # it keeps its working memory, so each thread has its own
        _own.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _own.dis.calc(a, b, None)


def moments(good, far, blink, reach, short=12):
    """A clip all of her was drawn in, picture by picture -> (which picture of her own blink or 0, how much of her own eyes).
    good: how good the drawn eyes are (0..1); far: how far she is from where the portrait has her, in pixels. Bad only for a
    moment between good ones is a drawn blink, and those smear: her own eyes take their place there, and blink. Eyes that
    stay away (she reads, looks aside, sleeps) are hers as drawn."""
    ok, n = np.asarray(good) > .85, len(good)
    step, much, i, last = [0] * n, np.zeros(n, np.float32), 0, -99
    while i < n:
        j = i
        while j < n and not ok[j]:
            j += 1
        if i < j and 2 <= i and j <= n - 2 and j - i <= short and ok[i - 2:i].all() and ok[j:j + 2].all() and max(far[i - 2:j + 2]) < .8 * reach:
            a = max(i + (j - i - blink) // 2, 8)                # not in its first pictures: another movement may be melted into those
            if blink and j - i >= 3 and i - last > 15 and 0 <= a <= n - blink:      # one blink, not two in a row
                step[a:a + blink] = range(1, blink + 1)
                i, j, last = min(i, a), max(j, a + blink), j
            much[i:j] = 1
            for k in (1, 2, 3):                                 # hers come and go softly
                for q in (i - k, j - 1 + k):
                    if 0 <= q < n:
                        much[q] = max(much[q], 1 - k / 4)
        i = j + 1
    return [(int(s), float(m)) for s, m in zip(step, much)]


class Lids:
    """The eyes as they really are: the portrait's own, and a blink of hers seen from close by (lids.py). They take the place of
    drawn ones that smeared. Drawn blinks do not show any more; she blinks when `apply` is told to."""

    def __init__(self, portrait, cut, places, wide, path):
        """portrait: of the finished size. cut: the part that is drawn. places: the soft spots of both eyes in it, FLOW x FLOW;
        wide: the same for closed ones."""
        z = np.load(path)
        x, y, n = cut
        a, b, w, h = (int(v) for v in z["box"])         # where the close-up lies in the portrait
        e = np.maximum(*wide)
        ys, xs = np.nonzero(e > .01)
        up = n / FLOW
        l, t = max(a, x + int(xs.min() * up) - 4), max(b, y + int(ys.min() * up) - 4)
        r, d = min(a + w, x + int(xs.max() * up) + 4), min(b + h, y + int(ys.max() * up) + 4)
        self.at, self.size, self.up = (l - x, t - y), (r - l, d - t), up        # the patch, in pixels of the cut
        own = portrait[t:d, l:r].astype(np.float32)
        here = lambda e: cv2.resize(e, (n, n), interpolation=cv2.INTER_CUBIC)[self.at[1]:self.at[1] + d - t, self.at[0]:self.at[0] + r - l].clip(0, 1)
        k = here(e)
        self.k = here(np.maximum(*places)), k
        round_ = cv2.GaussianBlur(1 - k, (0, 0), 24) + 1e-3
        self.bank = [own]
        for f in z["frames"]:                           # each in the light of the portrait
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA if w < f.shape[1] else cv2.INTER_CUBIC)[t - b:d - b, l - a:r - a].astype(np.float32)
            light = cv2.GaussianBlur((own - f) * (1 - k)[..., None], (0, 0), 24) / round_[..., None]
            self.bank.append(f + light)
        self.reach = int(.09 * n)                       # how far she may have moved from where the portrait has her

    def __len__(self):
        return len(self.bank) - 1

    def apply(self, img, at, seen, step, much):
        """img: the finished picture (changed). at: where the drawn part begins. seen: (movement, that of the eyes, light) from
        Detail.look. step: 0 the open eyes, or a picture of the blink; much: how much of the drawn eyes they replace. On the way from
        ours to the drawn ones they first slide to where those are: faded into each other there were two pupils."""
        if much < .02:
            return img
        move, own, light = seen
        move, much = move * much + own * (1 - much), min(1, 4 * much)
        (l, t), (w, h) = self.at, self.size
        k = EYES / (self.up * FLOW)
        near = np.s_[int(t * k):int((t + h) * k) + 1, int(l * k):int((l + w) * k) + 1]
        m = min(self.reach, 6 + int(np.abs(move[near]).max()))                  # no more than she really moved
        x0, y0, x1, y1 = max(0, l - m), max(0, t - m), l + w + m, t + h + m
        gx, gy = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
        q = lambda v: cv2.remap(v, (gx + .5) * k - .5, (gy + .5) * k - .5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = q(move)
        gx, gy = gx + d[..., 0] - l, gy + d[..., 1] - t
        c = cv2.remap(self.bank[step], gx, gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) + q(light)
        a = (cv2.remap(self.k[step > 0], gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * much)[..., None]
        s = np.s_[at[1] + y0:at[1] + y1, at[0] + x0:at[0] + x1]
        o = img[s]
        o[:] = (o * (1 - a[:o.shape[0], :o.shape[1]]) + c[:o.shape[0], :o.shape[1]] * a[:o.shape[0], :o.shape[1]]).clip(0, 255).round()
        return img


class Detail:
    lids = None

    def __init__(self, portrait, side, fine=1.5, tell=12.0, alike=(.6, .85), window=5.0, torn=(.35, .8), shut=(.48, .68), open=(.72, .88), cut=None, lids=None, mouth=(.58, .36), judge=(.72, .52)):
        """portrait: BGR, square. side: of the finished pictures. cut: (x, y, side) of what is drawn, in pixels of these. fine: how coarse the details are, in pixels of WORK.
        tell: how different (0..255) the two may be. alike: from which likeness of shape on (0..1), and from which on fully.
        torn: up to which unevenness of the movement (pixels per pixel) details are taken fully, and from which not at all.
        judge: the part of the face (of the width of the mouth) that tells whether the mouth is as in the portrait; mouth: the part
        that gets nothing of the portrait when it is not. The first has to see the skin round the lips, to tell lips a little apart;
        the second was as large, and her chin and the skin beside her mouth went smooth with every word (a quarter of their detail)."""
        self.shut, self.open = shut, open
        self.side, self.f, self.tell, self.alike, self.window, self.torn = side, fine, tell, alike, window, torn
        self.full, self.at, self.edge, self.all = side, (0, 0), None, None
        if cut:
            x, y, n = cut
            portrait = _to(portrait, side)
            self.all, self.at = cp.asarray(np.ascontiguousarray(portrait)), (x, y)
            far = (x > 0, y > 0, x + n < side, y + n < side)
            self.edge = _inside(FLOW, far, .01, .08), _inside(WORK, far, .08, .16)
            portrait, self.side, side = np.ascontiguousarray(portrait[y:y + n, x:x + n]), n, n
        p = _to(portrait, side).astype(np.float32)
        soft = cv2.GaussianBlur(_to(p, WORK), (0, 0), fine)
        f = p - cv2.GaussianBlur(p, (0, 0), fine * side / WORK)
        f = cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)  # reading between the pixels of a larger one blurs less
        self.fine = _Layer(2 * side, 4, np.float16)
        self.fine.set(np.dstack([f, f[..., :1] * 0]).astype(np.float16))
        self.coarse, self.move = _Layer(WORK, 4), _Layer(FLOW, 2)
        self.hue, self.soft = _hue(soft), soft
        self.gray = self._gray(portrait)
        self.places = _places(portrait, mouth=mouth)
        self.judge = self.places and _places(portrait, mouth=judge)[0]
        if lids and self.places and os.path.exists(lids):
            # not up to the brows, they move by themselves; but closed eyes also hide the tips of the drawn lashes
            wide = _places(portrait, eye=(.45, .245, .012))[1:]
            cut = cut or (0, 0, side)                   # all of her was drawn (studio.py): her eyes may be anywhere in it
            self.lids = Lids(_to(portrait, side) if self.all is None else cp.asnumpy(self.all), cut, _places(portrait, eye=(.42, .21, .035))[1:], wide, lids)
            e = np.maximum(*wide)
            self.away = cv2.resize(1 - cv2.dilate(e, np.ones((15, 15), np.uint8)).clip(0, 1), (EYES, EYES), interpolation=cv2.INTER_AREA)
            self.own96 = cv2.resize(self.soft, (EYES, EYES), interpolation=cv2.INTER_AREA)
            self.gap = 6.0 * 1104 / cut[2]
        self.low = _level(_to(portrait, FLOW).astype(np.float32))
        g = np.mgrid[:FLOW, :FLOW].astype(np.float32)
        self.y, self.x = g[0], g[1]
        g = (np.mgrid[:WORK, :WORK].astype(np.float32) + .5)
        self.wy, self.wx = g[0] - .5, g[1] - .5

    @staticmethod
    def _gray(p):
        return cv2.cvtColor(_to(p, FLOW), cv2.COLOR_BGR2GRAY)

    def look(self, img):
        """A drawn picture -> (the coarse layers, how the eyes lie and how good they are). May run in several threads."""
        f = _flow(self._gray(img), self.gray)
        f = cv2.GaussianBlur(f, (0, 0), 2.5)            # skin moves as a sheet; single points that jump would shimmer
        b = cv2.remap(self.low, self.x + f[..., 0], self.y + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        a = _level(_to(img, FLOW).astype(np.float32))
        d = cv2.GaussianBlur(cv2.dilate(_most(cv2.absdiff(a, b)), np.ones((3, 3), np.uint8)), (0, 0), 2)
        # nearly the same, or (eyes, brows, hair: drawn badly, but in their place) the same shape
        a, b = cv2.transform(a, LIGHT), cv2.transform(b, LIGHT)
        w = lambda x: cv2.GaussianBlur(x, (0, 0), self.window)
        same = w(a * b) / np.sqrt((w(a * a) + 4) * (w(b * b) + 4))
        near = np.exp(-(d / self.tell) ** 2)
        whole = self._whole(f, near, same) if self.places else ()
        eyes = whole and (self._round(f, img), whole[1][1]) if self.lids else None
        same = cv2.erode(same, np.ones((11, 11), np.uint8))
        same = ((same - self.alike[0]) / (self.alike[1] - self.alike[0])).clip(0, 1)
        m = np.maximum(near, same * same * (3 - 2 * same))
        for spot, much in whole:
            m = m * (1 - spot) + spot * much
        # where the movement tears and folds (hair in a quick turn) it was guessed wrong: details from there would ripple
        dx, dy = (cv2.Sobel(f, cv2.CV_32F, *o, ksize=1, scale=.5) for o in ((1, 0), (0, 1)))
        torn = cv2.GaussianBlur(cv2.dilate(np.sqrt(cv2.transform(dx * dx + dy * dy, np.ones((1, 2), np.float32))), np.ones((7, 7), np.uint8)), (0, 0), 2)
        m = m * ((self.torn[1] - torn) / (self.torn[1] - self.torn[0])).clip(0, 1)
        m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 1.5), (WORK, WORK))
        soft = cv2.GaussianBlur(_to(img, WORK).astype(np.float32), (0, 0), self.f)
        if self.edge:
            f = f * self.edge[0][..., None]
        g = cv2.resize(f, (WORK, WORK)) * (WORK / FLOW)
        hue = cv2.remap(self.hue, self.wx + g[..., 0], self.wy + g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        c = cv2.multiply(cv2.subtract(cv2.add(soft, hue), _hue(soft)), cv2.merge((m, m, m)))
        if self.edge:                                   # towards the edge the portrait itself, moved less and less
            k = self.edge[1]
            own = cv2.remap(self.soft, self.wx + g[..., 0], self.wy + g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            c, m = c * k[..., None] + own * (1 - k)[..., None], m * k + 1 - k
        return cv2.merge((*cv2.split(c), m)), cv2.multiply(f, (1 / FLOW,) * 4), eyes

    def _round(self, f, img):
        """How the face lies round the eyes (their own movement tells nothing when they close) and how they lie themselves, in
        pixels of the cut, and how much lighter it is there than in the portrait. All EYES x EYES."""
        g = cv2.resize(f, (EYES, EYES), interpolation=cv2.INTER_AREA)
        y, x = np.mgrid[:EYES, :EYES].astype(np.float32)
        k = EYES / FLOW
        mx, my = x + g[..., 0] * k, y + g[..., 1] * k
        w = cv2.remap(self.away, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        n = cv2.GaussianBlur(w, (0, 0), self.gap) + 1e-4
        fill = lambda v: cv2.GaussianBlur(v * w[..., None], (0, 0), self.gap) / n[..., None]
        move = fill(g)
        light = cv2.resize(img, (EYES, EYES), interpolation=cv2.INTER_AREA).astype(np.float32) - cv2.remap(self.own96, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return move * (self.side / FLOW), g * (self.side / FLOW), fill(light)

    def _whole(self, f, near, same):
        """For the mouth and for both eyes together: where they are now, and how much of the portrait's they get."""
        mouth, *eyes, judge = (cv2.remap(s, self.x + f[..., 0], self.y + f[..., 1], cv2.INTER_LINEAR) for s in (*self.places, self.judge))
        in_ = lambda s: s > .5
        low = lambda v, s, p: float(np.percentile(v[in_(s)], p)) if in_(s).sum() > 20 else 0.0
        shut = _ramp(low(near, judge, 12), *self.shut)
        open_ = min(_ramp(low(same, e, 15), *self.open) for e in eyes)
        return (mouth, shut), (eyes[0], open_), (eyes[1], open_)

    def give(self, y, seen):
        """y: the enlarged picture on the graphics card (RGB, square of any size; 0..1) -> the finished one there (side, side, BGR; bytes)."""
        out = cp.empty((self.full, self.full, 3), cp.uint8) if self.all is None else self.all.copy()
        n = -(-self.side // 16) * 16
        PUT((n, n), (16, 16), (cp.ascontiguousarray(y), np.int32(y.shape[1]), out, *map(np.int32, self.at), np.int32(self.full), self.fine.t, self.coarse.set(seen[0]), self.move.set(seen[1]), np.int32(self.side),
                               np.float32(WORK), np.float32(FLOW), np.float32(2)))
        return out
