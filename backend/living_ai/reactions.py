"""The short word a person says at once when asked something ("רגע.", "אוקיי."), while the answer is still being thought of.
Prepared once for each face and voice, with the mouth moving, while nobody talks; kept beside the face's prepared movement
in Sharp's cache, under the same key, so it is deleted with the character."""
import asyncio, logging, os
import numpy as np
from .timeline import BLEND, MOTION, OUT_SPF, OUT_SR, SPF16, SR16, resample

log = logging.getLogger("reactions")
WORDS = ["אוקיי.", "רגע.", "שנייה.", "טוב.", "אה, רגע.", "בסדר."]
VERSION = 3


class Clip:
    def __init__(self, word, frames, sounds, idle):
        self.word, self.frames, self.sounds = word, frames, sounds
        self.first = idle.thumb(frames[BLEND])
        self.tail, self.next = idle.melt(frames[-1])            # the way back, ready ahead: the clock does not wait


def trim(x, sr, longest):
    """Without the silence round it, and at most `longest` seconds; None if the word itself is longer."""
    n = sr // 100
    e = np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(1))
    on = np.flatnonzero(e > e.max() * .04)
    if not len(on) or e.max() < .005:
        return None
    x = x[max(0, on[0] - 3) * n:(on[-1] + 5) * n].astype(np.float32)
    if len(x) > longest * sr:
        return None
    k = min(len(x), sr // 50)
    x[-k:] *= np.linspace(1, 0, k)
    return x


def poses(idle, n=2):
    """Idle frames that look the most like all the others: from there a clip fits wherever she happens to be."""
    i = np.array([i for i in range(MOTION, idle.end - 30, 5) if not idle.busy[i]])
    t = idle.t[i]
    near, out = np.full(len(i), np.inf), []
    d = np.stack([np.abs(t - x).mean(1) for x in t])
    for _ in range(min(n, len(i))):
        k = int(np.minimum(d, near).mean(1).argmin())
        out.append(int(i[k]))
        near = np.minimum(near, d[k])
    return out


async def prepare(avatar, tts, speak, voice, key, idle, clear):
    """The clips of this face and voice, from the cache or made now. speak(f, *a) runs the voice engine on its own thread;
    clear() says whether nobody needs the avatar at this moment."""
    speaks, named = getattr(tts, "sure", tts.synthesize), getattr(tts, "named", str)(voice)
    f = os.path.join(avatar.sharp.cache, f"{key}.react-{named}.{len(idle.f)}.v{VERSION}.npz")
    if os.path.exists(f):
        z = await asyncio.to_thread(lambda: dict(np.load(f)))
    else:
        N, z = avatar.chunk, {"words": [], "sizes": [], "data": [], "sound": []}
        at = await asyncio.to_thread(poses, idle)
        for w in WORDS:
            x = trim(await speak(speaks, w, voice), tts.sample_rate, (N - 5) / 25)
            if x is None:
                log.info("no reaction from %s in the voice %s: too long or silent", w, voice)
                continue
            lo, hi = resample(x, tts.sample_rate, SR16), resample(x, tts.sample_rate, OUT_SR)
            lo, hi = (np.pad(y, (3 * n, N * n))[:N * n] for y, n in ((lo, SPF16), (hi, OUT_SPF)))      # 3 frames for the mouth to open
            for k in at:
                while not clear():
                    await asyncio.sleep(1)
                p = await avatar.finish(await avatar.generate(k, lo))
                z["words"].append(w)
                z["sizes"].append([len(j) for j in p])
                z["data"].append(np.frombuffer(b"".join(p), np.uint8))
                z["sound"].append((hi.clip(-1, 1) * 32767).astype(np.int16))
        if not z["words"]:
            return []
        z["data"] = np.concatenate(z["data"])
        os.makedirs(avatar.sharp.cache, exist_ok=True)

        def save():
            np.savez(f + ".tmp.npz", **z)
            os.replace(f + ".tmp.npz", f)
        await asyncio.to_thread(save)

    def load():
        out, o, data = [], 0, np.asarray(z["data"]).tobytes()
        for w, sizes, s in zip(z["words"], z["sizes"], z["sound"]):
            fr = []
            for n in sizes:
                fr.append(data[o:o + n])
                o += int(n)
            out.append(Clip(str(w), fr, (s.astype(np.float32) / 32767).reshape(-1, OUT_SPF), idle))
        return out
    return await asyncio.to_thread(load)
