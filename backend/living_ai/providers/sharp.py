"""The avatar's pictures large, sharp and with the details of the portrait: a child process (avatar_service/sharpen.py). When it is missing
or fails, the same size comes from ordinary enlarging, so the size of the picture never changes in a conversation."""
import asyncio, hashlib, json, logging, os, random, struct, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

log = logging.getLogger("sharp")
OUT, BATCH, FPS = 1536, 24, 25
BROKEN = asyncio.TimeoutError, asyncio.IncompleteReadError, OSError


def _enlarge(j, face=b"", cut=None):
    x = cv2.imdecode(np.frombuffer(j, np.uint8), 1)
    p = cv2.imdecode(np.frombuffer(face, np.uint8), 1) if cut and face else None
    if p is None:
        x = cv2.resize(x, (OUT, OUT), interpolation=cv2.INTER_CUBIC)
    else:                                                 # back into the portrait, fading at the edges
        a, b, n = cut
        p, k = cv2.resize(p, (OUT, OUT), interpolation=cv2.INTER_AREA if len(p) > OUT else cv2.INTER_CUBIC), np.zeros((n, n), np.float32)
        r = n // 12
        k[r:-r, r:-r] = 1
        k = cv2.blur(k, (r, r))[..., None]
        s = np.s_[b:b + n, a:a + n]
        p[s] = (cv2.resize(x, (n, n), interpolation=cv2.INTER_CUBIC) * k + p[s] * (1 - k)).round().astype(np.uint8)
        x = p
    return cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


class Sharp:
    def __init__(self, python=".venv-vfx/Scripts/python.exe", script="avatar_service/sharpen.py", cache="data/sharp",
                 logfile="logs/sharp.log"):
        self.python, self.script, self.cache, self.logfile = python, script, cache, logfile
        self.proc, self.failed, self.ms = None, 0.0, 0
        self.cut = None                                   # (x, y, side) of the part that is drawn, in pixels of OUT
        self.face, self.told = b"", None                  # the portrait whose pictures come, and the one the process knows
        self.lids, self.blink = None, 0                   # a file with a blink of hers (avatar_service/lids.py), and how many pictures it has
        self.hands, self.moves = None, {}                 # a file with her gestures (avatar_service/hands.py): name -> pictures
        self.pool, self.lock = ThreadPoolExecutor(6), asyncio.Lock()

    async def _recv(self, timeout):
        async def read():
            nj, nb = struct.unpack("<II", await self.proc.stdout.readexactly(8))
            return json.loads(await self.proc.stdout.readexactly(nj)), await self.proc.stdout.readexactly(nb)
        return await asyncio.wait_for(read(), timeout)

    async def _start(self):
        if self.proc and self.proc.returncode is None:
            return True
        if not os.path.exists(self.python) or time.time() - self.failed < 60:
            return False
        os.makedirs(os.path.dirname(self.logfile), exist_ok=True)
        with open(self.logfile, "ab") as f:
            self.proc = await asyncio.create_subprocess_exec(
                os.path.abspath(self.python), "-u", self.script, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=f, limit=2**24, creationflags=0x08000000 if os.name == "nt" else 0)
        self.told = None
        await self._recv(60)
        return True

    async def up(self):
        """Its process, started before its first pictures: beside the drawing's own start it is 3 s that nobody waits for."""
        async with self.lock:
            try:
                return await self._start()
            except BROKEN as e:
                await self._broke(e)
                return False

    async def _ask(self, d, b, timeout):
        j = json.dumps(d).encode()
        self.proc.stdin.write(struct.pack("<II", len(j), len(b)) + j + b)
        await self.proc.stdin.drain()
        return await self._recv(timeout)

    async def __call__(self, jpegs, cut=False, blink=None, hand=None, own=False):
        """The same moments, OUT x OUT. cut: they show only the drawn part, and come back within the portrait. blink: for each
        0, or which picture of her blink its eyes are. hand: for each None, or (gesture, which picture of it). own: they are one
        whole clip all of her was drawn in: where a drawn blink smears, her own eyes blink."""
        t = asyncio.ensure_future(self._run(jpegs, self.cut if cut else None, blink, hand, own))
        t.add_done_callback(lambda t: t.cancelled() or t.exception())
        return await asyncio.shield(t)                  # a cancelled caller must not break the framing

    async def _know(self):
        """Its process is up and knows the face."""
        if not await self._start():
            return False
        if self.face and self.told != (now := (self.face, self.cut, self.lids, self.hands)):
            d, _ = await self._ask({"op": "face", "cut": self.cut, "lids": self.lids, "hands": self.hands}, self.face, 30)
            self.told, self.blink, self.moves = now, d.get("blink", 0), d.get("hands", {})
        return True

    async def _broke(self, e=None):
        log.error("sharpening failed, enlarging the ordinary way: %r", e)
        self.failed = time.time()
        await self.close()

    async def _run(self, jpegs, cut, blink=None, hand=None, own=False):
        async with self.lock:
            try:
                if await self._know():
                    d, b = await self._ask({"sizes": [len(x) for x in jpegs], "cut": bool(cut), "blink": blink, "hand": hand, "own": own}, b"".join(jpegs), 15 + len(jpegs) / 4)
                    self.ms, out, o = d["ms"], [], 0
                    for n in d["sizes"]:
                        out.append(b[o:o + n])
                        o += n
                    return out
            except BROKEN as e:
                await self._broke(e)
        loop = asyncio.get_running_loop()
        return await asyncio.gather(*(loop.run_in_executor(self.pool, _enlarge, j, self.face, cut) for j in jpegs))

    def blinks(self, n, keep=(), rnd=None, first=(1.2, 3.0)):
        """When she blinks in n pictures: for each 0 or which picture of the blink. Not near the pictures `keep`, where something joins,
        and in time to be over before the end."""
        rnd, out = rnd or random, [0] * n
        k = int(rnd.uniform(*first) * FPS)
        while self.blink and k + self.blink + 12 < n:
            if any(k - 12 < i < k + self.blink + 12 for i in keep):
                k += 6
                continue
            out[k:k + self.blink] = range(1, self.blink + 1)
            k += self.blink + int(rnd.uniform(1.8, 5.5) * FPS) if rnd.random() > .12 else self.blink + 5       # now and then two at once
        return out

    async def prepared(self, name, jpegs, progress=None, whole=0, joins=(), clips=()):
        """The prepared movement, sharpened once and kept in the cache under `name` (deleted with the character).
        whole: how many at the end show all of the portrait and not only the drawn part; joins: where clips leave from and return to;
        clips: how many pictures each of those at the end has, one clip after the other: each is looked at as one, for its blinks."""
        h = hashlib.sha256((b"8" + open(self.lids, "rb").read() if self.lids else b"5") + self.face + repr((self.cut, whole)).encode())
        for j in jpegs[::97]:
            h.update(j)
        f = os.path.join(self.cache, f"{name}.{len(jpegs)}.{h.hexdigest()[:12]}.npz")
        if os.path.exists(f):
            return await asyncio.to_thread(self._load, f)
        out, part = [], len(jpegs) - whole
        async with self.lock:
            try:
                await self._know()                        # how long a blink of hers is
            except BROKEN:
                await self._broke()
        eyes = self.blinks(part, joins, random.Random(5))
        ends = set(np.cumsum(clips) + part) if self.lids and sum(clips) == whole else ()
        while (i := len(out)) < len(jpegs):
            if i < part:
                out += await self(jpegs[i:min(i + BATCH, part)], cut=True, blink=eyes[i:min(i + BATCH, part)])
            elif ends:
                out += await self(jpegs[i:min(e for e in ends if e > i)], own=True)
            else:
                out += await self(jpegs[i:i + BATCH])
            if progress:
                progress(len(out) / len(jpegs))
        if self.proc and not self.failed:
            self.forget(name)
            os.makedirs(self.cache, exist_ok=True)
            await asyncio.to_thread(self._save, f, out)
        return out

    @staticmethod
    def _load(f):
        z = np.load(f)
        o, d = np.concatenate([[0], np.cumsum(z["sizes"])]), z["data"]
        return [d[o[i]:o[i + 1]].tobytes() for i in range(len(o) - 1)]

    @staticmethod
    def _save(f, jpegs):
        np.savez(f + ".tmp.npz", data=np.frombuffer(b"".join(jpegs), np.uint8), sizes=[len(x) for x in jpegs])
        os.replace(f + ".tmp.npz", f)

    def forget(self, name):
        for x in os.listdir(self.cache) if os.path.isdir(self.cache) else []:
            if x.startswith(name + "."):
                os.remove(os.path.join(self.cache, x))

    async def close(self):
        p, self.proc = self.proc, None
        if p and p.returncode is None:
            p.kill()
            await p.wait()
