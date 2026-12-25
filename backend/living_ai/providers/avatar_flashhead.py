"""Runs avatar_service/service.py inside WSL as a child process and talks to it through pipes."""
import asyncio, hashlib, json, logging, os, struct, time
import cv2
import numpy as np
from .sharp import OUT, Sharp

log = logging.getLogger("avatar")


CHUNK_SOUND = 24 * 640                               # samples of 16 kHz that one drawing takes


class AvatarError(RuntimeError):
    pass


def installed(what, otherwise):
    """What setup/install.ps1 chose for this computer."""
    try:
        with open("data/setup.json", encoding="utf-8-sig") as f:
            return json.load(f)[what]
    except (OSError, ValueError, KeyError):
        return otherwise


DISTRO = installed("distro", "Ubuntu")          # the Linux she is drawn in: one of its own where setup/install.ps1 made it


def wsl_path(p):
    p = os.path.abspath(p).replace("\\", "/")
    return f"/mnt/{p[0].lower()}{p[2:]}"


def cut_of(face, model="assets/yunet.onnx", least=.72, room=1.42):
    """The part of the portrait worth drawing, a square round the face: (x, y, side) in pixels of OUT, or None for all of it.
    Eyes and lips get more of the renderer's 512 pixels that way: of the whole portrait an eye had forty, and a blink smeared."""
    p = cv2.imdecode(np.frombuffer(face, np.uint8), 1)
    if p is None or p.shape[0] != p.shape[1] or not os.path.exists(model):
        return None
    d = cv2.FaceDetectorYN.create(model, "", (640, 640), .6).detect(cv2.resize(p, (640, 640), interpolation=cv2.INTER_AREA))[1]
    if d is None:
        return None
    x, y, w, h = max(d, key=lambda r: r[2] * r[3])[:4] / 640
    n = max(least, room * float(h))
    if n > .92:
        return None
    n = round(n * OUT / 16) * 16
    at = lambda c: int(np.clip(round(float(c) * OUT - n / 2), 0, OUT - n))
    return [at(x + w / 2), at(y + h / 2), n]


class FlashHeadAvatar:
    chunk = 24

    def __init__(self, script="avatar_service/service.py", distro=None, python="$HOME/living-ai/venv-avatar/bin/python",
                 args="", log="logs/avatar.log"):
        self.cmd = ["wsl.exe", "-d", distro or DISTRO, "--", "bash", "-s"]
        self.boot = f"exec {python} -u '{wsl_path(script)}' {args}\n"
        self.log, self.proc, self.last_ms, self.acts = log, None, 0, []
        self._lock = asyncio.Lock()
        self.sharp = Sharp()

    @staticmethod
    def _key(face):
        """Under which name everything prepared for this face is kept."""
        return hashlib.sha256(face + b"v5 60").hexdigest()[:20]

    def can(self, image):
        """Whether this character can be drawn here."""
        return True

    async def _send(self, d, blob=b""):
        j = json.dumps(d).encode()
        self.proc.stdin.write(struct.pack("<II", len(j), len(blob)) + j + blob)
        await self.proc.stdin.drain()

    async def _recv(self, timeout):
        out = self.proc.stdout

        async def read():
            nj, nb = struct.unpack("<II", await out.readexactly(8))
            return json.loads(await out.readexactly(nj)), await out.readexactly(nb)
        try:
            d, b = await asyncio.wait_for(read(), timeout)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError) as e:
            p = self.proc
            await self.close()                          # out of step: only a new process is safe
            raise AvatarError(f"avatar process: {e!r}, exit code {p and p.returncode}") from e
        if d["op"] == "error":
            raise AvatarError(d["error"])
        return d, b

    async def forget(self, face):
        """A deleted character leaves nothing behind: its prepared movement goes too. face: the bytes of its picture."""
        key, old = self._key(face), hashlib.sha256(face + b"v4 60").hexdigest()[:20]       # until 0.2.1
        self.sharp.forget(key)
        self.sharp.forget(old)
        p = await asyncio.create_subprocess_exec(*self.cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
                                                 stderr=asyncio.subprocess.DEVNULL, creationflags=0x08000000)
        await p.communicate(f'rm -rf -- "$HOME/living-ai/idle/{key}".* "$HOME/living-ai/idle/{old}".*\n'.encode())

    async def connect(self):
        await self.close()
        os.makedirs(os.path.dirname(self.log), exist_ok=True)
        with open(self.log, "ab") as f:
            self.proc = await asyncio.create_subprocess_exec(
                *self.cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=f, limit=2**24,
                creationflags=0x08000000)               # no console window
        self.fast = "preparing"
        self.proc.stdin.write(self.boot.encode())
        self.warming = asyncio.ensure_future(self.sharp.up())           # meanwhile; whoever needs it first waits for it there
        self.warming.add_done_callback(lambda t: t.cancelled() or t.exception())
        await self._recv(240)
        if os.environ.get("LIVING_AI_FIRST"):
            await self._first()

    async def _first(self):
        """Before the builds that share this Linux with it: with fifteen cores taken by one, a second of pictures took two.
        Only root may do that, and only the priority of this one process changes."""
        try:
            p = await asyncio.create_subprocess_exec("wsl.exe", "-d", self.cmd[2], "-u", "root", "--", "bash", "-s", stdin=asyncio.subprocess.PIPE,
                                                     stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, creationflags=0x08000000)
            await asyncio.wait_for(p.communicate(b"for p in $(pgrep -f '^[^ ]*venv-avatar/bin/python -u .*avatar_service/service.py'); do "
                                                 b"ls /proc/$p/task | xargs renice -n -10 -p; done\n"), 10)
        except (OSError, asyncio.TimeoutError):
            pass                                        # only slower

    @property
    def connected(self):
        return self.proc is not None and self.proc.returncode is None

    async def close(self):
        await self.sharp.close()
        p, self.proc = self.proc, None
        if p and p.returncode is None:
            p.stdin.close()                             # end of input ends the service
            try:
                await asyncio.wait_for(p.wait(), 5)
            except asyncio.TimeoutError:
                p.kill()

    async def _ask(self, d, blob=b"", timeout=10, progress=None):
        async def go():
            async with self._lock:                      # replies come back in order
                if not self.connected:
                    raise AvatarError("avatar process is not running")
                await self._send(d, blob)
                while True:
                    d2, b = await self._recv(timeout)
                    if d2["op"] != "progress":
                        break
                    if progress:
                        progress(d2["done"])
                self.fast = d2.get("state", self.fast)
                self.last_ms, self.acts, out, o = d2["ms"], d2.get("acts", self.acts), [], 0
                for n in d2["sizes"]:
                    out.append(b[o:o + n])
                    o += n
                return out
        t = asyncio.ensure_future(go())
        t.add_done_callback(lambda t: t.cancelled() or t.exception())
        return await asyncio.shield(t)                  # a cancelled caller must not break the framing

    async def select(self, image=None, progress=None):
        """Returns the idle movement of this face (JPEGs at 25 fps) and its acts: (name, idle frame, JPEGs).
        The first time takes about a minute."""
        key, face, cut, ask = "default", b"", None, {}
        if image:
            with open(image, "rb") as g:
                face = g.read()
            key, cut = self._key(face), await asyncio.to_thread(cut_of, face)
            ask = {"key": key, "cut": cut and [v / OUT for v in cut]}
        t0 = time.perf_counter()
        f = await self._ask({"op": "avatar", "image": image and wsl_path(image)} | ask, timeout=60, progress=progress and (lambda x: progress(x * .6)))
        t1 = time.perf_counter()
        beside = lambda n: p if cut and image and os.path.exists(p := os.path.join(os.path.dirname(image), n)) else None
        self.sharp.face, self.sharp.cut, self.sharp.lids, self.sharp.hands = face, cut, beside("lids.npz"), beside("hands.npz")
        f = await self.sharp.prepared(key, f, progress and (lambda x: progress(.6 + x * .4)), whole=sum(n for _, _, n in self.acts),
                                      joins=[a for n, a, _ in self.acts if "~" not in n], clips=[n for _, _, n in self.acts])     # a round leaves from a picture of its clip, not from the idle movement
        t2 = time.perf_counter()
        await self.sharp(f[:self.chunk])                # its process is up and warm before the first word
        log.info("her face in %.1f s: drawn pictures %.1f, sharp ones %.1f, the sharpener up %.1f", time.perf_counter() - t0, t1 - t0, t2 - t1, time.perf_counter() - t2)
        acts, o = [], len(f) - sum(n for _, _, n in self.acts)
        idle = f[:o]
        for name, at, n in self.acts:
            acts.append((name, at, f[o:o + n]))
            o += n
        return idle, acts

    async def generate(self, idle, pcm16k):
        """24 talking frames: from idle frame `idle` on, or (None) going on from the previous chunk. They still go through `finish`."""
        if idle is not None:
            self.eyes = []
        return await self._ask({"op": "gen", "idle": idle}, (np.clip(pcm16k, -1, 1) * 32767).astype("<i2").tobytes())

    async def awake(self, s=20):
        """An answer is on its way: the graphics card should be at full speed when it comes. Until the next chunk, at most `s`."""
        if self.connected:
            await self._ask({"op": "awake", "s": s})

    fast = "off"                                        # "on", "preparing": can still become faster, "off": as fast as it gets here

    async def faster(self):
        """Nobody is here: a good moment to compile the drawing. Asked again and again until it is done; the last step holds the
        process up for about 13 s."""
        if self.connected and self.fast == "preparing":
            await self._ask({"op": "faster"}, timeout=200)

    eyes = hand = ()                                    # what her eyes and her hand do in the pictures to come
    HAND_AFTER = 4                                      # pictures of an answer before the hand comes up

    def gestures(self):
        """What her hands can do: name -> how many pictures it takes, from the first word it goes with."""
        return {k: n + self.HAND_AFTER for k, n in self.sharp.moves.items()}

    def gesture(self, name, after=0):
        """Her hand does this from the picture `after` those drawn so far; None: nothing any more. One at a time: while her hand
        is up another does not begin."""
        n = self.sharp.moves.get(name, 0)
        if name is None or not n:
            self.hand = []
        elif not any(self.hand):
            self.hand = [None] * (after + self.HAND_AFTER) + [(name, i) for i in range(n)]

    async def finish(self, frames, last=False):
        """last: she is about to be silent; no blink begins now that would be cut off."""
        n = len(frames)
        while len(self.eyes) < n:
            self.eyes = [*self.eyes, *self.sharp.blinks(250, first=(1.0, 3.2))]
        now, self.eyes = list(self.eyes[:n]), self.eyes[n:]
        if last and 1 in now:
            now[now.index(1):], self.eyes = [0] * (n - now.index(1)), []
        hand, self.hand = self.hand[:n], self.hand[n:]
        return await self.sharp(frames, cut=True, blink=now, hand=[*hand, *[None] * (n - len(hand))] if hand else None)
