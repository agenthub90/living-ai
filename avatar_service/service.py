"""Avatar rendering service. Runs in WSL as a child of the backend and talks over stdin/stdout,
so nothing listens on the network and it ends together with the backend.

A message is: uint32 LE json length, uint32 LE binary length, json, binary.
  {"op":"avatar","image":<path>}     select a face -> {"op":"progress","done":0..1}* {"op":"avatar_ok","sizes":[...],"acts":[[name,at,n]]} + idle JPEGs,
                                     then n JPEGs of each act: what she does when left alone, from idle frame `at` back to it
  {"op":"gen","idle":k} + s16le 16 kHz audio (15360 samples = 24 frames)
                                     k >= 9: start talking, continuing from idle frame k-1; null: go on
                                     -> {"op":"chunk","ms":t,"sizes":[...]} + JPEGs
  {"op":"faster"}                    nobody is here for a while: compile the drawing (a quarter faster), which holds everything up for
                                     about 13 s -> {"op":"faster_ok","state":"on" | "preparing": ask again later | "off": not on this computer}
The pictures are 512 x 512, or 384 x 384 while the GPU is too slow for that (a laptop in its silent mode), and then,
if that is still too slow, with three of the four denoising steps.
Idle movement is rendered once per face and cached, so the GPU is free while nobody is talking.
"""
import argparse, hashlib, json, logging, os, shutil, struct, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from seam import seam

log = logging.getLogger("avatar")
FPS, SR, CHUNK, MOTION, SPF, CTX = 25, 16000, 24, 9, 640, 200
BIG, SMALL = 512, 384
SLOW, FAST = .84, .76          # seconds a chunk may take before a lighter way of drawing / to come back to a better one
RATIO, QUICK = 1.6, .78        # what a chunk costs: BIG, and SMALL with a step less, against SMALL
OF_SIZE = ("target_h", "target_w", "lat_h", "lat_w", "cond_image_tensor_dict", "ref_img_latent_dict", "original_color_reference",
           "ref_img_latent")            # what the pipeline keeps for one size of picture


def calm(v, s=3):
    """Softens the colour differences of 1,C,T,H,W pictures and leaves their brightness as it is."""
    y = (v * torch.tensor([.299, .587, .114], device=v.device, dtype=v.dtype).view(1, 3, 1, 1, 1)).sum(1, keepdim=True)
    n = 3 * s
    k = torch.exp(-torch.arange(-n, n + 1, device=v.device, dtype=torch.float32)**2 / (2 * s * s))
    k = (k / k.sum()).to(v.dtype).expand(3, 1, -1)
    c = (v - y)[0].transpose(0, 1)
    c = F.conv2d(F.pad(c, (n, n, 0, 0), mode="replicate"), k[:, :, None], groups=3)
    c = F.conv2d(F.pad(c, (0, 0, n, n), mode="replicate"), k[..., None], groups=3)
    return y + c.transpose(0, 1)[None]


class FastVAE:
    """The pipeline's VAE in fp16 / channels-last (the pipeline itself runs in bf16)."""

    held = None                                 # the last frames of a chunk; encoded only after the chunk was sent
    hold = False

    def __init__(self, vae):
        self.v = vae
        vae.model.to(torch.float16)
        for q in vae.model.parameters():
            if q.ndim == 5:
                q.data = q.data.to(memory_format=torch.channels_last_3d)

    def encode(self, x):
        if self.hold:
            self.held = x
            return None
        if x.shape[2] == MOTION:                # what the next chunk goes on from: see Renderer.steady
            x = calm(x)
        return self.v.encode(x.to(torch.float16)).to(torch.bfloat16)

    def decode(self, z):
        return self.v.decode(z.to(torch.float16))


class Renderer:
    fast = False                                # is the drawing compiled
    HOLD, fell = 10, 0.0                        # seconds after it got too slow until larger pictures are tried again

    def __init__(self, repo, models, steps, idle_s, cache):
        os.chdir(repo)
        sys.path.insert(0, repo)
        import flash_head.src.pipeline.flash_head_pipeline as M
        M.COMPILE_MODEL = M.COMPILE_VAE = False
        M.print = lambda *a, **k: None
        from flash_head import inference as inf
        self.inf = inf
        self.p = inf.get_pipeline(world_size=1, ckpt_dir=f"{models}/flashhead", model_type="lite",
                                  wav2vec_dir=f"{models}/wav2vec2")
        torch.cuda.set_per_process_memory_fraction(min(1.0, 6.2 * 2**30 / torch.cuda.mem_get_info()[1]))  # room for the LLM
        torch.backends.cudnn.benchmark = True
        self.p.vae = FastVAE(self.p.vae)
        inf.infer_params["sample_steps"] = steps
        self.jpeg = ThreadPoolExecutor(6)
        self.fitted = 0                         # when it was last measured how fast the card is
        self.idle_chunks, self.cache = max(2, round(idle_s * FPS / CHUNK)), cache

    def select(self, image, progress=lambda x: None, key=None, cut=None):
        """Loads a face and returns its idle movement as JPEGs (rendered on first use). cut: only this part of the picture is
        drawn, (x, y, side) as parts of its side."""
        key = key or hashlib.sha256(open(image, "rb").read() + b"v4 %d" % self.idle_chunks).hexdigest()[:20]
        if cut:
            x = cv2.imread(image)
            a, b, n = (round(v * x.shape[0]) for v in cut)
            image = f"/tmp/living-ai-cut-{os.getpid()}.png"         # the pipeline wants a file
            cv2.imwrite(image, x[b:b + n, a:a + n])
        self.sizes, way = {}, (self.size, self.quick) if self.fitted else None
        for n in (SMALL, BIG):
            self.inf.infer_params.update(height=n, width=n)
            self.inf.get_base_data(self.p, cond_image_path_or_dir=image, base_seed=9999, use_face_crop=False)
            self.sizes[n] = {k: getattr(self.p, k) for k in OF_SIZE}
        if cut:
            os.remove(image)
        self.all_steps = list(self.p.timesteps)
        self.use(BIG)
        self.tail = self.end = None             # what the next chunk goes on from, and the last picture that was shown
        self.audio = np.zeros(CTX * SPF, np.float32)
        f = os.path.join(self.cache, key + ".npz")
        if not os.path.exists(f):
            j = []
            for i in range(self.idle_chunks):
                j += self.gen(None, np.zeros(CHUNK * SPF, np.float32), 95)
                progress((i + 1) / self.idle_chunks)
            os.makedirs(self.cache, exist_ok=True)
            np.savez(f + ".tmp.npz", data=np.frombuffer(b"".join(j), np.uint8), sizes=[len(x) for x in j], cut=cut or [])
            os.replace(f + ".tmp.npz", f)
        z = np.load(f)
        o = np.concatenate([[0], np.cumsum(z["sizes"])])
        d = z["data"]
        self.idle = [d[o[i]:o[i + 1]].tobytes() for i in range(len(o) - 1)]
        acts, extra = [], []
        if os.path.exists(f := os.path.join(self.cache, key + ".acts.npz")):       # made by studio.py
            z = np.load(f)
            o, d = np.concatenate([[0], np.cumsum(z["sizes"])]), z["data"]
            acts = json.loads(str(z["acts"]))
            extra = [d[o[i]:o[i + 1]].tobytes() for i in range(len(o) - 1)]
        self.fit(way)
        return self.idle + extra, acts

    def use(self, size, quick=False):
        self.size, self.quick = size, quick
        for k, v in self.sizes[size].items():
            setattr(self.p, k, v)
        self.p.timesteps = [t for i, t in enumerate(self.all_steps) if not quick or i != 1]

    def fit(self, way):
        """After choosing a face: the largest pictures this GPU can draw in time now, warmed up. When another face was
        drawn a moment ago that is known, and one chunk to wake the card is enough."""
        still = np.zeros(CHUNK * SPF, np.float32)
        if way and way[0] == BIG and time.time() - self.fitted < 300:      # small ones may only mean that it was busy then
            self.use(*way)
            self.gen(MOTION, still)
            return
        self.fitted = time.time()
        for size in (BIG, SMALL):                                          # measured, not guessed from the small ones
            self.use(size)
            for _ in range(2 if size == BIG else 1):
                t = time.time()
                self.gen(MOTION, still)
                self.took = time.time() - t
            log.info("%.2f s a chunk with pictures of %d", self.took, size)
            if self.took <= SLOW:
                break
        else:
            self.choose()

    def choose(self):
        """How the next chunk is drawn, from how long the last ones took: full size, small, or small and one step less
        (as sharp, but the eyes smear a little in the middle of a blink: still better than a voice that halts)."""
        ways = [(SMALL, True, QUICK), (SMALL, False, 1), (BIG, False, RATIO)]
        if len(self.all_steps) != 5:
            ways = ways[1:]
        now = next(i for i, w in enumerate(ways) if w[:2] == (self.size, self.quick))
        to = now - 1 if self.took > SLOW else now + 1
        if not 0 <= to < len(ways):
            return
        took = self.took * ways[to][2] / ways[now][2]
        if to < now:
            self.fell = time.time()
        if to < now or took < FAST and time.time() - self.fell > self.HOLD:
            log.info("%.2f s a chunk: pictures of %d, %s", self.took, ways[to][0], "a step less" if ways[to][1] else "all steps")
            self.took = took
            self.use(*ways[to][:2])

    def faster(self):
        """Compiles the drawing of full-size pictures and warms it up; what does not fit it later (small pictures) is drawn as
        before and never compiled in the middle of a conversation. If it fails she draws as before."""
        m, d, way, still = self.p.model, self.p.vae.v.model.decoder, (self.size, self.quick), np.zeros(CHUNK * SPF, np.float32)
        plain, t0 = (m.forward, d.forward), time.time()
        try:
            torch.compiler.set_stance("default")
            m.forward, d.forward = torch.compile(m.forward), torch.compile(d.forward)
            self.use(BIG)
            for idle in (MOTION, None, None, None):
                t = time.time()
                self.gen(idle, still)
                took = time.time() - t
            torch.compiler.set_stance("eager_on_recompile")
            self.fast, self.took, self.fitted = True, took, time.time()
            log.info("compiled in %.0f s: %.2f s a chunk with pictures of %d", time.time() - t0, took, BIG)
            if took > SLOW:
                self.use(*way)
        except Exception:
            m.forward, d.forward = plain
            log.exception("not compiled: she draws as before")
            self.use(*way)
        return self.fast

    @torch.no_grad()
    def go_on(self):
        """Prepares what the next chunk goes on from: the last frames of the one before."""
        if self.tail is not None:
            x, self.tail = self.tail, None
            if x.shape[-1] != self.size:
                x = F.interpolate(x[0].transpose(0, 1).float(), size=(self.size, self.size), mode="bicubic", antialias=True)
                x = x.clamp(-1, 1).transpose(0, 1)[None]
            self.p.latent_motion_frames = self.p.vae.encode(x)
            self.steady()

    def steady(self, pull=.15):
        """Every chunk goes on from the last frames of the one before, so small faults pile up: after four seconds there
        were patches of colour on the skin and halos round the hair. Calm colours (FastVAE.encode), the statistics of the
        portrait and a little of the portrait itself keep them clean."""
        x = self.p.latent_motion_frames
        r = self.p.ref_img_latent[:, :x.shape[1]]
        mean, std = (lambda v: v.mean((1, 2, 3), keepdim=True)), (lambda v: v.std((1, 2, 3), keepdim=True))
        self.p.latent_motion_frames = ((x - mean(x)) / std(x) * std(r) + mean(r)) * (1 - pull) + r * pull

    @torch.no_grad()
    def gen(self, idle, pcm, quality=93):
        if idle is not None:
            small = lambda x: x if x.shape[0] == self.size else cv2.resize(x, (self.size, self.size), interpolation=cv2.INTER_AREA)
            m = np.stack([small(cv2.imdecode(np.frombuffer(j, np.uint8), 1)[..., ::-1]) for j in self.idle[idle - MOTION:idle]])
            self.end = m[-1]
            m = torch.from_numpy(m).cuda().permute(3, 0, 1, 2)[None].float() / 127.5 - 1
            self.p.latent_motion_frames = self.p.vae.encode(m)
            self.audio = np.zeros(CTX * SPF, np.float32)            # the 8 s before this chunk
        else:
            self.go_on()
        self.audio = np.concatenate([self.audio, pcm])[-CTX * SPF:]
        emb = self.inf.get_audio_embedding(self.p, self.audio, CTX - 33, CTX)
        self.p.vae.hold = True
        try:
            video = self.p.generate(emb.to(self.p.device))[:, MOTION - 1:]  # C,T,H,W in [-1,1]; the first is the moment before
        finally:
            self.p.vae.hold = False
        self.tail = self.p.vae.held
        rgb = ((video + 1) * 127.5).clamp(0, 255).byte().permute(1, 2, 3, 0).cpu().numpy()
        before, rgb = rgb[0], rgb[1:].copy()
        if self.end is not None:
            seam(before, self.end if len(self.end) == self.size else cv2.resize(self.end, (self.size, self.size), interpolation=cv2.INTER_AREA), rgb)
        self.end = rgb[-1]
        enc = lambda f: cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
        return list(self.jpeg.map(enc, rgb))


class Awake:
    """While the answer is being thought of the graphics card falls to a third of its speed within a second, and the first
    moment of the answer, the one everybody waits for, is drawn slowly. A little work keeps it up."""
    def __init__(self):
        self.until, self.go = 0.0, threading.Event()
        threading.Thread(target=self.run, daemon=True).start()

    def ask(self, s):
        self.until = time.time() + min(s, 30)
        self.go.set()

    def run(self):
        x = None
        while True:
            self.go.wait()
            if x is None:
                x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
            if time.time() > self.until:
                self.go.clear()
                continue
            (x @ x).sum().item()
            time.sleep(.002)


class Faster:
    """Compiling takes a minute and a half the first time and 13 s once its results are on the disk. So the first time is the work
    of a process beside this one, which makes way as soon as somebody talks."""
    ROOM = 7 * 2**30                            # what that process needs of the graphics card

    def __init__(self, a, r):
        self.a, self.r, self.child, self.off = a, r, None, False
        name = "|".join((torch.__version__, torch.cuda.get_device_name(0), open(__file__, encoding="utf8").read()))
        self.dir = os.path.join(a.compiled, hashlib.sha256(name.encode()).hexdigest()[:12])
        self.made = os.path.join(self.dir, "made")
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = self.dir
        import torch._inductor.config as c
        c.compile_threads = 4 if a.prepare else 1               # here everything is on the disk: no helpers that stay behind, 24 of them

    def state(self, image, key):
        if self.r.fast:
            return "on"
        if self.off:
            return "off"
        if os.path.exists(self.made):
            self.off = not self.r.faster()
            return "off" if self.off else "on"
        if self.child and self.child.poll() is None:
            return "preparing"
        if self.child and self.child.returncode > 0 or torch.cuda.mem_get_info()[0] < self.ROOM:
            log.info("the drawing stays as it is: %s", "compiling failed" if self.child else "no room to compile it")
            self.off = True
            return "off"
        a = self.a
        self.child = subprocess.Popen(["nice", "-n", "19", sys.executable, "-u", os.path.abspath(__file__), "--prepare", key, "--image", image, "--repo", a.repo,
                                       "--models", a.models, "--steps", str(a.steps), "--idle", str(a.idle), "--cache", a.cache, "--compiled", a.compiled],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        return "preparing"

    def make_way(self):
        if self.child and self.child.poll() is None:
            self.child.terminate()

    def prepare(self, key):
        os.makedirs(self.dir, exist_ok=True)
        self.r.select(self.a.image, key=key)
        if not self.r.faster():
            sys.exit(1)
        open(self.made, "w").close()
        for old in os.listdir(self.a.compiled):                 # of an earlier version
            if old != os.path.basename(self.dir):
                shutil.rmtree(os.path.join(self.a.compiled, old), ignore_errors=True)


def main(a, rx, tx):
    def send(d, blob=b""):
        j = json.dumps(d).encode()
        tx.write(struct.pack("<II", len(j), len(blob)) + j + blob)
        tx.flush()

    r, awake, face = Renderer(a.repo, a.models, a.steps, a.idle, a.cache), Awake(), None
    faster = Faster(a, r)
    if a.prepare:
        return faster.prepare(a.prepare)
    send({"op": "ready", "fps": FPS, "chunk": CHUNK, "image": a.image})
    while len(h := rx.read(8)) == 8:
        nj, nb = struct.unpack("<II", h)
        m, blob = json.loads(rx.read(nj)), rx.read(nb)
        try:
            t, more = time.time(), {}
            if m["op"] == "faster":
                state = faster.state(*face) if face else "preparing"
                send({"op": "faster_ok", "state": state, "sizes": [], "ms": round((time.time() - t) * 1000)})
                continue
            faster.make_way()
            if m["op"] == "awake":
                awake.ask(m["s"])
                send({"op": "awake_ok", "sizes": [], "ms": 0})
                continue
            awake.go.clear()
            if m["op"] == "avatar":
                j, more["acts"] = r.select(m["image"] or a.image, lambda x: send({"op": "progress", "done": round(x, 3)}), m.get("key"), m.get("cut"))
                log.info("face ready in %.0f s, pictures of %d, %.1f GB", time.time() - t, r.size, torch.cuda.max_memory_allocated() / 2**30)
                op, face = "avatar_ok", m.get("key") and (m["image"] or a.image, m["key"])
            elif m["op"] == "gen":
                pcm = np.frombuffer(blob, "<i2").astype(np.float32) / 32768
                if len(pcm) != CHUNK * SPF:
                    raise ValueError("wrong audio length")
                j, op = r.gen(m["idle"], pcm), "chunk"
                r.took = .5 * r.took + .5 * (time.time() - t)
            else:
                raise ValueError("unknown op")
            send({"op": op, "sizes": [len(x) for x in j], "ms": round((time.time() - t) * 1000)} | more, b"".join(j))
            if op == "chunk":
                r.choose()                      # before go_on: it prepares the next chunk in that chunk's size
                r.go_on()                       # while the pictures are on their way
        except Exception as e:
            log.exception("request failed")
            send({"op": "error", "error": repr(e)})
    faster.make_way()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    h = os.path.expanduser("~/living-ai")
    p.add_argument("--repo", default=h + "/flashhead")
    p.add_argument("--models", default=h + "/models")
    p.add_argument("--image", default=h + "/flashhead/examples/girl.png")
    p.add_argument("--steps", type=int, default=4, help="denoising steps; with 2 the eyes melt when she blinks and the face blurs while she talks")
    p.add_argument("--idle", type=float, default=58, help="seconds of idle movement to prepare")
    p.add_argument("--cache", default=h + "/idle")
    p.add_argument("--compiled", default=h + "/compiled", help="where the results of compiling are kept")
    p.add_argument("--prepare", metavar="KEY", help="only compile the drawing for later, with this prepared face")
    tx = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                       # anything a library prints goes to the log, not into the stream
    main(p.parse_args(), sys.stdin.buffer, tx)
