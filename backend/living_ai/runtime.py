"""Starts the local engines when a device connects, watches over them, and frees the GPU when nobody is there and somebody else needs it."""
import asyncio, ctypes, logging, os, subprocess, time
from aiohttp import ClientSession, ClientTimeout
from .providers.avatar_flashhead import AvatarError, FlashHeadAvatar
from .providers.avatar_light import LightAvatar, wanted
from .providers.llm_agenthub import AgentHubLLM, settings
from .providers.llm_hub import AgentHubMCP
from .providers.llm_llama import OpenAICompatLLM
from .choices import Choices
from .timeline import Idle
from .turns import Turns

log = logging.getLogger("runtime")


def needed_elsewhere(room=5000):
    """Why the memory she holds on the graphics card is missed, or "": a game or another program left less than `room` MB of it,
    or the computer runs on its battery. Otherwise she stays up: that costs no power, and coming up again takes 11 to 24 s.
    A card that does not say how much is free is not a reason: she was freed without one, and the next to come waited."""
    if os.name == "nt":
        s = (ctypes.c_ubyte * 12)()
        if ctypes.windll.kernel32.GetSystemPowerStatus(s) and s[0] == 0:
            return "the computer runs on its battery"
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
                           creationflags=0x08000000 if os.name == "nt" else 0).stdout
        free = int(o.split()[0])
        return f"only {free} MB of it are free" if free < room else ""
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as e:
        log.warning("the graphics card did not say how much of it is free: %r", e)
        return ""


class LlamaServer:
    def __init__(self, exe="third_party/llama/llama-server.exe", model="models/gemma26b/gemma-4-26B_q4_0-it.gguf",
                 mmproj="models/gemma26b/gemma-4-26B-it-mmproj.gguf", port=8081, cpu_moe=int(os.environ.get("LIVING_AI_CPU_MOE", 6)), ctx=8192):
        self.port, self.proc = port, None
        self.cmd = [os.path.abspath(exe), "-m", model, "--host", "127.0.0.1", "--port", str(port), "-ngl", "99", "-c", str(ctx), "-np", "1",
                    "--jinja", "--n-cpu-moe", str(cpu_moe), "--no-webui", "--cache-ram", "1024"]
        if mmproj and os.path.exists(mmproj):
            self.cmd += ["--mmproj", mmproj]                   # on the GPU: 28 s a picture on the CPU

    @property
    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    async def start(self):
        if self.alive:
            return
        with open("logs/llm.log", "wb") as f:
            self.proc = subprocess.Popen(self.cmd, stdout=f, stderr=f, stdin=subprocess.DEVNULL, creationflags=0x08000000)
        async with ClientSession(timeout=ClientTimeout(total=2)) as s:
            for _ in range(240):
                if not self.alive:
                    raise RuntimeError("llama-server ended, see logs/llm.log")
                try:
                    async with s.get(f"http://127.0.0.1:{self.port}/health") as r:
                        if r.status == 200:
                            return
                except Exception:
                    pass
                await asyncio.sleep(0.5)
        raise RuntimeError("llama-server did not become ready")

    def stop(self):
        if self.alive:
            self.proc.kill()
            self.proc.wait(10)
        self.proc = None


class Runtime:
    UNLOAD_AFTER, LOOK, TIDY_AFTER, FASTER_AFTER = 20 * 60, 30, 10 * 60, 60
    SURE, missed = 4, 0                                     # looks in a row at which her memory was missed, before it is freed

    def __init__(self, tts, stt, notify, tell=lambda text: None):
        self.notify, self.turns = notify, Turns()
        self.llama = LlamaServer()
        # The owner wants the conversation only through Agent Hub: no silent way back to the local model.
        self.local = os.environ.get("LIVING_AI_BRAIN", "agenthub") == "local"
        self.llm = (AgentHubMCP if settings().get("mcp", True) else AgentHubLLM)() if not self.local else OpenAICompatLLM(extra={"temperature": 0.4, "chat_template_kwargs": {"enable_thinking": False}})
        # the owner may give her thinking, her voice or her ears to a company (choices.py)
        self.bot, self.choices = self.llm, Choices(tts, stt, self.llm, tell)
        self.tts, self.stt = self.choices.voice, self.choices.ear
        self.light = wanted()                                   # a computer without a strong graphics card
        self.avatar = LightAvatar() if self.light else FlashHeadAvatar()
        self.idles, self.face, self.lock = {}, None, asyncio.Lock()
        self.users, self.left = 0, time.time()

    def think(self):
        """Who answers in the conversation that begins now."""
        self.llm = self.choices.brain()
        return self.llm

    async def make_way(self):
        """While somebody talks here, the others on this computer know; while they talk to another one, the graphics card is hers."""
        while True:
            await asyncio.sleep(self.turns.STEP)
            if self.users:
                self.turns.mine(True)
            elif self.turns.other() is not None and not self.light and (self.avatar.connected or self.llama.alive) and not self.lock.locked():
                async with self.lock:
                    if not self.users:
                        log.info("another one on this computer is being talked to: the graphics card is hers")
                        await self.close()

    async def _whole(self, work):
        """One at a time. Work that began finishes also when the device that asked for it leaves: stopped half way, the avatar's
        process would be out of step. Whoever leaves before their turn is skipped: someone who tries one character after
        the other waits only for the last."""
        await self.lock.acquire()
        t = asyncio.ensure_future(work())
        t.add_done_callback(lambda t: (self.lock.release(), t.cancelled() or t.exception()))
        return await asyncio.shield(t)

    async def ready(self, image):
        """Everything up and this face selected; returns its idle movement."""
        return await self._whole(lambda: self._ready(image))

    async def _ready(self, image):
        async def llm():
            if self.local and not self.llama.alive:
                self.notify("מעלה את מנוע השיחה")
                await self.llama.start()
        await asyncio.gather(llm(), self._face(image))
        return self.idles[image]

    async def _face(self, image):
        if not self.avatar.connected:
            self.notify("מעלה את הדמות")
            self.face, t = None, time.time()
            await self.avatar.connect()
            log.info("the drawing came up in %.1f s", time.time() - t)
        if self.face != image:
            fr = await self.avatar.select(image, lambda x: self.notify("מכינה תנועות, רק בפעם הראשונה", x))
            if image not in self.idles or self.idles[image].made != len(fr[1]):         # new, or it learned something meanwhile
                while len(self.idles) > 4:
                    self.idles.pop(next(iter(self.idles)))
                self.idles[image] = await asyncio.to_thread(Idle, *fr)
            self.face = image

    async def restart_avatar(self, image):
        async def go():
            self.face = None
            await self._face(image)
        await self._whole(go)

    async def janitor(self):
        while True:
            await asyncio.sleep(self.LOOK)
            if not self.users and time.time() - self.left > self.TIDY_AFTER and hasattr(self.bot, "tidy"):
                await self.bot.tidy()
            if not self.users and time.time() - self.left > self.FASTER_AFTER and hasattr(self.avatar, "faster") and self.turns.other() is None:
                try:
                    await self.avatar.faster()
                except AvatarError as e:
                    log.warning("the drawing did not get faster: %s", e)
            why = not self.users and time.time() - self.left > self.UNLOAD_AFTER and not self.light and (self.llama.alive or self.avatar.connected) \
                and await asyncio.to_thread(needed_elsewhere)
            self.missed = self.missed + 1 if why else 0
            if self.missed >= self.SURE:                # for two minutes on end: a plug pulled for 45 s cost the next to come 24 s of waiting
                async with self.lock:
                    if not self.users:
                        log.info("nobody connected, and the graphics card is needed (%s): freeing it", why)
                        self.missed = 0
                        await self.close()

    async def close(self):
        await self.avatar.close()
        self.face = None
        self.llama.stop()
