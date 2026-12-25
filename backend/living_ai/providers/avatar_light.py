"""The light way of drawing (avatar_light/service.py): no Linux, no strong graphics card. She is one of the characters that came with ready
pictures; only her mouth is drawn while she talks, so there is nothing to sharpen, to blink or to compile."""
import os, sys
import numpy as np
from .avatar_flashhead import CHUNK_SOUND, AvatarError, FlashHeadAvatar, installed


class Still:
    """In the place of the sharpening: everything is ready."""
    cache, moves = "data/light/words", {}

    async def __call__(self, jpegs, **_):
        return jpegs

    async def up(self):
        pass

    def forget(self, name):
        pass

    async def close(self):
        pass


def wanted():
    """Whether she is drawn this way here: chosen when she was installed, or for a trial (LIVING_AI_DRAW=light)."""
    return os.environ.get("LIVING_AI_DRAW", installed("draw", "full")) == "light"


class LightAvatar(FlashHeadAvatar):
    hears = 6                                           # pictures' worth of sound after the chunk that it can use

    def __init__(self, python=".venv-light/Scripts/python.exe", script="avatar_light/service.py", args=(), log="logs/avatar.log", pictures="data/light"):
        super().__init__(log=log)
        self.pictures = pictures
        self.cmd, self.boot, self.sharp = [os.path.abspath(python) if os.path.exists(python) else sys.executable, "-u", script, *args], "", Still()

    async def _first(self):
        pass

    def can(self, image):
        try:
            with open(f"{self.pictures}/face", encoding="ascii") as f, open(image, "rb") as g:
                return f.read().strip() == self._key(g.read())
        except OSError:
            return False

    async def select(self, image=None, progress=None):
        if image and not self.can(image):
            raise AvatarError("this character has no ready pictures for the light way of drawing")
        f = await self._ask({"op": "avatar"}, timeout=60)
        o, acts = len(f) - sum(n for _, _, n in self.acts), []
        idle = f[:o]
        for name, at, n in self.acts:
            acts.append((name, at, f[o:o + n]))
            o += n
        return idle, acts

    async def generate(self, idle, pcm16k, after=None):
        x = pcm16k if after is None else np.concatenate([pcm16k, after])
        return await self._ask({"op": "gen", "idle": idle, "more": len(x) - CHUNK_SOUND}, (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())

    async def finish(self, frames, last=False):
        return frames

    def gestures(self):
        return {}

    def gesture(self, name, after=0):
        pass

    async def forget(self, face):
        pass

    async def faster(self):
        pass
