"""Noa herself, onto this computer: what she does while she waits, thinks, sleeps and shows took a studio to make, so it comes with the
program (assets/characters/noa.pack, setup/moves.py). It is laid where the engine looks for it, and her character is made."""
import json, os, shutil, subprocess, sys
sys.path[:0] = ["backend", "setup"]; sys.stdout.reconfigure(encoding="utf-8")
from living_ai import NOA
from living_ai.personas import Personas
from living_ai.providers.avatar_flashhead import DISTRO, FlashHeadAvatar, wsl_path
from moves import unpack

HERE, TO = "assets/characters", "data/pack"


def her(ps):
    """Noa's character, called what the owner chose at the install (data/setup.json). A name she was given since, in the app, stays."""
    noa = ps.starter("noa")
    if os.path.exists("data/setup.json"):
        with open("data/setup.json", encoding="utf-8-sig") as f:
            name = json.load(f).get("name")
        if name and noa["name"] == NOA != name:
            noa = ps.update(noa["id"], {"name": name})
    return noa


def light():
    """The light way of drawing: her pictures are ready, nothing goes into a Linux."""
    from light import unpack as films
    films(f"{HERE}/noa.light", "data/light")
    print("Noa is here:", her(Personas(starters=HERE))["id"])


def main():
    unpack(f"{HERE}/noa.pack", TO)
    for x in ("hands", "lids"):                                         # these go into her character with her picture
        if not os.path.exists(f"{HERE}/noa.{x}.npz"):
            shutil.copy(f"{TO}/{x}.npz", f"{HERE}/noa.{x}.npz")
    ps = Personas(starters=HERE)
    noa = her(ps)
    with open(ps.image(noa["id"]), "rb") as f:
        key = FlashHeadAvatar._key(f.read())
    to = "$HOME/living-ai/idle"
    for name, ext in (("idle", "npz"), ("acts", "acts.npz")):
        subprocess.run(["wsl.exe", "-d", DISTRO, "--", "bash", "-s"], check=True,
                       input=f"mkdir -p {to} && {{ cmp -s '{wsl_path(f'{TO}/{name}.npz')}' {to}/{key}.{ext} || cp '{wsl_path(f'{TO}/{name}.npz')}' {to}/{key}.{ext}; }}\n".encode())      # a newer program brings newer movement
    shutil.rmtree(TO)
    print("Noa is here:", noa["id"], key)


light() if sys.argv[1:] == ["light"] else main()
