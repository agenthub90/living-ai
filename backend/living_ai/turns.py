"""One graphics card, and maybe more than one Noa on the computer (the one that was installed, and the one being worked on). Together they
fill its memory: each draws at half the speed, with smaller pictures, and the talk halts. So whoever was turned to last says so in a file that
all of them see, and the others give back the graphics card while nobody talks to them."""
import json, os, time

FOLDER = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "LivingAI")


class Turns:
    FRESH = 45                                          # seconds; a talk says it again every STEP
    STEP = 3

    def __init__(self, folder=FOLDER, me=None):
        self.file, self.me = os.path.join(folder, "turn.json"), me or os.getpid()

    def mine(self, talking=False):
        """Somebody turns to this one now."""
        try:
            os.makedirs(os.path.dirname(self.file), exist_ok=True)
            tmp = f"{self.file}.{self.me}"
            with open(tmp, "w", encoding="ascii") as f:
                json.dump({"who": self.me, "at": time.time(), "talking": talking}, f)
            for wait in (.01, .03, 0):                  # another one may be reading it this moment
                try:
                    return os.replace(tmp, self.file)
                except PermissionError:
                    time.sleep(wait)
        except OSError:
            pass                                        # only slower

    def other(self):
        """Whether another one is being turned to: None, or whether somebody talks with it."""
        try:
            with open(self.file, encoding="ascii") as f:
                d = json.load(f)
            return None if d["who"] == self.me or not 0 <= time.time() - d["at"] < self.FRESH else bool(d["talking"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def over(self):
        """The talk ended: nobody has to wait out the rest."""
        try:
            with open(self.file, encoding="ascii") as f:
                who = json.load(f)["who"]
            if who == self.me:
                self.mine(False)
        except (OSError, ValueError, KeyError, TypeError):
            pass
