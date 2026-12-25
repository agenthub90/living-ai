"""Cut streamed text into speakable pieces."""
import re

END = re.compile(r"[.!?…]+[\"')\]]*(?=\s)|\n+")
SOFT = re.compile(r"[,;:–—](?=\s)")
JUNK = re.compile(r"[*_`#>|]+|\[([^\]]*)\]\([^)]*\)|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]")


def clean(t):
    return re.sub(r"\s+", " ", JUNK.sub(lambda m: m[1] or "", FOREIGN.sub("", t))).strip()
FOREIGN = re.compile(r"[\u0400-\u052F\u0600-\u06FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]+")     # stray letters of other scripts


class Cutter:
    def __init__(self, first_min=14, soft_after=120):
        self.buf, self.first, self.first_min, self.soft_after = "", True, first_min, soft_after

    def feed(self, t):
        self.buf += t
        out = []
        while True:
            m = END.search(self.buf)
            if self.first or not m and len(self.buf) > self.soft_after:       # speak the opening clause early
                soft = next((x for x in SOFT.finditer(self.buf) if x.end() >= self.first_min), None)
                if soft and not (m and m.end() <= soft.end() + 12):           # but not when the sentence is about to end
                    m = soft
            if not m:
                return out
            s, self.buf = clean(self.buf[:m.end()]), self.buf[m.end():]
            if re.search(r"\w", s):
                out.append(s)
                self.first = False

    def flush(self):
        s, self.buf = clean(self.buf), ""
        return [s] if re.search(r"\w", s) else []
