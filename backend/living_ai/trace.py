"""What happened in a conversation and when, to find out afterwards why it was slow or stuck: logs/talk.jsonl.

One JSON object a line: `t` (seconds), `k` (what), and numbers. Never what was said, only how long it was; no names,
no addresses, no secrets. Written by a thread of its own: the conversation never waits for the disk.
scripts/why_stuck.py tells it in words."""
import asyncio, ctypes, json, logging, queue, subprocess, sys, time
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler

_log = logging.getLogger("talk")
_log.propagate = False
_log.setLevel(logging.INFO)
_out = None


def open_log(path="logs/talk.jsonl"):
    global _out
    close_log()
    q = queue.SimpleQueue()
    h = RotatingFileHandler(path, maxBytes=5_000_000, backupCount=3, encoding="utf8")
    _log.handlers = [QueueHandler(q)]
    _out = QueueListener(q, h), h
    _out[0].start()


def close_log():
    global _out
    if _out:
        _out[0].stop()
        _out[1].close()
        _log.handlers, _out = [], None


def note(k, **v):
    if _log.handlers:
        _log.info(json.dumps({"t": round(time.time(), 3), "k": k} | {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()}))


# -- the phone's side: only these come in, and only as numbers ------------------------------------------------------------
PHONE = {"frames", "gap_ms", "gaps", "late_ms", "hot", "decoded", "dropped", "freezes", "frozen_s", "v_lost", "v_wait_s", "v_out", "a_lost",
         "a_wait_s", "a_out", "samples", "concealed", "silent", "rtt_ms", "fps", "away_ms", "tries"}
PLAIN = {"frames", "gap_ms", "gaps", "late_ms", "hot", "rtt_ms", "fps", "away_ms", "tries"}      # the others only grow


class Phone:
    """The app sends WebRTC's counters every few seconds; kept is what changed since the last time."""

    def __init__(self):
        self.was = {}

    def heard(self, m):
        v = {k: float(x) for k, x in m.items() if k in PHONE and isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) < 1e15}
        d = {}
        for k, x in v.items():
            d[k] = x if k in PLAIN else x - self.was.get(k, 0) if x >= self.was.get(k, 0) else x      # smaller: a new connection
        self.was = v
        for a, n, to in (("v_wait_s", "v_out", "v_wait_ms"), ("a_wait_s", "a_out", "a_wait_ms")):     # how long things lay waiting on the phone
            if a in d and d.get(n):
                d[to] = d.pop(a) / d.pop(n) * 1000
            else:
                d.pop(a, None), d.pop(n, None)
        if "concealed" in d and d.get("samples"):
            d["sound_missing_pct"] = 100 * max(0.0, d.pop("concealed") - d.pop("silent", 0)) / d.pop("samples")
        for k in ("samples", "concealed", "silent"):
            d.pop(k, None)
        if d:
            note("phone", **{k: round(x, 2) for k, x in d.items()})


# -- this computer ---------------------------------------------------------------------------------------------------------
def _cpu():
    if sys.platform != "win32":
        return 0, 0
    a = (ctypes.c_ulonglong * 3)()
    ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(a, i * 8) for i in range(3)))
    return a[0], a[1] + a[2]                                    # idle, all (the kernel's time includes the idle time)


def _gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,power.draw,temperature.gpu,memory.used,clocks_event_reasons.active",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4, creationflags=0x08000000)
        v = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
        return {"gpu": int(v[0]), "mhz": int(v[1]), "watt": round(float(v[2])), "deg": int(v[3]), "vram_mb": int(v[4]), "held": int(v[5], 16) & ~1}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}


async def watch(busy, every=5.0):
    """While somebody talks: how loaded the computer is, and whether this program itself was held up."""
    was, due = _cpu(), 0.0
    while True:
        t = time.perf_counter()
        await asyncio.sleep(.1)
        if (late := time.perf_counter() - t - .1) > .12:
            note("held_up", ms=round(late * 1000))
        if busy() and time.perf_counter() > due:
            due, now = time.perf_counter() + every, _cpu()
            idle, all_ = now[0] - was[0], now[1] - was[1]
            was = now
            note("pc", cpu=round(100 * (1 - idle / all_)) if all_ else None, **await asyncio.to_thread(_gpu))
