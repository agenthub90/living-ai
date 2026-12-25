"""If the server ever stands still, it says where in logs/hang.txt and starts itself again: nobody should have to come to the computer."""
import asyncio, faulthandler, os, subprocess, sys, threading, time

STILL = 25                                              # seconds, counted while the computer is awake


def again():
    """The same program once more, on its own; it waits for our port (server.py)."""
    env = os.environ | {"LIVING_AI_AGAIN": "1", "__PYVENV_LAUNCHER__": os.path.join(sys.prefix, "Scripts", "python.exe")}
    with open("logs/run.txt", "ab") as f:
        subprocess.Popen([sys.executable if os.name != "nt" else sys._base_executable, *sys.orig_argv[1:]], env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=f,
                         creationflags=0x08000200 if os.name == "nt" else 0)          # no window, a group of its own


async def beat(still=STILL, step=1.0, path="logs/hang.txt", then=again):
    n = [0]

    def look():
        was, same = -1, 0
        while n[0] is not None:
            time.sleep(step)
            same, was = (same + 1 if n[0] == was else 0), n[0]
            if same * step >= still:
                with open(path, "a", encoding="utf8") as f:
                    f.write(f"\n{time.strftime('%Y-%m-%d %H:%M:%S')} stood still for {still} seconds\n")
                    f.flush()
                    faulthandler.dump_traceback(f, all_threads=True)
                try:
                    then()
                finally:
                    os._exit(3)
    threading.Thread(target=look, daemon=True, name="alive").start()
    try:
        while True:
            n[0] += 1
            await asyncio.sleep(step / 2)
    finally:
        n[0] = None
