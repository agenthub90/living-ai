"""Downloads model files over many connections and checks their SHA-256: fetch.py <folder> <hf repo[@revision]> <path pattern>..."""
import fnmatch, hashlib, json, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PART, HOST = 16 * 2**20, "https://huggingface.co"
got, t0 = [0], time.time()


def get(url, rng=None, timeout=20):
    q = urllib.request.Request(url, headers={"User-Agent": "model-fetch"} | ({"Range": "bytes=%d-%d" % rng} if rng else {}))
    return urllib.request.urlopen(q, timeout=timeout)


def part(url, path, a, b, done, lock):
    while True:
        try:
            pos = a
            with get(url, (a, b - 1)) as r, open(path, "r+b") as f:
                f.seek(a)
                s, n = time.time(), 0
                while pos < b and (x := r.read(262144)):
                    f.write(x)
                    pos += len(x); n += len(x); got[0] += len(x)
                    if time.time() - s > 15:                    # a stuck connection: take another one
                        if n < 15 * 60_000:
                            break
                        s, n = time.time(), 0
        except Exception:
            time.sleep(1)
        a = pos
        if a >= b:
            with lock:
                done.write(f"{(b - 1) // PART}\n"); done.flush()
            return


def main(root, repo, *pats):
    repo, _, rev = repo.partition("@")
    rev = rev or "main"
    tree = json.load(get(f"{HOST}/api/models/{repo}/tree/{rev}?recursive=true"))
    files = [f for f in tree if f["type"] == "file" and any(fnmatch.fnmatch(f["path"], p) for p in pats)]
    print(repo, len(files), "files", round(sum(f["size"] for f in files) / 1e9, 1), "GB", flush=True)
    stop = threading.Event()

    def show():
        while not stop.wait(30):
            print(f"{got[0] / 1e9:.2f} GB, {got[0] / 1e6 / (time.time() - t0):.1f} MB/s", flush=True)
    threading.Thread(target=show, daemon=True).start()
    with ThreadPoolExecutor(int(os.environ.get("CONN", 16))) as ex:
        jobs = []
        for f in files:
            p, n = os.path.join(root, f["path"]), f["size"]
            if os.path.exists(p):
                continue
            os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
            t, l = p + ".part", p + ".parts"
            if not os.path.exists(t):
                with open(t, "wb") as h:
                    h.truncate(n)
            had = {int(x) for x in open(l).read().split()} if os.path.exists(l) else set()
            log, lock = open(l, "a"), threading.Lock()
            js = [ex.submit(part, f"{HOST}/{repo}/resolve/{rev}/{f['path']}", t, a, min(n, a + PART), log, lock)
                  for a in range(0, n, PART) if a // PART not in had]
            jobs.append((f, p, t, l, log, js))
        for f, p, t, l, log, js in jobs:
            for j in js:
                j.result()
            log.close()
            if want := f.get("lfs", {}).get("oid"):
                with open(t, "rb") as h:
                    if hashlib.file_digest(h, "sha256").hexdigest() != want:
                        os.remove(t), os.remove(l)
                        sys.exit(f"checksum mismatch: {f['path']}")
            os.replace(t, p)
            os.remove(l)
            print("ok", f["path"], flush=True)
    stop.set()


main(*sys.argv[1:])
