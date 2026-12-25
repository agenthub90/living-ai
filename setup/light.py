"""Noa for a computer without a strong graphics card: her waiting pictures as films, small enough to come with the program, and where her mouth
is in them (avatar_light/marks.py). light.py pack <sharp .npz> <acts .json> <marks .npz> <her key> <out>, for the maker; unpack() for the computer she comes to."""
import hashlib, io, json, os, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
import av, cv2, numpy as np

SIZE = 1024


def pack(npz, acts, marks, key, out, crf=26):
    z = np.load(npz)
    o, d, acts = np.concatenate([[0], np.cumsum(z["sizes"])]), z["data"], json.load(open(acts))
    b = io.BytesIO()
    with av.open(b, "w", format="matroska") as c, ThreadPoolExecutor(8) as p:
        s = c.add_stream("libsvtav1", rate=25)
        s.width = s.height = SIZE
        s.pix_fmt, s.options = "yuv420p10le", {"crf": str(crf), "preset": "7", "svtav1-params": "tune=0"}
        one = lambda i: cv2.resize(cv2.imdecode(d[o[i]:o[i + 1]], 1), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        for a in range(0, len(o) - 1, 64):
            for i, x in enumerate(p.map(one, range(a, min(a + 64, len(o) - 1)))):
                f = av.VideoFrame.from_ndarray(x, "bgr24"); f.pts = a + i
                c.mux(s.encode(f))
        c.mux(s.encode(None))
    b = b.getvalue()
    with zipfile.ZipFile(out + ".tmp", "w") as q:
        q.writestr("film.mkv", b)
        q.write(marks, "marks.npz")
        q.writestr("about.json", json.dumps({"n": len(o) - 1, "acts": acts, "size": SIZE, "face": key, "sha256": hashlib.sha256(b).hexdigest()}))
    os.replace(out + ".tmp", out)
    print(f"{len(o) - 1} pictures, {len(b) / 1e6:.1f} MB")


def unpack(path, to, q=94):
    """-> pictures.npz (data, sizes, acts) and marks.npz in the folder `to`."""
    os.makedirs(to, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        about, b = json.loads(z.read("about.json")), z.read("film.mkv")
        if hashlib.sha256(b).hexdigest() != about["sha256"]:
            raise ValueError("the film is damaged")
        with open(f"{to}/marks.npz", "wb") as f:
            f.write(z.read("marks.npz"))
    one = lambda x: cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
    with av.open(io.BytesIO(b)) as c, ThreadPoolExecutor(6) as p:           # decoded here, one after another: frames must not leave this thread
        c.streams.video[0].thread_type = "AUTO"
        j = [p.submit(one, f.to_ndarray(format="bgr24")) for f in c.decode(video=0)]
        j = [x.result() for x in j]
    if len(j) != about["n"]:
        raise ValueError(f"{len(j)} pictures of {about['n']}")
    np.savez(f"{to}/pictures.tmp.npz", data=np.frombuffer(b"".join(j), np.uint8), sizes=[len(x) for x in j], acts=json.dumps(about["acts"]))
    os.replace(f"{to}/pictures.tmp.npz", f"{to}/pictures.npz")
    with open(f"{to}/face", "w", encoding="ascii") as f:                      # whose they are
        f.write(about["face"])


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1]](*sys.argv[2:])
