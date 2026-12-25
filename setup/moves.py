"""Everything Noa does by herself (waiting, thinking, sleeping, her hands), small enough to come with the program: films instead of
pictures. pack() is for the maker, unpack() for the computer she comes to.
  moves.py pack <idle.npz> <acts.npz> <hands.npz> <lids.npz> <out>      moves.py check <pack> <idle.npz> <acts.npz> <hands.npz> <lids.npz>"""
import hashlib, io, json, os, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
import av, cv2, numpy as np


def pictures(z, key, sizes, how=1):
    o, d = np.concatenate([[0], np.cumsum(z[sizes])]), z[key]
    return [cv2.imdecode(d[o[i]:o[i + 1]], how) for i in range(len(o) - 1)]


def film(frames, crf):
    """BGR or grey pictures -> an AV1 film."""
    h, w = frames[0].shape[:2]
    out = io.BytesIO()
    with av.open(out, "w", format="matroska") as c:
        s = c.add_stream("libsvtav1", rate=25)
        s.width, s.height, s.pix_fmt, s.options = w + w % 2, h + h % 2, "yuv420p10le", {"crf": str(crf), "preset": "3", "svtav1-params": "tune=0"}
        for i, f in enumerate(frames):
            f = cv2.copyMakeBorder(f if f.ndim == 3 else cv2.cvtColor(f, cv2.COLOR_GRAY2BGR), 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
            v = av.VideoFrame.from_ndarray(f, "bgr24"); v.pts = i
            c.mux(s.encode(v))
        c.mux(s.encode(None))
    return out.getvalue()


def jpegs(blob, w, h, grey=False, q=96):
    """The film back into the pictures the engine reads -> (their bytes in one row, their sizes)."""
    one = lambda x: cv2.imencode(".jpg", x[..., 1] if grey else x, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()
    with av.open(io.BytesIO(blob)) as c, ThreadPoolExecutor(4) as p:        # decoded here, one after another: frames must not leave this thread
        j = [p.submit(one, f.to_ndarray(format="bgr24")[:h, :w].copy()) for f in c.decode(video=0)]
        j = [x.result() for x in j]
    return np.frombuffer(b"".join(j), np.uint8), np.array([len(x) for x in j])


def pack(idle, acts, hands, lids, out):
    I, A, H, L = np.load(idle), np.load(acts), np.load(hands), np.load(lids)
    about, jobs = {"cut": [float(v) for v in I["cut"]], "acts": str(A["acts"]), "hands": {}, "lids": [int(v) for v in L["box"]], "films": {}}, {}
    jobs["lids"] = list(L["frames"]), 4
    jobs["idle"] = pictures(I, "data", "sizes"), 14
    jobs["acts"] = pictures(A, "data", "sizes"), 14
    for n in map(str, H["names"]):
        about["hands"][n] = [int(v) for v in H[f"{n}.at"]]
        for k in ("rgb", "alpha"):
            jobs[f"{n}.{k}"] = pictures(H, f"{n}.{k}", f"{n}.{k}.sizes", 1 if k == "rgb" else 0), 14
    with zipfile.ZipFile(out + ".tmp", "w") as z:
        for name, (frames, crf) in jobs.items():
            b = film(frames, crf)
            h, w = frames[0].shape[:2]
            about["films"][name] = {"n": len(frames), "w": w, "h": h, "sha256": hashlib.sha256(b).hexdigest()}
            z.writestr(name + ".mkv", b)
            print(f"{name}: {len(frames)} pictures, {len(b) / 1e6:.2f} MB", flush=True)
        z.writestr("about.json", json.dumps(about))
    os.replace(out + ".tmp", out)


def unpack(path, to):
    """-> idle.npz, acts.npz, hands.npz and lids.npz in the folder `to`."""
    os.makedirs(to, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        about = json.loads(z.read("about.json"))
        def one(name):
            b, a = z.read(name + ".mkv"), about["films"][name]
            if hashlib.sha256(b).hexdigest() != a["sha256"]:
                raise ValueError(f"{name} is damaged")
            data, sizes = jpegs(b, a["w"], a["h"], name.endswith(".alpha"))
            if len(sizes) != a["n"]:
                raise ValueError(f"{name}: {len(sizes)} pictures of {a['n']}")
            return data, sizes
        d, s = one("idle"); np.savez(f"{to}/idle.npz", data=d, sizes=s, cut=about["cut"])
        d, s = one("acts"); np.savez(f"{to}/acts.npz", data=d, sizes=s, acts=about["acts"])
        a = about["films"]["lids"]
        with av.open(io.BytesIO(z.read("lids.mkv"))) as c:
            np.savez(f"{to}/lids.npz", box=about["lids"], frames=np.stack([f.to_ndarray(format="bgr24")[:a["h"], :a["w"]] for f in c.decode(video=0)]))
        h = {"names": np.array(list(about["hands"]))}
        for n, at in about["hands"].items():
            h[f"{n}.at"] = np.array(at)
            for k in ("rgb", "alpha"):
                h[f"{n}.{k}"], h[f"{n}.{k}.sizes"] = one(f"{n}.{k}")
        np.savez(f"{to}/hands.npz", **h)


def check(path, *originals):
    """How far what comes out is from what went in, in dB of the pictures themselves."""
    unpack(path, "data/build/out")
    x, y = np.load(originals[3]), np.load("data/build/out/lids.npz")
    assert (x["box"] == y["box"]).all() and x["frames"].shape == y["frames"].shape
    print(f"lids: {min(cv2.PSNR(u, v) for u, v in zip(x['frames'], y['frames'])):.1f} dB at worst")
    for name, f in zip(("idle", "acts", "hands"), originals):
        a, b = np.load(f), np.load(f"data/build/out/{name}.npz")
        for k in ["data"] if name != "hands" else [f"{n}.{c}" for n in a["names"] for c in ("rgb", "alpha")]:
            s = "sizes" if name != "hands" else k + ".sizes"
            how = 0 if k.endswith("alpha") else 1
            x, y = pictures(a, k, s, how), pictures(b, k, s, how)
            assert len(x) == len(y), (name, k, len(x), len(y))
            p = [cv2.PSNR(u, v) for u, v in list(zip(x, y))[::5]]
            print(f"{name} {k}: {len(x)} pictures, {np.mean(p):.1f} dB, worst {min(p):.1f}")


if __name__ == "__main__":
    {"pack": pack, "check": check}[sys.argv[1]](*sys.argv[2:])
