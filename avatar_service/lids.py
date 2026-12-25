"""One real blink of a character, seen from close by: the renderer's eyes smear when they close, and these take their place (detail.py).
Made once per face, offline, as studio.py and with its tools; only for characters that nobody is (never from a photo of a person).
  lids.py --models <folder> --rife <folder> --subject "a woman" face.png out_folder"""
import argparse, os, sys
import cv2
import numpy as np
import studio

SIZE = 512
PROMPT = ("Extreme close-up, static locked-off camera, no zoom, no cut, unchanged light. {S} looks straight into the camera with a relaxed face and blinks slowly: "
          "the upper eyelids come down until both eyes are completely closed, stay closed for a moment, and open again. The head does not move at all. "
          "Sharp focus on the eyelashes and the skin.")


def crop_of(p, model, wide=2.1):
    """The square round both eyes, (x, y, side) in pixels of the portrait."""
    n = p.shape[0]
    d = cv2.FaceDetectorYN.create(model, "", (640, 640), .6).detect(cv2.resize(p, (640, 640), interpolation=cv2.INTER_AREA))[1]
    e = max(d, key=lambda r: r[2] * r[3])[4:8].reshape(2, 2) * n / 640
    side = int(round(wide * np.linalg.norm(e[0] - e[1]) / 16) * 16)
    x, y = (e.mean(0) - side / 2).round().astype(int)
    return int(x), int(y), side


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("face"); a.add_argument("out")
    a.add_argument("--models", required=True); a.add_argument("--rife", required=True); a.add_argument("--subject", required=True)
    a.add_argument("--seeds", default="7,8")
    a.add_argument("--steps", type=int, default=4)
    a = a.parse_args()
    a.size, a.open = SIZE, ()
    os.makedirs(a.out, exist_ok=True)
    p = cv2.imread(a.face)
    c = crop_of(p, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "yunet.onnx"))
    print("crop", c, "of", p.shape, flush=True)
    im = p[c[1]:c[1] + c[2], c[0]:c[0] + c[2]]
    seeds = a.seeds.split(",")
    a.seed = int(seeds[0])
    names = [f"blink{s}" for s in seeds]
    studio.LENGTH.update({n: 33 for n in names})
    s = a.subject[0].upper() + a.subject[1:]
    studio.render(a, [im], {n: PROMPT.format(S=s) for n in names}, {n: 0 for n in names}, a.out)
    np.save(f"{a.out}/crop.npy", np.array(c))
