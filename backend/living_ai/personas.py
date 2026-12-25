"""The user's avatars: a picture, a voice and a personality each, kept in data/avatars/<id>/."""
import json, os, re, shutil, uuid
from . import NOA
import cv2
import numpy as np

FIELDS = {"name": 40, "voice": 20, "language": 5, "gender": 6, "personality": 600, "user_gender": 6}
STYLES = ("humor", "initiative", "formality")           # 0..2


class PhotoError(ValueError):
    pass


def _start(c, s, size):
    """Where a window of s pixels around c begins; it moves a little to stay inside the photo."""
    a = c - s / 2
    a += min(s * .04, max(0, -a))
    return int(a - min(s * .04, max(0, a + s - size)))


def _widen(img, pad, s, near=.05, low=.008):
    """The photo with `pad` more pixels on every side: the strip next to its edge goes on as in a mirror, slower and softer the
    further out. (Its last row drawn on outwards made stripes; a plain mirror shows the head twice.)"""
    H, W = img.shape[:2]
    D, low = min(near * s, H / 4, W / 4), max(low * s, 1)   # below only a thin strip: clothes, and not the neck again

    def back(n, end):
        t = np.arange(n + 2 * pad, dtype=np.float32) - pad
        far = np.maximum(-t, t - n + 1)
        deep = np.where(t < 0, D, end)
        d = deep * (1 - np.exp(-np.maximum(far, 0) / deep))   # how deep inside the photo it is taken from
        return np.where(t < 0, d, np.where(t > n - 1, n - 1 - d, t)).astype(np.float32), far
    (y, fy), (x, fx) = back(H, low), back(W, D)
    img = cv2.remap(img, *np.meshgrid(x, y), cv2.INTER_LINEAR)
    out = np.maximum(fy[:, None], fx[None]) / s         # how far outside
    done, k = img.astype(np.float32), 256 / s           # blurred while small: quick for any photo
    small = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    for far, sigma in ((.03, 1.2), (.08, 4), (.2, 9)):
        soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC)
        a = np.clip(out / far, 0, 1)[..., None]
        done = done * (1 - a) + soft * a
    return np.clip(done, 0, 255).astype(np.uint8)


class Faces:
    """Finds the face, checks that the photo is good enough, and crops it the way the avatar engine wants it."""

    def __init__(self, model="assets/yunet.onnx"):
        self.model = model

    def find(self, img):
        h, w = img.shape[:2]
        k = min(1.0, 640 / max(h, w))
        small = cv2.resize(img, None, fx=k, fy=k)
        d = cv2.FaceDetectorYN.create(self.model, "", (small.shape[1], small.shape[0]), 0.75)
        f = d.detect(small)[1]
        return [] if f is None else [x[:14] / k for x in f]

    def prepare(self, data):
        """bytes of a photo -> (square picture of 768 to 1536 px, tips). Raises PhotoError with a message for the user."""
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)     # honours EXIF rotation
        if img is None:
            raise PhotoError("לא הצלחתי לפתוח את התמונה. אפשר לנסות תמונת JPG או PNG.")
        faces = self.find(img)
        if not faces:
            raise PhotoError("לא מצאתי פנים בתמונה. צלמו את הפנים מלפנים, באור טוב.")
        faces.sort(key=lambda f: -f[2] * f[3])
        if len(faces) > 1 and faces[1][2] > 0.4 * faces[0][2]:
            raise PhotoError("יש כמה אנשים בתמונה. צריך תמונה של אדם אחד.")
        x, y, w, h, *p = faces[0]
        if w < 130:
            raise PhotoError("הפנים קטנות מדי בתמונה. התקרבו למצלמה או בחרו תמונה גדולה יותר.")
        p = np.array(p).reshape(-1, 2)                  # right eye, left eye, nose, mouth corners
        eyes = p[1] - p[0]
        if abs((p[2] - p[0]) @ eyes / (eyes @ eyes) - 0.5) > 0.28:
            raise PhotoError("הפנים מסובבות הצידה. הסתכלו ישר למצלמה.")
        g = cv2.cvtColor(img[max(0, int(y)):int(y + h), max(0, int(x)):int(x + w)], cv2.COLOR_BGR2GRAY)
        if g.mean() < 45:
            raise PhotoError("התמונה חשוכה מדי. צלמו מול חלון או מנורה.")
        tips = []
        if g.mean() > 215:
            tips.append("התמונה מוארת מדי, כדאי אור רך יותר.")
        if cv2.Laplacian(cv2.resize(g, (200, 200)), cv2.CV_64F).var() < 40:
            tips.append("התמונה מעט מטושטשת.")
        if abs(np.degrees(np.arctan2(eyes[1], eyes[0]))) > 12:
            tips.append("הראש מוטה, עדיף ראש ישר.")
        H, W = img.shape[:2]
        cx, cy, s = x + w / 2, y + h * 0.56, max(w, h) * 2.0          # head, hair and shoulders
        s = int(max(s * .88, min(s, 2 * min(cx, W - cx, cy, H - cy))))   # a little closer rather than an invented edge
        a, b = _start(cx, s, W), _start(cy, s, H)
        pad = max(0, -a, -b, a + s - W, b + s - H)
        if pad:
            if pad > s * 0.12:
                tips.append("יש מעט רקע סביב הראש, עדיף צילום ממעט יותר רחוק.")
            img = _widen(img, pad, s)
        n = min(1536, max(768, s))                      # the details of the talking picture come from here (detail.py)
        return cv2.resize(img[b + pad:b + pad + s, a + pad:a + pad + s], (n, n), interpolation=cv2.INTER_AREA if s >= n else cv2.INTER_CUBIC), tips


class Personas:
    def __init__(self, root="data/avatars", starters=None):
        """starters: a folder with characters.json and a square picture each. Every one is offered once: a character
        the user deleted does not come back."""
        self.root = root
        os.makedirs(root, exist_ok=True)
        if not starters or not os.path.exists(f"{starters}/characters.json"):
            return
        seen_file = os.path.join(root, "starters.json")
        if os.path.exists(seen_file):
            with open(seen_file, encoding="utf8") as f:
                seen = json.load(f)
        else:
            seen = ["noa"] if self.list() else []       # installed before there were more
        with open(f"{starters}/characters.json", encoding="utf8") as f:
            for key, d in json.load(f).items():
                if key not in seen:
                    with open(f"{starters}/{key}.png", "rb") as h:
                        new = self.create(h.read(), d, checked=True)
                    self._save(self.get(new["id"]) | {"starter": key})          # who she is, whatever she is called later
                    for x in ("lids", "hands"):         # her own blink and gestures (avatar_service/lids.py, hands.py)
                        if os.path.exists(f"{starters}/{key}.{x}.npz"):
                            shutil.copy(f"{starters}/{key}.{x}.npz", os.path.join(self._dir(new["id"]), x + ".npz"))
                    seen.append(key)
                    with open(seen_file, "w", encoding="utf8") as h:
                        json.dump(seen, h)

    def _dir(self, id_):
        if not re.fullmatch(r"[0-9a-f]{12}", id_ or ""):
            raise KeyError(id_)
        return os.path.join(self.root, id_)

    def list(self):
        out = []
        for d in os.listdir(self.root):
            try:
                out.append(self.get(d))
            except (KeyError, OSError, ValueError):
                pass
        return sorted(out, key=lambda p: p["created"])

    def get(self, id_):
        try:
            with open(os.path.join(self._dir(id_), "persona.json"), encoding="utf8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise KeyError(id_)

    def starter(self, key):
        """The character that came with the program under this key, by whatever name she goes now; None when she was deleted."""
        ps = self.list()
        return next((p for p in ps if p.get("starter") == key), None) or next((p for p in ps if key == "noa" and "starter" not in p and p["name"] == NOA), None)

    def image(self, id_):
        return os.path.join(self._dir(id_), "face.png")

    def rest(self, id_, what="rest"):
        """The films for the waiting screen (restvideo.py), "rest" and "sleep"; may not exist yet."""
        return os.path.join(self._dir(id_), what + ".mp4")

    def _clean(self, d):
        p = {k: str(d[k])[:n].strip() for k, n in FIELDS.items() if d.get(k)}
        p.update({k: max(0, min(2, int(d[k]))) for k in STYLES if k in d})
        return p

    def _save(self, p):
        f = os.path.join(self._dir(p["id"]), "persona.json")
        with open(f + ".tmp", "w", encoding="utf8") as h:
            json.dump(p, h, ensure_ascii=False, indent=1)
        os.replace(f + ".tmp", f)
        return p

    def create(self, photo, d, checked=False):
        if checked:
            img, tips = cv2.imdecode(np.frombuffer(photo, np.uint8), 1), []
        else:
            img, tips = Faces().prepare(photo)
        id_ = uuid.uuid4().hex[:12]
        os.makedirs(self._dir(id_))
        if checked:                                     # as it is: everything prepared for a face is known by the bytes of its picture
            with open(self.image(id_), "wb") as f:
                f.write(photo)
        else:
            cv2.imwrite(self.image(id_), img)
        import time
        p = {"id": id_, "created": time.time(), "name": "דמות חדשה", "voice": "noa", "gender": "female", "language": "he",
             "user_gender": "male", "personality": "", "humor": 1, "initiative": 1, "formality": 0} | self._clean(d)
        return self._save(p) | {"tips": tips}

    def update(self, id_, d):
        return self._save(self.get(id_) | self._clean(d))

    def delete(self, id_):
        if len(self.list()) < 2:
            raise ValueError("זו הדמות האחרונה, אי אפשר למחוק אותה.")
        shutil.rmtree(self._dir(id_))


def prompt(p):
    f = p["gender"] == "female"
    s = [f"{'את' if f else 'אתה'} {p['name']}, דמות דיגיטלית שחיה על הטאבלט בבית של המשתמש ומשוחחת איתו בקול. "
         f"{'דברי' if f else 'דבר'} על עצמך בלשון {'נקבה' if f else 'זכר'}. "
         f"{'פני' if f else 'פנה'} למשתמש בלשון {'נקבה' if p['user_gender'] == 'female' else 'זכר'}."]
    if p["personality"]:
        s.append("האופי שלך: " + p["personality"])
    s.append(("בלי בדיחות.", "מותר הומור קל כשזה מתאים.", "דיבור שובב ומצחיק.")[p["humor"]])
    s.append(("לענות רק על מה שנשאל.", "אפשר לשאול שאלת המשך כשהיא טבעית.", "להציע רעיונות ולשאול שאלות ביוזמתך.")[p["initiative"]])
    s.append(("סגנון דיבור יומיומי.", "סגנון מנומס.", "סגנון רשמי.")[p["formality"]])
    if p["language"] == "en":
        s.append("Answer in English unless the user speaks Hebrew.")
    return " ".join(s)
