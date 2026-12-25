"""The browser's way in, through the owner's site, without an open port and without an account.

The site (site/worker.js) only passes two closed letters between a browser and this PC: an offer and its answer. They are
encrypted with a key that only the two have, so the site cannot read them or stand in the middle; from then on picture, sound
and words go straight between the browser and this PC over WebRTC. This PC asks the site for letters, nobody calls it.

A browser is let in once, by a link with a key that works once and for an hour (behind the #, so it never reaches the site)."""
import asyncio, base64, hashlib, json, logging, os, secrets, time
import aioice.ice
from aiohttp import BasicAuth, ClientError, ClientSession, ClientTimeout
from aiortc import RTCIceServer
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

log = logging.getLogger("door")
SITE, KEYS = "data/site.json", "data/site.keys"
ICE = [RTCIceServer(urls="stun:stun.cloudflare.com:3478")]          # only tells each side its own address from outside
# Each of this PC's networks is asked for that; one without a way out never answers, and everybody waited 5 seconds for it.
aioice.ice.Connection.get_component_candidates.__defaults__ = (.8,)
b64 = lambda b: base64.urlsafe_b64encode(b).decode().rstrip("=")
raw = lambda s: base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


class Seal:
    """What two sides with the same secret write to each other. The letter's place is part of it: an answer is never an offer,
    and nothing fits another room or another letter."""

    def __init__(self, secret: bytes, room: str):
        self.room, self.kid = room, hashlib.sha256(b"living-ai kid" + secret).hexdigest()[:16]
        self.box = AESGCM(HKDF(SHA256(), 32, room.encode(), b"living-ai web 1").derive(secret))

    def close(self, way, id_, d):
        iv = secrets.token_bytes(12)
        return b64(iv + self.box.encrypt(iv, json.dumps(d, ensure_ascii=False).encode(), f"{way}|{self.room}|{id_}".encode()))

    def open(self, way, id_, text):
        b = raw(text)
        return json.loads(self.box.decrypt(b[:12], b[12:], f"{way}|{self.room}|{id_}".encode()))


class Peer:
    """A browser's data channel, as the server knows a WebSocket."""
    ice, QUIET = ICE, 25                                            # seconds without a word (it says something every 5)

    def __init__(self):
        self.inbox: asyncio.Queue = asyncio.Queue(maxsize=500)
        self.answer = asyncio.get_running_loop().create_future()
        self.channel, self.late, self.over = None, [], False

    def attach(self, pc):
        @pc.on("datachannel")
        def _(ch):
            self.channel = ch
            ch.on("message", lambda m: isinstance(m, str) and not self.inbox.full() and self.inbox.put_nowait(m))
            ch.on("close", self._end)
            for m in self.late:
                ch.send(m)
            self.late.clear()

        @pc.on("connectionstatechange")
        def _():
            if pc.connectionState in ("failed", "closed"):
                self._end()

    def _end(self):
        if not self.over:
            self.over = True
            if self.inbox.full():
                self.inbox.get_nowait()
            self.inbox.put_nowait(None)

    async def send_str(self, text):
        if '"answer"' in text and (d := json.loads(text)).get("type") == "answer":
            if not self.answer.done():
                self.answer.set_result(d["sdp"])
        elif self.channel and self.channel.readyState == "open":
            self.channel.send(text)
        elif not self.over and len(self.late) < 200:
            self.late.append(text)

    async def close(self):
        if self.channel and self.channel.readyState == "open":
            self.channel.close()
        self._end()

    async def words(self):
        while True:
            try:
                m = await asyncio.wait_for(self.inbox.get(), self.QUIET)
            except asyncio.TimeoutError:
                return
            if m is None:
                return
            yield m


class Door:
    TTL, OLD, WAIT = 3600, 120, 20                                  # seconds: a link; a letter; for the conversation's answer

    def __init__(self, app, load, save, url=None):
        self.app, self.save = app, save
        self.d = json.loads(load() or "null") or {"key": secrets.token_urlsafe(32), "devices": {}}
        if url is None and os.path.exists(SITE):
            with open(SITE, encoding="utf8") as f:
                url = json.load(f).get("url")
        self.url = (url or "").rstrip("/")
        self.room = hashlib.sha256(self.d["key"].encode()).hexdigest()[:32]
        self.password = self.d.get("password", "") if self.url.startswith("https://") else ""       # the whole site's own one, when it has one (scripts/site_go.py)
        self.user = self.d.get("user", "")                              # and its username, when the owner chose one there
        self.links, self.seen, self.jobs, self.up = {}, {}, set(), False
        self.refused, self.again = False, asyncio.Event()               # the site no longer takes that password: asked for on this computer's page
        self.seals = {k: Seal(raw(v["secret"]), self.room) for k, v in self.d["devices"].items()}

    def link(self):
        """For one browser, once."""
        s, now = secrets.token_bytes(16), time.time()
        self.links = {k: v for k, v in self.links.items() if v[1] > now}
        while len(self.links) > 9:
            del self.links[next(iter(self.links))]
        seal = Seal(s, self.room)
        self.links[seal.kid] = seal, now + self.TTL
        return f"{self.url}/#{self.room}.{b64(s)}"

    def forget(self):
        """No browser that was let in gets in any more."""
        self.d["devices"], self.seals = {}, {}
        self.save(json.dumps(self.d))

    def read(self, id_, body):
        """-> (what was asked, how to answer), or None: not from somebody we let in, or not from now."""
        try:
            m = json.loads(body)
            kid, now = str(m["k"]), time.time()
            pair = kid in self.links
            if pair and self.links[kid][1] < now:
                del self.links[kid]
                return None
            seal = self.links[kid][0] if pair else self.seals[kid]
            d = seal.open("ask", id_, m["c"])
            self.seen = {k: t for k, t in self.seen.items() if now - t < 2 * self.OLD}
            if abs(now - d["at"] / 1000) > self.OLD or id_ in self.seen or pair != (d["t"] == "pair"):
                return None
            self.seen[id_] = now
        except (KeyError, ValueError, TypeError, IndexError, InvalidTag):
            return None
        if pair:
            del self.links[kid]
        return d, seal

    def admit(self, name):
        s = secrets.token_bytes(32)
        seal = Seal(s, self.room)
        self.seals[seal.kid] = seal
        self.d["devices"][seal.kid] = {"secret": b64(s), "name": str(name)[:60], "at": time.time()}
        self.save(json.dumps(self.d))
        return {"secret": b64(s)}

    async def take(self, http, id_, body):
        if not (got := self.read(id_, body)):
            log.info("a letter that is not from a browser we know")
            return
        d, seal = got
        if d["t"] == "pair":
            log.info("a browser was let in")
            r = self.admit(d.get("name", ""))
        elif d["t"] == "warm":
            r = self.app.warm_web(d.get("avatar"))
        elif d["t"] == "choices":
            try:
                c = self.app.rt.choices
                r = self.app.settings(c.change(d["set"]) if isinstance(d.get("set"), dict) else c.tell())
            except ValueError as e:
                r = {"error": str(e)}
        elif d["t"] == "talk":
            r = await self.talk(d)
        else:
            return
        await self.post(http, id_, seal.close("answer", id_, r))

    async def talk(self, d):
        p, q = Peer(), {str(k): str(v) for k, v in (d.get("q") or {}).items()}
        p.inbox.put_nowait(json.dumps({"type": "offer", "sdp": str(d["sdp"])}))
        t = asyncio.create_task(self.app.talk(p, p.words(), q))
        self.jobs.add(t)
        t.add_done_callback(lambda t: (self.jobs.discard(t), t.cancelled() or t.exception() and log.error("talk: %r", t.exception())))
        try:
            return {"sdp": await asyncio.wait_for(p.answer, self.WAIT)}
        except asyncio.TimeoutError:
            await p.close()
            return {"error": "busy"}

    async def post(self, http, id_, text):
        for wait in (0, .5, 2):
            await asyncio.sleep(wait)
            try:
                async with http.post(self.url + "/api/pc/answer", json={"id": id_, "body": text}, headers=self._head, auth=self._auth) as r:
                    if r.status == 200:
                        return
            except (ClientError, asyncio.TimeoutError):
                pass
        log.warning("an answer did not reach the site")

    @property
    def _head(self):
        return {"X-Room-Key": self.d["key"]}

    @property
    def _auth(self):
        return BasicAuth(self.user or "noa", self.password, "utf8") if self.password else None

    async def word(self, user, word):
        """The site's password was changed where it is kept (Sites): the new one, typed on this computer, once the site takes it."""
        user, word = str(user or "").strip(), str(word or "")
        if not word or ":" in user or len(user) > 60 or len(word) > 200:
            raise ValueError("מזינים את הסיסמה של האתר.")
        try:
            async with ClientSession(timeout=ClientTimeout(total=15)) as http:
                async with http.get(self.url + "/favicon.svg", auth=BasicAuth(user or "noa", word, "utf8")) as r:
                    code = r.status
        except (ClientError, asyncio.TimeoutError):
            raise ValueError("האתר לא ענה. בודקים את הרשת ומנסים שוב.") from None
        if code == 401:
            raise ValueError("האתר לא קיבל את הסיסמה הזאת." + ("" if user else " אם הוגדר לו שם משתמש, מזינים גם אותו."))
        if code != 200:
            raise ValueError(f"האתר ענה {code}. מנסים שוב בעוד רגע.")
        self.user, self.password = user, word
        self.d = {k: v for k, v in self.d.items() if k != "user"} | {"password": word} | ({"user": user} if user else {})
        self.save(json.dumps(self.d))
        self.refused = False
        self.again.set()

    async def run(self):
        if not self.url:
            return
        self.save(json.dumps(self.d))
        wait = 1
        async with ClientSession(timeout=ClientTimeout(total=45, sock_connect=10)) as http:
            while True:
                try:
                    async with http.get(self.url + "/api/pc/wait", headers=self._head, auth=self._auth) as r:
                        self.refused = r.status == 401
                        if r.status != 200:
                            raise ValueError(f"the site says {r.status}")
                        asks = (await r.json())["asks"]
                    if not self.up:
                        log.info("the site is connected")
                    self.up, wait = True, 1
                    for a in asks:
                        t = asyncio.create_task(self.take(http, str(a["id"]), a["body"]))
                        self.jobs.add(t)
                        t.add_done_callback(lambda t: (self.jobs.discard(t), t.cancelled() or t.exception() and log.error("letter: %r", t.exception())))
                except (ClientError, asyncio.TimeoutError, ValueError, KeyError) as e:
                    if self.up or wait == 1:
                        log.warning("no site: %s", str(e) or type(e).__name__)
                    self.up = False
                    try:
                        await asyncio.wait_for(self.again.wait(), wait)         # at once when the owner gave the new password
                        wait = 1
                    except asyncio.TimeoutError:
                        wait = min(60, wait * 2)
                    self.again.clear()
