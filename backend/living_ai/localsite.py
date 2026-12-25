"""The site (site/) from this computer itself, for a browser on it: until the owner has an address on the internet, and without one.
Only 127.0.0.1 is served, which browsers trust with the microphone. Its letters are passed here as site/worker.js passes them."""
import asyncio, hashlib, os, re, time
from aiohttp import web

from . import NOA

HOLD, KEEP, HEX = 14, 60, re.compile(r"[0-9a-f]{32}")
CLOSED = {"/worker.js", "/schema.sql"}
WORDS = {".html": "text/html", ".js": "text/javascript", ".webmanifest": "application/manifest+json"}


def named(text, name, ext=".html"):
    """The site's pages for a character of another name. Her name is data there, never code: escaped for where it lands."""
    name = re.sub(r"[\x00-\x1f\u2028\u2029\\\\`$]", "", name)
    if ext == ".html":
        name = name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#39;")
    elif ext == ".js":
        name = name.replace("'", "\\'").replace('"', '\\"').replace("<", "\\x3c")
    else:
        name = name.replace('"', "'")
    return text.replace(NOA, name)


class LocalSite:
    def __init__(self, port, film=lambda: None, root="site", key=None, name=lambda: NOA):
        self.port, self.film, self.root, self.key, self.name = port, film, os.path.abspath(root), key, name      # key: choices.Choices.key; name: what she is called here
        self.url = f"http://127.0.0.1:{port}"
        self.asks, self.answers, self.new = [], {}, asyncio.Condition()

    @web.middleware
    async def only_here(self, req, handler):
        if req.host not in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):            # no DNS rebinding
            raise web.HTTPForbidden()
        return await handler(req)

    async def _until(self, find):
        end = time.time() + HOLD
        async with self.new:
            while not (r := find()) and (left := end - time.time()) > 0:
                try:
                    await asyncio.wait_for(self.new.wait(), left)
                except asyncio.TimeoutError:
                    pass
            return r

    async def ask(self, req):
        m = await req.json()
        if not all(isinstance(m.get(k), str) for k in ("room", "id", "body")) or not HEX.fullmatch(m["id"]):
            return web.json_response({"error": "bad"}, status=400)
        async with self.new:
            self.asks = [a for a in self.asks if time.time() - a[1] < KEEP][-11:] + [({"id": m["id"], "body": m["body"], "room": m["room"]}, time.time())]
            self.new.notify_all()
        return web.json_response({"here": True})

    async def take_key(self, req):
        """A key of a company, typed into the settings on this computer: it goes from this browser to this program and no further (the
        site on the internet has no such address). Only this site's own page may send one, not another site open in the browser."""
        if not self.key or req.headers.get("Origin") not in (self.url, f"http://localhost:{self.port}") or req.content_type != "application/json":
            raise web.HTTPForbidden()
        d = await req.json()
        try:
            await self.key(str(d.get("who")), d.get("key", ""))
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=422)
        return web.json_response({})

    async def answer(self, req):
        body = await self._until(lambda: self.answers.pop(req.query.get("id"), None))
        return web.json_response({"body": body and body[0]})

    async def pc(self, req):
        room = hashlib.sha256(req.headers.get("X-Room-Key", "").encode()).hexdigest()[:32]
        if req.method == "POST":
            m = await req.json()
            async with self.new:
                self.answers = {k: v for k, v in self.answers.items() if time.time() - v[1] < KEEP} | {m["id"]: (m["body"], time.time())}
                self.new.notify_all()
            return web.json_response({})

        def mine():
            got = [a for a, _ in self.asks if a["room"] == room]
            self.asks = [a for a in self.asks if a[0]["room"] != room]
            return got
        return web.json_response({"asks": await self._until(mine) or []})

    async def file(self, req):
        path = "/index.html" if req.path == "/" else req.path
        f = os.path.abspath(self.root + path)
        if path in CLOSED or os.path.commonpath([f, self.root]) != self.root:
            raise web.HTTPNotFound()
        if path == "/media/noa.mp4" and not os.path.isfile(f):          # not sent along: her own waiting film is on this computer
            f = self.film() or f
        if path == "/files/her.json":
            app = "/files/Living-AI.bin"
            return web.json_response({"id": "noa", "film": 0} | ({"apk": app} if os.path.isfile(self.root + app) else {}))
        if not os.path.isfile(f):
            raise web.HTTPNotFound()
        ext = os.path.splitext(f)[1]
        kind = {".webmanifest": "application/manifest+json", ".js": "text/javascript", ".woff2": "font/woff2"}.get(ext)
        if ext in WORDS and (name := self.name()) != NOA:                # the pages say her name: the one she has on this computer
            with open(f, encoding="utf8") as h:
                return web.Response(text=named(h.read(), name, ext), content_type=kind or WORDS[ext], charset="utf-8", headers={"Cache-Control": "no-cache"})
        return web.FileResponse(f, headers={"Cache-Control": "no-cache"} | ({"Content-Type": kind} if kind else {}))

    async def start(self):
        app = web.Application(middlewares=[self.only_here], client_max_size=60000)
        app.add_routes([web.post("/api/ask", self.ask), web.post("/api/key", self.take_key), web.get("/api/answer", self.answer), web.get("/api/pc/wait", self.pc), web.post("/api/pc/answer", self.pc),
                        web.get("/{path:.*}", self.file)])
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", self.port).start()
