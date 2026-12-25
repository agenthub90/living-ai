"""Agent Hub's own MCP server on this PC (Settings -> Connect apps (MCP)): signed in once, with the owner's yes, for one bot only.
The tokens are kept encrypted for this Windows user and never logged."""
import asyncio, base64, hashlib, html, json, os, re, secrets, time
from aiohttp import ClientError, ClientSession, ClientTimeout
from .llm_agenthub import BrainError, read_token, write_token

URL, FILE = "http://127.0.0.1:47810", "data/agenthub.mcp"
CLOSED = "אייג'נט האב לא עונה כרגע. כדאי לבדוק שהוא פתוח במחשב."
AGAIN = "הכניסה לאייג'נט האב כבר לא תקפה. צריך לאשר אותי שם מחדש."


class Hub:
    def __init__(self, url=URL, load=lambda: read_token(FILE), save=lambda s: write_token(s, FILE)):
        self.url, self.load, self.save = url, load, save
        self.http = self.keys = None
        self.renew, self.n = asyncio.Lock(), 0

    def _session(self):
        if self.http is None or self.http.closed:
            self.http = ClientSession(timeout=ClientTimeout(total=60, sock_connect=2))
        return self.http

    async def _token(self, stale=None):
        """The access token; a new pair when it is about to end, or when `stale` was just refused."""
        async with self.renew:
            if self.keys is None:
                self.keys = json.loads(self.load() or "null")
            k = self.keys
            if not k:
                raise BrainError("not signed in to Agent Hub's MCP", "עוד לא חיברו אותי לאייג'נט האב. צריך לאשר אותי שם.")
            if k["until"] - time.time() < 60 or k["access"] == stale:
                r = await self._post("/token", {"grant_type": "refresh_token", "refresh_token": k["refresh"], "client_id": k["client"]})
                self.keep(k["client"], r)
            return self.keys["access"]

    def keep(self, client, r):
        self.keys = {"client": client, "access": r["access_token"], "refresh": r["refresh_token"], "until": time.time() + r["expires_in"]}
        self.save(json.dumps(self.keys))

    async def _post(self, path, form):
        try:
            async with self._session().post(self.url + path, data=form) as r:
                d = await r.json(content_type=None)
        except (ClientError, asyncio.TimeoutError, ValueError) as e:
            raise BrainError(f"Agent Hub's MCP did not answer: {type(e).__name__}", CLOSED)
        if r.status >= 400:
            raise BrainError(f"Agent Hub's MCP refused the sign-in: {d.get('error')}", AGAIN)
        return d

    async def call(self, tool, most=60, **args):
        """One tool of Agent Hub -> what it answered. most: seconds."""
        refused = None
        for _ in range(2):
            key = await self._token(refused)
            self.n += 1
            q = {"jsonrpc": "2.0", "id": self.n, "method": "tools/call", "params": {"name": tool, "arguments": args}}
            try:
                async with self._session().post(self.url + "/mcp", json=q, timeout=ClientTimeout(total=most, sock_connect=2), headers={
                        "Authorization": f"Bearer {key}", "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"}) as r:
                    if r.status == 401:
                        refused = key
                        continue
                    d = await r.json(content_type=None)
            except (ClientError, asyncio.TimeoutError, ValueError) as e:
                raise BrainError(f"Agent Hub's MCP did not answer: {type(e).__name__}", CLOSED)
            if r.status >= 400 or "error" in d:
                raise BrainError(f"Agent Hub's MCP {r.status}: {str(d.get('error'))[:200]}", "יש תקלה באייג'נט האב.")
            text = "".join(c.get("text", "") for c in d["result"].get("content", []))
            if d["result"].get("isError"):
                raise BrainError(f"{tool}: {text[:200]}", "אייג'נט האב לא נתן לי לעשות את זה.")
            try:
                return json.loads(text)
            except ValueError:
                return text
        raise BrainError("signed out of Agent Hub's MCP", AGAIN)

    async def close(self):
        if self.http:
            await self.http.close()

    # -- signing in, once (scripts/agenthub_mcp.py) ------------------------------------------------
    async def sign_in(self, show, name="Living AI", most=540):
        """Asks to be let in. `show` gets the number that Agent Hub shows beside the question; the owner answers there."""
        back, verifier, state = "http://127.0.0.1/living-ai", secrets.token_urlsafe(48), secrets.token_urlsafe(16)
        s = self._session()
        async with s.post(self.url + "/register", json={"client_name": name, "redirect_uris": [back], "token_endpoint_auth_method": "none"}) as r:
            client = (await r.json())["client_id"]
        q = {"response_type": "code", "client_id": client, "redirect_uri": back, "state": state, "code_challenge_method": "S256",
             "code_challenge": base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")}
        async with s.get(self.url + "/authorize", params=q, allow_redirects=False) as r:
            page = html.unescape(await r.text())
        id_ = re.search(r'const id = "([\w-]{10,})"', page)
        number = re.search(r">\s*(\d{4})\s*<", page)
        if not id_:
            raise BrainError("the sign-in page was not understood", AGAIN)
        show(number and number[1])
        end = time.time() + most
        while time.time() < end:
            async with s.get(self.url + "/authorize/wait", params={"id": id_[1]}) as r:
                if (await r.json())["status"] != "waiting":
                    break
            await asyncio.sleep(1)
        async with s.get(self.url + "/authorize/go", params={"id": id_[1]}, allow_redirects=False) as r:
            to = r.headers.get("Location", "")
        code = re.search(r"[?&]code=([^&]+)", to)
        if not code or f"state={state}" not in to:
            raise BrainError("the owner did not let it in", AGAIN)
        self.keep(client, await self._post("/token", {"grant_type": "authorization_code", "code": code[1], "client_id": client,
                                                      "redirect_uri": back, "code_verifier": verifier}))
