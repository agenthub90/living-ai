"""What she shows on the screen beside her words: a small card with a picture, a list, a table or a link, which the bot sends along with
what it says (mcp/talk.py). Everything in it comes from outside, so it is checked and cut to size here, and a picture is fetched, looked at
and made anew on this computer: the phone and the browser never fetch anything themselves."""
import asyncio, base64, io, ipaddress, logging, re, socket
from urllib.parse import urljoin, urlsplit
from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector
from aiohttp.abc import AbstractResolver
from PIL import Image

log = logging.getLogger("show")
AGENT = "Mozilla/5.0 (compatible; picture viewer)"
BIG, SIDE, MOST = 10_000_000, 1080, 380_000             # bytes that are read, the picture's longer side, and its bytes when it goes out
PIECE = 36_000                                          # bytes of it in one message
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u200e\u200f\u202a-\u202e\u2066-\u2069]")       # also what turns the direction of an address
Image.MAX_IMAGE_PIXELS = 50_000_000


def words(x, n):
    return CTRL.sub("", str(x)).strip()[:n] if isinstance(x, (str, int, float)) and not isinstance(x, bool) else ""


def web_link(u):
    """An https address that a person may open: (address, its site), or None."""
    try:
        p = urlsplit(str(u).strip()[:1000])
        host, port = p.hostname or "", p.port
    except ValueError:
        return None
    if p.scheme != "https" or p.username or p.password or port not in (None, 443) or "." not in host or CTRL.search(p.geturl()) or " " in p.geturl():
        return None
    return p.geturl(), host


def card(d):
    """What the bot asked to show -> what the screen gets, or None: nothing in it. {"hide": true} -> {"hide": True}."""
    if not isinstance(d, dict):
        return None
    if d.get("hide") is True:
        return {"hide": True}
    li = lambda x: x if isinstance(x, list) else []
    out = {"title": words(d.get("title", ""), 80), "text": words(d.get("text", ""), 600),
           "items": [w for x in li(d.get("items"))[:8] if (w := words(x, 120))],
           "rows": [r for x in li(d.get("rows"))[:10] if any(r := [words(c, 40) for c in li(x)[:4]])]}
    out = {k: v for k, v in out.items() if v}
    if link := web_link(d.get("link") or ""):
        out["link"] = {"url": link[0], "site": link[1]}
    if p := words(d.get("picture", ""), 1000):
        out["picture"] = p
    return out if out.keys() - {"title"} or out.get("title") else None


class Public(AbstractResolver):
    """Only addresses out on the internet: nothing at home may be reached through a picture's address."""
    async def resolve(self, host, port=0, family=socket.AF_INET):
        found = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
        out = [{"hostname": host, "host": a[4][0], "port": port, "family": a[0], "proto": a[2], "flags": socket.AI_NUMERICHOST} for a in found]
        if not out or not all(ipaddress.ip_address(a["host"].split("%")[0]).is_global for a in out):
            raise OSError("not a public address")
        return out

    async def close(self):
        pass


def named(u):
    """An address by name; aiohttp would not ask the resolver about a bare number."""
    if not (link := web_link(u)):
        return False
    return not re.fullmatch(r"[\d.]+|.*:.*|0x.*", link[1]) and not link[1].endswith((".local", ".internal", ".lan", ".home", ".localhost"))


def remake(b):
    """The picture alone, without whatever else came in the file."""
    with Image.open(io.BytesIO(b), formats=("JPEG", "PNG", "WEBP", "GIF")) as im:
        if min(im.size) < 40 or im.size[0] * im.size[1] > Image.MAX_IMAGE_PIXELS:
            raise ValueError("size")
        im.draft("RGB", (SIDE, SIDE))
        im = im.convert("RGBA")
    flat = Image.new("RGB", im.size, "white")
    flat.paste(im, mask=im.getchannel("A"))
    for side, q in ((SIDE, 88), (SIDE, 76), (800, 76), (640, 70)):
        flat.thumbnail((side, side), Image.LANCZOS)
        flat.save(o := io.BytesIO(), "JPEG", quality=q, optimize=True)
        if o.tell() <= MOST:
            break
    return o.getvalue()


async def fetch(http, url):
    for _ in range(4):
        if not named(url):
            raise ValueError("address")
        async with http.get(url, allow_redirects=False) as r:
            if r.status in (301, 302, 303, 307, 308):
                url = urljoin(url, r.headers.get("Location", ""))
                continue
            if r.status != 200:
                raise ValueError(f"status {r.status}")
            b = b""
            async for part in r.content.iter_chunked(65536):
                b += part
                if len(b) > BIG:
                    raise ValueError("too large")
            return b
    raise ValueError("redirects")


def fits(title, what):
    """How well an article's name says what was asked for: words of it that were asked, less words that were not."""
    same = lambda a, b: a == b or min(len(a), len(b)) >= 3 and (a.startswith(b) or b.startswith(a) or a.endswith(b) or b.endswith(a))
    split = lambda s: re.findall(r"[^\W_]+", s.lower())
    asked, name = split(what), split(title)
    return sum(1 if any(same(n, w) for w in asked) else -2 for n in name)


async def search(http, what):
    """The picture of the article that is best named for it: (address, its name), or None."""
    for lang in ("he", "en") if re.search("[\u05d0-\u05ea]", what) else ("en", "he"):
        q = {"action": "query", "format": "json", "formatversion": "2", "generator": "search", "gsrsearch": what[:200], "gsrlimit": "6", "prop": "pageimages",
             "piprop": "thumbnail", "pithumbsize": "960", "pilicense": "free"}
        pages = []
        for again in (False, True):
            try:
                async with http.get(f"https://{lang}.wikipedia.org/w/api.php", params=q, allow_redirects=False) as r:
                    if r.status == 429 and not again:   # too many at once: once more, a moment later
                        await asyncio.sleep(1)
                        continue
                    pages = (await r.json(content_type=None)).get("query", {}).get("pages", []) if r.status == 200 else []
            except (ClientError, asyncio.TimeoutError, ValueError):
                pass
            break
        pages = [p for p in pages if p.get("thumbnail", {}).get("source")]
        if pages:                                       # the first one found, unless another is better named for it ("Eiffel Tower", not its copy in Texas)
            p = min(pages, key=lambda p: (-fits(p.get("title", ""), what), p.get("index", 99)))
            return p["thumbnail"]["source"], words(p.get("title", ""), 80)
    return None


async def picture(what, find=search, get=fetch):
    """An https address of a picture, or what should be seen in it -> (JPEG, where it is from), or None."""
    try:
        async with ClientSession(timeout=ClientTimeout(total=12, sock_connect=5), connector=TCPConnector(resolver=Public(), use_dns_cache=False),
                                 headers={"User-Agent": AGENT}) as http:
            if what.lower().startswith(("http:", "https:", "data:", "file:")):
                url, credit = what, (web_link(what) or ("", ""))[1]
            elif found := await find(http, what):
                url, credit = found[0], f"ויקיפדיה: {found[1]}"
            else:
                return None
            return await asyncio.to_thread(remake, await get(http, url)), credit
    except (ClientError, asyncio.TimeoutError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        log.info("no picture: %s %s", type(e).__name__, str(e)[:80])
        return None


class Board:
    """The one card on the screen of a conversation."""
    def __init__(self, emit, get=picture):
        self.emit, self.get, self.n, self.job, self.found = emit, get, 0, None, None

    def show(self, d):
        """-> whether something is shown now."""
        if not (c := card(d)):
            return False
        self.clear()
        self.n += 1
        self.found = None                               # whether its picture was found
        if c.get("hide"):
            self.emit({"type": "hide"})
            return True
        what = c.pop("picture", None)
        self.emit({"type": "show", "id": self.n, "picture": bool(what), **c})
        if what:
            self.job = asyncio.create_task(self._bring(self.n, what))
        return True

    async def _bring(self, n, what):
        r = await self.get(what)
        self.found = bool(r)
        if not r:
            return self.emit({"type": "picture", "id": n, "of": 0})
        b, credit = r
        parts = [b[i:i + PIECE] for i in range(0, len(b), PIECE)]
        for i, p in enumerate(parts):
            self.emit({"type": "picture", "id": n, "n": i, "of": len(parts), "credit": credit, "data": base64.b64encode(p).decode()})

    def clear(self):
        if self.job:
            self.job.cancel()
            self.job = None
