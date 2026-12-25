"""Which engines she works with: her brain, her voice and her ears. As installed everything is as it always was: the bot in Agent Hub thinks,
this computer speaks and hears. The owner can give each of them to a company, with a key of their own.

The choice is made anywhere (the site, the app). A key is typed only on this computer's own page (/keys): it is checked, encrypted for this
Windows user (as the other secrets are) and never shown or sent anywhere else again."""
import asyncio, html, json, logging, os
import numpy as np
from aiohttp import web
from . import NOA
from .providers.cloud import GEMINI, MAKE, RATE, CloudError, Try
from .providers.llm_agenthub import read_token, write_token
from .providers.llm_llama import OpenAICompatLLM
from .timeline import resample

log = logging.getLogger("choices")
FILE, KEYS = "data/choices.json", "data/cloud.keys"
WHO = {"brain": ("own", "gemini"), "voice": ("own", "eleven", "gemini"), "ear": ("own", "eleven", "gemini")}
NAMES = {"eleven": "ElevenLabs", "gemini": "Gemini"}
WHERE = {"eleven": "https://elevenlabs.io/app/settings/api-keys", "gemini": "https://aistudio.google.com/apikey"}


class Choices:
    name = staticmethod(lambda: NOA)                 # what she is called on this computer (server.App.her)

    def __init__(self, tts, stt, brain, tell=lambda text: None, file=FILE, load=lambda: read_token(KEYS), save=lambda t: write_token(t, KEYS), make=None):
        self.file, self.save, self.make = file, save, make or MAKE
        self.keys = json.loads(load() or "{}")
        self.d = {"use": {}, "voice": {}, "can": {}}
        if os.path.exists(file):
            with open(file, encoding="utf8") as f:
                self.d |= json.load(f)
        self.bot, self.mind = brain, None
        self.made = {}
        self.voice, self.ear = Voice(self, tts, Try(tell)), Ear(self, stt, Try(tell))

    def use(self, what):
        """Who does this now: "own" also when the key was taken away."""
        w = self.d["use"].get(what, "own")
        return w if w in WHO[what] and (w == "own" or w in self.keys) else "own"

    def company(self, who):
        if who not in self.made:
            self.made[who] = self.make[who](self.keys[who])
        return self.made[who]

    def model(self, who, what="model"):
        return self.d["can"].get(who, {}).get(what) or (self.make[who].MODELS if what == "model" else self.make[who].BRAINS)[0]

    def voice_of(self, who):
        have = self.d["can"].get(who, {}).get("voices") or [[None, ""]]
        v = self.d["voice"].get(who)
        return v if any(v == h[0] for h in have) else have[0][0]

    def brain(self):
        """Who answers in the conversation that begins now."""
        if self.use("brain") == "own":
            return self.bot
        key, model = self.keys["gemini"], self.model("gemini", "brain")
        if not self.mind or self.mind[0] != (key, model):
            self.mind = (key, model), OpenAICompatLLM(f"https://{GEMINI}/v1beta/openai", model, key=key, extra={"reasoning_effort": "low"}, max_tokens=1200)
            self.mind[1].warm = False
        return self.mind[1]

    def _keep(self):
        with open(self.file + ".tmp", "w", encoding="utf8") as f:
            json.dump(self.d, f, ensure_ascii=False)
        os.replace(self.file + ".tmp", self.file)

    def tell(self):
        """For the settings screen; no key and nothing of a key."""
        return {"use": {k: self.use(k) for k in WHO}, "may": WHO, "names": NAMES, "where": WHERE, "keys": {k: k in self.keys for k in NAMES},
                "voices": {k: self.d["can"].get(k, {}).get("voices", []) for k in NAMES if k in self.keys},
                "voice": {k: self.voice_of(k) for k in NAMES if k in self.keys}}

    def change(self, d):
        """{"use": {what: who}, "voice": {who: id}} -> tell(), or ValueError in words for the owner."""
        use, voice = d.get("use") or {}, d.get("voice") or {}
        if not isinstance(use, dict) or not isinstance(voice, dict) or any(w not in WHO.get(k, ()) for k, w in use.items()):
            raise ValueError("הבחירה הזאת לא קיימת")
        for w in use.values():
            if w != "own" and w not in self.keys:
                raise ValueError(f"צריך קודם מפתח של {NAMES[w]}")
        for w, v in voice.items():
            if w not in self.keys or not any(v == h[0] for h in self.d["can"].get(w, {}).get("voices", [])):
                raise ValueError("הקול הזה לא קיים")
        self.d["use"] |= use
        self.d["voice"] |= voice
        self.voice.go.until = self.ear.go.until = 0
        self._keep()
        log.info("works with %s", {k: self.use(k) for k in WHO})
        return self.tell()

    async def key(self, who, key):
        """A new key, once it works; "" takes the old one away."""
        if who not in NAMES:
            raise ValueError("השירות הזה לא קיים")
        key = str(key).strip()
        if not key:
            self.keys.pop(who, None)
            self.d["can"].pop(who, None)
        else:
            if len(key) > 300 or not key.isascii() or not key.isprintable() or " " in key:
                raise ValueError("זה לא נראה כמו מפתח")
            made = self.make[who](key)
            try:
                can = await asyncio.to_thread(made.look)
            except (CloudError, KeyError, ValueError) as e:
                log.warning("a key of %s was not taken: %s", NAMES[who], e)
                raise ValueError(f"{NAMES[who]}: {getattr(e, 'why', 'התשובה לא ברורה')}") from None
            self.keys[who], self.d["can"][who] = key, can
        self.made.pop(who, None)
        self.save(json.dumps(self.keys))
        self._keep()
        return self.tell()

    # -- this computer's own page --------------------------------------------------------------------
    @staticmethod
    def _here(req):
        host = req.host
        if host.split(":")[0] not in ("127.0.0.1", "localhost"):            # no DNS rebinding
            raise web.HTTPForbidden()
        if req.method != "GET" and (req.headers.get("Origin") != "http://" + host or req.content_type != "application/json"):
            raise web.HTTPForbidden()                                       # no other site in this browser

    async def page(self, req):
        self._here(req)
        rows = "".join(f"""<form data-who="{k}"><h2>{n}</h2><p class=is>{'יש מפתח, והוא נבדק.' if k in self.keys else 'עדיין אין מפתח.'}</p>
<label for="{k}">מפתח API של {n}</label><input id="{k}" type=password dir=ltr autocomplete=off spellcheck=false>
<div><button>בדיקה ושמירה</button><button type=button class=no {'' if k in self.keys else 'hidden'}>מחיקת המפתח</button><a href="{html.escape(WHERE[k])}" target=_blank rel="noopener noreferrer">איפה מוציאים מפתח</a></div></form>"""
                       for k, n in NAMES.items())
        return web.Response(content_type="text/html", headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"}, text=PAGE.replace(NOA, html.escape(self.name())).replace("ROWS", rows))

    async def http(self, req):
        self._here(req)
        d = await req.json()
        try:
            await self.key(str(d.get("who")), d.get("key", ""))
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=422)
        return web.json_response({})


class Voice:
    """Her voice, whoever makes it; always at the rate of this computer's own one."""

    def __init__(self, choices, own, go):
        self.c, self.own, self.go = choices, own, go
        self.sample_rate = getattr(own, "sample_rate", None)

    @property
    def gpu(self):
        return getattr(self.own, "gpu", False) and self.c.use("voice") == "own"

    def voices(self):
        return self.own.voices()

    def named(self, voice):
        """Under which name what this voice said is kept."""
        who = self.c.use("voice")
        return voice if who == "own" else f"{who}-{self.c.voice_of(who)}"

    def _far(self, who, text):
        a = self.c.company(who).speak(text, self.c.voice_of(who), self.c.model(who))
        if len(a) < 240:
            raise CloudError("no sound came")
        return resample(a, RATE, self.sample_rate)

    def synthesize(self, text, voice, *a, **k):
        who = self.c.use("voice")
        r = None if who == "own" else self.go(lambda: self._far(who, text), f"הקול של {NAMES[who]}")
        return self.own.synthesize(text, voice, *a, **k) if r is None else r

    def sure(self, text, voice):
        """The same, but never in another voice: for what is kept."""
        who = self.c.use("voice")
        return self.own.synthesize(text, voice) if who == "own" else self._far(who, text)


class Ear:
    """The computer's own ear follows along all the time (it tells when a sentence is over and shows the words); the whole sentence is
    heard once more by whoever was chosen."""
    LONG = 60 * 16000

    def __init__(self, choices, own, go):
        self.c, self.own, self.go, self.kept = choices, own, go, []

    def reset(self):
        self.kept = []
        self.own.reset()

    def feed(self, pcm):
        if self.c.use("ear") != "own":
            self.kept.append(pcm)
        return self.own.feed(pcm)

    def finish(self):
        who, kept, self.kept = self.c.use("ear"), self.kept, []
        near = self.own.finish()
        if who == "own" or not kept or not near.strip():            # no word in it: a noise in the room goes nowhere
            return near
        far = self.go(lambda: self.c.company(who).hear(np.concatenate(kept)[-self.LONG:]), f"השמיעה של {NAMES[who]}")
        return far or near


PAGE = """<!doctype html><html lang=he dir=rtl><meta charset=utf-8><meta name=viewport content="width=device-width"><title>המפתחות של נועה</title>
<style>body{margin:0 auto;max-width:600px;padding:48px 24px;background:#17120e;color:#f4eee3;font:18px/1.55 "Segoe UI",sans-serif}h1{font-size:34px;margin:0 0 8px}h2{margin:0;font-size:24px}
form{margin-top:28px;padding:22px;border-radius:22px;background:#241c16}form p{margin:2px 0 14px}label{display:block;margin-bottom:6px}
input{box-sizing:border-box;width:100%;min-height:52px;padding:0 18px;border-radius:26px;border:1.5px solid #f4eee361;background:#17120e;color:inherit;font:inherit}
div{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-top:14px}button{min-height:48px;padding:0 22px;border:0;border-radius:24px;background:#f4eee3;color:#17120e;font:600 17px "Segoe UI";cursor:pointer}
button:disabled{opacity:.6}.no{background:none;color:inherit;border:1.5px solid #f4eee361}a{color:#f0c79a}:focus-visible{outline:3px solid #f4eee3;outline-offset:3px}[hidden]{display:none}</style>
<h1>המפתחות של נועה</h1><p>המפתח נבדק מול השירות, נשמר מוצפן במחשב הזה, ולא מוצג שוב. השימוש בשירות מחויב בחשבון שלכם. בבדיקה של ElevenLabs נאמרת מילה אחת על חשבון המכסה.</p>
ROWS
<p>אחרי השמירה חוזרים להגדרות של נועה ובוחרים במה להשתמש.</p>
<script>for (const f of document.forms) { const say = (t) => { f.querySelector('.is').textContent = t }
 const send = async (key) => { const b = f.querySelectorAll('button'); b.forEach((x) => { x.disabled = true }); say(key ? 'בודקת את המפתח' : 'מוחקת')
  try { const r = await fetch('/keys', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ who: f.dataset.who, key }) })
   const d = await r.json(); if (r.ok) { f.querySelector('input').value = ''; f.querySelector('.no').hidden = !key } say(r.ok ? (key ? 'המפתח עובד ונשמר.' : 'המפתח נמחק.') : d.error) } catch { say('המחשב לא ענה. לנסות שוב.') }
  b.forEach((x) => { x.disabled = false }) }
 f.onsubmit = (e) => { e.preventDefault(); const k = f.querySelector('input').value.trim(); if (k) send(k) }
 f.querySelector('.no').onclick = () => send('') }
document.getElementById(location.hash.slice(1))?.focus()</script></html>"""
