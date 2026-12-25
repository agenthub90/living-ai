"""Voices and ears that run at ElevenLabs and Google, with the owner's own keys. Only for whoever chose them (choices.py): what she says,
or what is said to her, then goes to that company. When one of them does not answer, the engine of this computer takes over."""
import base64, http.client, io, json, logging, ssl, threading, time, wave
import numpy as np

log = logging.getLogger("cloud")
ELEVEN, GEMINI = "api.elevenlabs.io", "generativelanguage.googleapis.com"
RATE = 24000                                            # both give that


class CloudError(RuntimeError):
    """why: what the owner is told."""

    def __init__(self, text, why="לא עונה"):
        super().__init__(text)
        self.why = why


class Wire:
    """One kept connection: the first sentence pays for the handshake, not every one."""

    def __init__(self, host, key, timeout=8, make=None):
        self.host, self.key, self.timeout = host, key, timeout
        self.make = make or (lambda: http.client.HTTPSConnection(host, timeout=timeout, context=ssl.create_default_context()))
        self.c, self.lock = None, threading.Lock()

    def _head(self):
        return {"xi-api-key": self.key} if self.host == ELEVEN else {"x-goog-api-key": self.key}

    def ask(self, method, path, body=None, kind="application/json"):
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        with self.lock:
            for again in (True, False):
                old, self.c = self.c is not None, self.c or self.make()
                try:
                    self.c.request(method, path, body, self._head() | ({"Content-Type": kind} if body is not None else {}))
                    r = self.c.getresponse()
                    d = r.read()
                    break
                except (OSError, http.client.HTTPException) as e:
                    self.close()
                    if isinstance(e, TimeoutError) or not (old and again):         # a kept line that the other side closed: once more
                        raise CloudError(f"{self.host}: {e!r}", "לא עונה") from e
        if r.status >= 300:
            t = d[:600].decode(errors="replace")
            low = t.lower()
            why = ("המפתח לא תקין" if r.status == 401 and "quota" not in low or "api key" in low else
                   "נגמרה המכסה בחשבון" if r.status in (402, 429) or "quota" in low else "החשבון לא מאפשר את זה" if r.status == 403 else "לא עונה")
            raise CloudError(f"{self.host} {path.split('?')[0]} {r.status}: {t[:200]!r}", why)
        return d

    def json(self, *a, **k):
        return json.loads(self.ask(*a, **k))

    def close(self):
        if self.c:
            self.c.close()
        self.c = None


def wav(pcm16k):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(raw(pcm16k))
    return b.getvalue()


def raw(pcm):
    return (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()


def sound(b):
    """16 bit mono at RATE, with a wave header or without -> float32"""
    if b[:4] == b"RIFF":
        with wave.open(io.BytesIO(b)) as w:
            b = w.readframes(w.getnframes())
    return np.frombuffer(b[:len(b) // 2 * 2], "<i2").astype(np.float32) / 32768


class Eleven:
    name = "ElevenLabs"
    # Those that know Hebrew, the quick ones first. Which of them an account may use for speech only a try tells.
    MODELS = ("eleven_v4_turbo", "eleven_v3_conversational", "eleven_v3", "eleven_v4")

    def __init__(self, key, wire=None):
        self.w = wire or Wire(ELEVEN, key)

    def look(self):
        """What this key can do: {"voices": [[id, name]], "model"}. One word is spoken for it, on the account."""
        got = self.w.json("GET", "/v2/voices?page_size=100")["voices"]
        female = lambda v: (v.get("labels") or {}).get("gender") != "female"
        voices = [[v["voice_id"], v.get("name") or v["voice_id"]] for v in sorted(got, key=female)]
        if not voices:
            raise CloudError("no voices", "אין קולות בחשבון")
        last = None
        for m in self.MODELS:
            try:
                if len(self.speak("שלום.", voices[0][0], m)) > RATE // 10:
                    return {"voices": voices, "model": m}
            except CloudError as e:
                last = e
        raise last or CloudError("no Hebrew model", "אין בחשבון קול בעברית")

    def speak(self, text, voice, model):
        return sound(self.w.ask("POST", f"/v1/text-to-speech/{voice}/stream?output_format=pcm_{RATE}", {"text": text, "model_id": model, "language_code": "he"}))

    def hear(self, pcm16k):
        mark = "----noa7f3a91c2"
        f = {"model_id": "scribe_v2", "language_code": "he", "file_format": "pcm_s16le_16", "timestamps_granularity": "none", "tag_audio_events": "false"}
        body = b"".join(f'--{mark}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in f.items())
        body += f'--{mark}\r\nContent-Disposition: form-data; name="file"; filename="a.pcm"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
        return self.w.json("POST", "/v1/speech-to-text", body + raw(pcm16k) + f"\r\n--{mark}--\r\n".encode(), kind="multipart/form-data; boundary=" + mark)["text"].strip()


class Gemini:
    name = "Gemini"
    MODELS, BRAINS = ("gemini-3.8-flash-lite-tts", "gemini-3.8-flash-tts"), ("gemini-3.8-flash", "gemini-flash-latest", "gemini-3.6-flash")
    EAR = "gemini-transcribe-1"
    VOICES = {"Sulafat": "חמים", "Vindemiatrix": "עדין", "Leda": "צעיר", "Aoede": "קליל", "Kore": "יציב", "Despina": "חלק", "Callirrhoe": "רגוע", "Achernar": "רך"}

    def __init__(self, key, wire=None):
        self.w = wire or Wire(GEMINI, key)

    def look(self):
        have, at = set(), ""
        for _ in range(5):
            d = self.w.json("GET", "/v1beta/models?pageSize=1000" + at)
            have |= {m["name"].split("/")[-1] for m in d.get("models", [])}
            if not (n := d.get("nextPageToken")):
                break
            at = "&pageToken=" + n
        pick = lambda names: next((m for m in names if m in have), names[0])
        return {"voices": [[k, f"{k} · {v}"] for k, v in self.VOICES.items()], "model": pick(self.MODELS), "brain": pick(self.BRAINS)}

    def _parts(self, body):
        d = self.w.json("POST", "/v1beta/interactions", {"store": False} | body)
        return [c for s in d.get("steps", []) if s.get("type") == "model_output" for c in s.get("content", [])]

    def speak(self, text, voice, model):
        p = self._parts({"model": model, "input": [{"type": "user_input", "content": [{"type": "text", "text": text}]}],
                         "response_format": {"type": "audio"}, "generation_config": {"speech_config": [{"voice": voice}]}})
        return sound(b"".join(base64.b64decode(c["data"]) for c in p if c.get("type") == "audio" and c.get("data")))

    def hear(self, pcm16k):
        p = self._parts({"model": self.EAR, "input": [{"type": "audio", "data": base64.b64encode(wav(pcm16k)).decode(), "mime_type": "audio/wav"}],
                         "generation_config": {"transcription_config": {"language_codes": ["he-IL"]}}})
        return " ".join(c.get("text", "") for c in p if c.get("type") == "text").strip()


MAKE = {"eleven": Eleven, "gemini": Gemini}


class Try:
    """Asks the company, unless it just failed: then the computer's own engine works alone for a while."""
    REST = 60

    def __init__(self, tell=lambda text: None):
        self.tell, self.until, self.told = tell, 0.0, None

    def __call__(self, f, what):
        if time.time() < self.until:
            return None
        try:
            r = f()
            self.told = None
            return r
        except (CloudError, ValueError, KeyError, EOFError, wave.Error) as e:
            log.warning("%s: %s", what, e)
            self.until = time.time() + self.REST
            why = getattr(e, "why", "לא עונה")
            if self.told != why:                        # once, not with every sentence
                self.told = why
                self.tell(f"{what}: {why}. ממשיכה בינתיים עם מה שבמחשב.")
            return None
