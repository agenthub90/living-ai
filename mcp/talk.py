"""The connector "Living Talk" (MCP on stdio, no packages): one tool, `talk`. The bot says a sentence with it and gets back what the user
answered, so a conversation is one run of the bot instead of a new one for every sentence.

Agent Hub starts it. It talks only to the app's server on this computer (127.0.0.1), with a key both read from
data/line.key."""
import json, os, sys, urllib.error, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

def local(path):
    """The app's own address on this computer (its port is the installer's, data/setup.json)."""
    try:
        with open(os.path.join(ROOT, "data", "setup.json"), encoding="utf-8-sig") as f:
            port = json.load(f).get("port", 47900)
    except (OSError, ValueError):
        port = 47900
    return f"http://127.0.0.1:{port + 1}/{path}"


URL = os.environ.get("LIVING_AI_LINE") or local("line")
TOOL = {
    "name": "talk",
    "description": "The live voice conversation. Says `say` aloud to the user, as the character, and waits for what the user answers. "
                   "Returns {heard: what the user said now, about: background}, or {ended: true}: then stop, without calling again, and reply with the single word PASS and nothing else. "
                   "With go_on it does not wait: say what you are about to do, do it with your other tools, then call again with the result. "
                   "With show the user also sees a card on the screen beside you.",
    "inputSchema": {"type": "object", "properties": {"say": {"type": "string", "description": "What to say aloud: plain spoken words, short"},
                                                       "go_on": {"type": "boolean", "description": "true: only before you use other tools for something longer"},
                                                       "show": {"type": "object", "description": "A card on the screen, instead of the one before it; it stays until the user closes it. "
                                                                "Fill in only what helps", "properties": {
                                                           "title": {"type": "string", "description": "Short"},
                                                           "picture": {"type": "string", "description": "What should be seen, a few English words for a search in Wikipedia (a place, an animal, a dish), "
                                                                       "or the https address of a picture. Never anything private"},
                                                           "text": {"type": "string", "description": "Up to a few lines"},
                                                           "items": {"type": "array", "items": {"type": "string"}, "description": "A list, up to 8"},
                                                           "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}},
                                                                    "description": "A table, up to 10 rows of 4; the first is its head"},
                                                           "link": {"type": "string", "description": "An https page the user can open"},
                                                           "hide": {"type": "boolean", "description": "true: only take the card away"}}},
                                                       "gesture": {"type": "string", "enum": ["show", "wave", "good", "count", "two", "heart", "shrug"],
                                                                   "description": "What your hand does while you say it: show presents something (by itself with a card), wave is hello or "
                                                                                  "goodbye, good is a thumb up, count is one important point, two is two things, heart is a hand on the "
                                                                                  "heart (thanks, sorry, warmth), shrug is who knows. "
                                                                                  "Always when the user asks you for a movement; otherwise when one fits what you say. "
                                                                                  "Left out, your own words choose"}},
                    "required": ["say"]},
    "annotations": {"readOnlyHint": True, "openWorldHint": False}}


def talk(say, go_on=False, show=None, gesture=None):
    with open(os.path.join(ROOT, "data", "line.key"), encoding="ascii") as f:
        key = f.read().strip()
    q = urllib.request.Request(URL, json.dumps({"say": str(say)[:4000], "go_on": go_on is True, "show": show, "gesture": gesture}).encode(), {"Content-Type": "application/json", "X-Line-Key": key})
    try:
        with urllib.request.urlopen(q, timeout=170) as r:           # Agent Hub gives a tool 180 s
            return r.read().decode()
    except (urllib.error.URLError, OSError):
        return '{"ended": true, "why": "the app is not running", "now": "Your whole reply is the single word PASS: no other word, and no more calls."}'


def answer(m):
    k, p = m.get("method"), m.get("params") or {}
    if k == "initialize":
        return {"protocolVersion": p.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}}, "serverInfo": {"name": "living-talk", "version": "1"}}
    if k == "tools/list":
        return {"tools": [TOOL]}
    if k == "tools/call" and p.get("name") == "talk":
        d = json.loads(talk(**{k: v for k, v in ({"say": ""} | (p.get("arguments") or {})).items() if k in ("say", "go_on", "show", "gesture")}))
        seen = d.pop("image", None)                                 # what the camera saw, when the user asked about it
        return {"content": [{"type": "text", "text": json.dumps(d, ensure_ascii=False)}] + [{"type": "image", "data": seen, "mimeType": "image/jpeg"}] * bool(seen)}
    if k == "ping":
        return {}


def main():
    sys.stdin.reconfigure(encoding="utf-8"); sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    for line in sys.stdin:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if "id" not in m or "method" not in m:
            continue                                                # a notification
        try:
            r = answer(m)
            out = {"result": r} if r is not None else {"error": {"code": -32601, "message": "unknown"}}
        except Exception as e:
            out = {"error": {"code": -32603, "message": type(e).__name__}}
        print(json.dumps({"jsonrpc": "2.0", "id": m["id"]} | out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
