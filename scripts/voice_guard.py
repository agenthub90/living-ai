"""What a bot made from the template may do while somebody talks with it aloud. Claude Code asks this before every tool (voice_guard_setup.py).

Written in the chat it is an ordinary bot, with what its owner lets it. In a voice conversation anybody in the room can speak, so then:
the connectors its owner gave it are read freely, whatever changes something waits for a touch on the phone (backend/living_ai/approve.py),
and the computer's files and commands, the vault, locks, doors and alarms are closed."""
import json, os, re, sys, urllib.error, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import house_guard as g

LIVE = os.environ.get("LIVING_AI_LIVE") or g.local("live")
HOME = re.compile(r"mcp__agenthub__home_assistant[a-z0-9_]*?__(\w+)")
OTHER = re.compile(r"mcp__agenthub__([a-z0-9]+(?:_[a-z0-9]+)*)__(\w+)")
LOOKS = re.compile(r"(^|_)(get|list|search|read|find|query|fetch|lookup|overview|status|history|describe|show|view|check|count)(_|$)")
ACTS = re.compile(r"(^|_)(create|add|update|set|edit|write|send|post|delete|remove|move|modify|manage|upload|share|invite|pay|buy|order|book|run|execute|call|start|stop|"
                  r"install|draft|reply|archive|mark|cancel|clear|reset|open|close|grant|approve|sign|login|auth|password|secret|token|key|credential|export|download)(_|$)")


def live():
    """Whether somebody talks with the bot now. When the app is not running nobody does."""
    try:
        with open(g.KEY, encoding="ascii") as f:
            q = urllib.request.Request(LIVE, headers={"X-Line-Key": f.read().strip()})
        with urllib.request.urlopen(q, timeout=5) as r:
            return json.loads(r.read())["on"] is True
    except (FileNotFoundError, ConnectionError):
        return False
    except urllib.error.URLError as e:
        return not isinstance(e.reason, ConnectionError)        # it runs and does not answer: as if somebody talks


def why_not(name, given):
    if name in ("ToolSearch", "WebSearch") or g.TALK.fullmatch(name):
        return None
    if name in g.TOUCH or g.GOOGLE.fullmatch(name):
        return g.why_not(name, given)
    if m := HOME.fullmatch(name):
        no = g.why_not(g.HOUSE + m[1], given)
        return g.approved(name, given) if no and "list of switches" in no else no
    if m := OTHER.fullmatch(name):
        if LOOKS.search(m[2]) and not ACTS.search(m[2]):
            g.approved(name, {})                                # no question: the app only takes note that strangers' words were read
            return None
        return g.approved(name, given or {"-": "-"})
    return "In a voice conversation the computer's files and commands are closed."


if __name__ == "__main__":
    try:
        d = json.loads(sys.stdin.buffer.read().decode("utf8"))
        no = why_not(d["tool_name"], d.get("tool_input") or {}) if live() else None
    except Exception as e:
        no = f"not understood ({type(e).__name__})"
    if no:
        sys.stderr.buffer.write((no + " Tell the user briefly in their language, and do not look for another way.").encode("utf8"))
        sys.exit(2)
