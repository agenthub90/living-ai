"""What the voice bot may do, enforced outside of the bot: Claude Code asks this before every tool it uses.

Agent Hub's Webhook knows only two permissions: read and answer, or everything (the whole computer too). The voice needs
the second to reach the house, and it hears whatever is said in the room, so everything that is not listed here is refused.
Set up by scripts/house_guard_setup.py. Refuses (exit 2) also when it does not understand what it was given."""
import json, os, re, sys, urllib.request

HOUSE = "mcp__agenthub__home_assistant_i__"
TALK = re.compile(r"mcp__agenthub__living_talk(_[a-z0-9]+)?__talk")     # only says and hears: mcp/talk.py
READ = {"overview", "search_entities", "get_state", "list_services", "registry", "history", "logbook", "render_template"}
AREA = {"light", "climate", "fan", "media_player", "humidifier", "vacuum"}      # a whole room at once is fine for these
ONE = AREA | {"switch", "cover", "water_heater", "input_boolean"}                # these only by name
DO = re.compile(r"turn_on|turn_off|toggle|set_[a-z_]+|increase_speed|decrease_speed|oscillate|volume_[a-z]+|select_source|"
                r"media_(play|pause|play_pause|stop|next_track|previous_track)|start|stop|pause|return_to_base|"
                r"(open|close|stop)_cover|set_cover_position")
GUARDED = re.compile(r"lock|door|gate|garage|alarm|siren|secur|arm(ed)?_|disarm|intercom|camera|router|modem|firewall|server|"
                     r"valve|gas|דלת|שער|מנעול|אזעק", re.I)
BLINDS = re.compile(r"shutter|blind|tris|curtain|shade|roller|vilon", re.I)
TOUCH = {"mcp__agenthub__pc_desktop", "mcp__agenthub__whatsapp_send"}           # after a touch on the phone (backend/living_ai/approve.py)
GOOGLE = re.compile(r"mcp__agenthub__(gmail|google_calendar)(_[a-z0-9]+)?__(\w+)")
LOOK = {"search_gmail_messages", "get_gmail_message_content", "get_gmail_messages_content_batch", "get_gmail_thread_content",
        "get_gmail_threads_content_batch", "list_gmail_labels", "list_calendars", "get_events", "query_freebusy"}
CHANGE = {"send_gmail_message", "draft_gmail_message", "manage_event"}         # after a touch as well; filters, labels and the rest stay closed
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def local(path):
    """The app's own address on this computer (its port is the installer's, data/setup.json)."""
    try:
        with open(os.path.join(ROOT, "data", "setup.json"), encoding="utf-8-sig") as f:
            port = json.load(f).get("port", 47900)
    except (OSError, ValueError):
        port = 47900
    return f"http://127.0.0.1:{port + 1}/{path}"


APP = os.environ.get("LIVING_AI_APPROVE") or local("approve")
KEY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "line.key")
SWITCHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "house_switches.json")


def switches():
    """A switch can be anything (a stove, a router, a camera's recording), and its id does not tell: only those the owner's
    list holds are open. {"switches": {id: name}, "off_only": {id: name}}; without the file no switch is."""
    try:
        with open(SWITCHES, encoding="utf8") as f:
            d = json.load(f)
        return set(d.get("switches", ())), set(d.get("off_only", ()))
    except (OSError, ValueError, AttributeError, TypeError):
        return set(), set()


def approved(name, given):
    """Asks the app; it shows the question on the phone. Whatever goes wrong is a no."""
    try:
        with open(KEY, encoding="ascii") as f:
            q = urllib.request.Request(APP, json.dumps({"tool": name, "input": given}).encode(), {"Content-Type": "application/json", "X-Line-Key": f.read().strip()})
        with urllib.request.urlopen(q, timeout=75) as r:
            d = json.loads(r.read())
        return d["no"] if d["no"] is None or d["no"] else "refused"
    except Exception as e:
        return f"The approval did not come ({type(e).__name__})."


def listed(v):
    return [] if v in (None, "") else [str(x) for x in v] if isinstance(v, list) else re.split(r"[\s,]+", str(v).strip())


def why_not(name, given):
    if name == "ToolSearch" or TALK.fullmatch(name):
        return None
    if name in TOUCH:
        return approved(name, given)
    if g := GOOGLE.fullmatch(name):
        if g[3] in LOOK:
            approved(name, {})                          # no question: the app only takes note that strangers' words were read
            return None
        return approved(name, given) if g[3] in CHANGE else f"{g[3]} is not open to the voice."
    if not name.startswith(HOUSE):
        return "In a voice conversation only the house, and after an approval the computer's screen, are open."
    tool = name[len(HOUSE):]
    if tool in READ:
        return None
    if tool != "call_service":
        return f"{tool} is not open to the voice."
    domain, service, data = str(given.get("domain", "")), str(given.get("service", "")), given.get("data") or {}
    if not isinstance(data, dict) or not DO.fullmatch(service) or domain not in ONE | {"homeassistant"}:
        return f"{domain}.{service} is not open to the voice. Locks, doors, alarms, scripts and scenes need the owner's approval in the app."
    ids = listed(given.get("entity_id")) + listed(data.get("entity_id"))
    wide = [k for k in ("area_id", "device_id", "floor_id", "label_id") if given.get(k) or data.get(k)]
    if wide and domain not in AREA or not ids and not wide or "all" in ids and domain not in AREA:
        return "Name the exact entity_id for this."
    for e in ids:
        kind = e.split(".")[0]
        if e == "all":
            continue
        if kind not in ONE or domain != "homeassistant" and kind != domain or GUARDED.search(e):
            return f"{e} is not open to the voice."
        if kind in ("switch", "input_boolean"):
            free, off = switches()
            if e not in free and not (e in off and service == "turn_off"):
                return f"{e} is not on the owner's list of switches open to the voice."
        if kind == "cover" and not BLINDS.search(e):
            return f"{e} may be a door or a gate: not open to the voice."
    return None


if __name__ == "__main__":
    try:
        d = json.loads(sys.stdin.buffer.read().decode("utf8"))
        no = why_not(d["tool_name"], d.get("tool_input") or {})
    except Exception as e:
        no = f"not understood ({type(e).__name__})"
    if no:
        sys.stderr.buffer.write((no + " Tell the user briefly in Hebrew, and do not look for another way.").encode("utf8"))
        sys.exit(2)
