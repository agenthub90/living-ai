"""What the bot may do only after a touch on the phone's screen: work on this computer, send a message or a mail, change the calendar. The bot cannot get past
it: scripts/house_guard.py asks here before the tool runs, and a spoken "yes" does not count (anybody in the room can say it)."""
import asyncio, hmac, json, re, time
from datetime import datetime
from aiohttp import web
from .trace import note

PC, MESSAGE = "mcp__agenthub__pc_desktop", "mcp__agenthub__whatsapp_send"
GOOGLE = re.compile(r"mcp__agenthub__(?:gmail|google_calendar)(?:_[a-z0-9]+)?__(\w+)")
MAIL = {"to", "cc", "bcc", "subject", "body", "body_format", "thread_id", "in_reply_to", "references", "user_google_email", "from_name"}
OTHER = re.compile(r"mcp__agenthub__([a-z0-9]+(?:_[a-z0-9]+)*)__(\w+)")      # any connector the owner gave the bot (scripts/voice_guard.py)
EVENT = {"summary": "שם", "start_time": "מתי", "end_time": "עד", "location": "איפה", "attendees": "מוזמנים", "description": "פרטים", "recurrence": "חוזר",
         "response": "תשובה", "event_id": "האירוע", "calendar_id": "יומן", "rsvp_comment": "הערה", "timezone": "אזור זמן", "reminders": "תזכורות",
         "this_and_following": "גם הבאים אחריו", "send_updates": "הודעה למוזמנים"}
SHOWN = 600                                             # letters on the card
WAIT, LASTS, ANNOY = 60, 20 * 60, 20                    # seconds: for the touch; a yes to the computer; a no holds without asking again


def when(t):
    """2026-12-25T20:00:00 as people say it; anything else stays as it is."""
    try:
        d = datetime.fromisoformat(str(t))
    except ValueError:
        return t
    day = f"יום {'שני שלישי רביעי חמישי שישי שבת ראשון'.split()[d.weekday()]} {d.day}.{d.month}.{d.year}"
    zone = f" ({d.strftime('%Z')})" if d.tzinfo else ""
    return day + (f" בשעה {d:%H:%M}{zone}" if len(str(t)) > 10 else "")


def google(name, given):
    """(title, text) of the question, with everything that will happen; or None: something in it would not be seen."""
    given = {k: v for k, v in given.items() if v not in (None, "", [], False)}
    if name in ("send_gmail_message", "draft_gmail_message"):
        if set(given) - MAIL or not given.get("to") or given.get("body_format", "plain") != "plain":
            return None
        people = [f"{w}: {given[k]}" for k, w in (("to", "אל"), ("cc", "העתק"), ("bcc", "עותק נסתר")) if k in given]
        return "לשלוח מייל?" if name[0] == "s" else "לשמור טיוטה?", "\n".join([*people, f"נושא: {given.get('subject', '')}", str(given.get("body", ""))])
    title = {"create": "להוסיף ליומן?", "update": "לשנות ביומן?", "delete": "למחוק מהיומן?", "rsvp": "לענות להזמנה?"}.get(given.get("action"))
    if name != "manage_event" or not title or set(given) - {*EVENT, "action", "user_google_email"} or not given.get("summary"):
        return None
    return title, "\n".join(f"{w}: {when(given[k]) if k.endswith('_time') else given[k]}" for k, w in EVENT.items() if k in given)


def other(connector, tool, given):
    """The question for a connector this app does not know: its name, what it is about to do and every value it was given."""
    show = lambda v: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    rows = [f"{k.replace('_', ' ')}: {show(v)}" for k, v in given.items() if v not in (None, "", [], {}) and k != "-"]
    return f"לאשר פעולה ב-{connector.replace('_', ' ')}?", "\n".join([tool.replace("_", " "), *rows])


class Gate:
    def __init__(self, line, session, wait=WAIT):
        self.line, self.session, self.wait = line, session, wait        # session: () -> the connected phone's, or None
        self.yes = self.no = (None, 0.0)                # the conversation it was said in, and until when
        self.one = asyncio.Lock()

    async def allow(self, tool, given):
        """Why not, or None."""
        g, o = GOOGLE.fullmatch(tool), OTHER.fullmatch(tool)
        if (g or o) and not given:                             # mail or the calendar was read: strangers' words are in the conversation now
            self.yes = None, 0.0
            return None
        s = self.session()
        if not (self.line.open and s):
            return "This is open only during a voice conversation, after the user approves it on the phone."
        if not getattr(s, "approves", False):
            return "The app on the phone has to be updated before it can approve this. Say so."
        async with self.one:
            now, talk = time.time(), self.line.number
            if tool == PC:
                if given.get("vault"):
                    return "Passwords are not typed for a voice. Ask the user to type it."
                if self.yes[0] == talk and now < self.yes[1]:
                    return None
                title, text = "לעבוד על המחשב?", str(given.get("thought") or "")
            elif tool == MESSAGE:
                title, text = f"לשלוח ל{given.get('to', '')}?", str(given.get("text", ""))
            elif g:
                if not (ask := google(g[1], given)):
                    return "Only a plain mail with a named recipient, or one event with its usual fields and always its summary (also to change or delete it), can be approved on the phone. No attachments, forwarding or reply to all."
                title, text = ask
            elif o:
                title, text = other(o[1], o[2], given)
                if len(text) > SHOWN:
                    return "This is too long to be seen whole on the phone, so it cannot be approved there. Ask the user to do it in the chat."
            else:
                return "Not open to the voice."
            if self.no[0] == (talk, tool) and now < self.no[1]:
                return "The user did not approve it."
            ok = await s.approve(title, text if len(text) <= SHOWN else f"{text[:SHOWN]}…\n(ועוד {len(text) - SHOWN} תווים שלא מוצגים)", self.wait)
            note("approve", what="pc" if tool == PC else "google" if g else "other" if o else "message", ok=ok)
            if ok and self.line.open and self.line.number == talk:
                if tool == PC:
                    self.yes = talk, time.time() + LASTS
                return None
            self.no = (talk, tool), time.time() + ANNOY
            return "The user did not approve it."

    async def live(self, req):
        """For the guard of a bot from the template: outside of a voice conversation it is an ordinary bot."""
        if not hmac.compare_digest(req.headers.get("X-Line-Key", ""), self.line.secret()):
            return web.json_response({"error": "no"}, status=401)
        return web.json_response({"on": bool(self.line.open)})

    async def http(self, req):
        if not hmac.compare_digest(req.headers.get("X-Line-Key", ""), self.line.secret()):
            return web.json_response({"error": "no"}, status=401)
        d = await req.json()
        return web.json_response({"no": await self.allow(str(d.get("tool", "")), d.get("input") or {})})
