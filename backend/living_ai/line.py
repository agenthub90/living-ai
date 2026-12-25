"""The open line to the bot: while a conversation goes on, the bot's `talk` tool (mcp/talk.py) waits here for the user's
next words and brings its answer with the next call. Only for this computer, with a key."""
import asyncio, hmac, json, os, secrets, time
from aiohttp import web
from .trace import note

QUIET = 150                                             # seconds without a word: the bot's run ends (a tool may take 180)


def over():
    """What the tool answers when the conversation is over. Told here, where the bot reads it last: "PASS" leaves nothing in its
    chat, and any other word ("No response requested.") stayed there and was announced on the phone, each time."""
    return {"ended": True, "now": "The conversation is over. Your whole reply is the single word PASS: no other word, and no more calls."}


def key(path="data/line.key"):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="ascii") as f:
            f.write(secrets.token_urlsafe(32))
    with open(path, encoding="ascii") as f:
        return f.read().strip()


class Line:
    def __init__(self, quiet=QUIET, secret=None):
        self.quiet, self.secret = quiet, secret or key
        self.secret()                                   # written now: the bot's side reads it before its first call
        self.who = None                                 # the thread it belongs to
        self.words = None                               # what the user said and the bot has not taken yet
        self.wait = None                                # the bot's call that waits for them
        self.answer = None                              # the question that waits for the bot
        self.hello = None                               # what the bot is told once, with the first words
        self.owed = 0                                   # answers to come that nobody wants any more
        self.rang = 0                                   # when the bot was fetched, until its first call
        self.number = 0                                 # which conversation this is
        self.working = False                            # the bot said something and went on to do it
        self.on_say = lambda x, move=None: None         # words nobody waits for (it is done working), and what her hands do with them
        self.on_work = self.on_move = lambda x: None    # working or not; what her hands do while she says the answer that comes now
        self.on_show = lambda x: None                   # a card for the screen (show.py) -> how to ask later what went wrong with it

    @property
    def open(self):
        return self.who is not None

    def start(self, who):
        """The bot was just asked, in the usual way; its first call of `talk` is the answer."""
        self.end()
        self.who, self.owed, self.number, self.hello = who, 0, self.number + 1, None
        self.answer = asyncio.get_running_loop().create_future()
        return self.answer

    def ring(self, who, hello=None):
        """The bot is being fetched while the user still speaks: whatever its first call says answers nothing yet."""
        self.end()
        self.who, self.answer, self.owed, self.number, self.hello = who, None, 1, self.number + 1, hello
        self.rang = time.perf_counter()

    def _work(self, on):
        if on != self.working:
            self.working = on
            self.on_work(on)

    def ask(self, words):
        """The user's next words -> what the bot will say (a future)."""
        if self.answer and not self.answer.done():
            self.drop()
        self.answer = asyncio.get_running_loop().create_future()
        if self.words:                                  # she was interrupted before the bot heard those
            words = words | {"heard": f"{self.words['heard']}\n{words['heard']}"}
        self.words = words
        self._hand()
        return self.answer

    def drop(self):
        """Nobody waits for the answer any more (she was interrupted)."""
        if self.answer and not self.answer.done():
            self.answer.cancel()
            if self.words is None:
                self.owed = 1                           # the bot took the words: its next answer belongs to them

    def end(self):
        """After the conversation, or for another character: the bot's run finishes."""
        self.who = self.words = None
        self._work(False)
        if self.answer and not self.answer.done():
            self.answer.cancel()
        if self.wait and not self.wait.done():
            self.wait.set_result(over())

    def _take(self):
        words, self.words = self.words, None
        if words and self.hello:
            words, self.hello = self.hello | words, None
        return words

    def _hand(self):
        if self.words is not None and self.wait and not self.wait.done():
            self.wait.set_result(self._take())

    async def call(self, say, go_on=False, show=None, move=None):
        """One call of the tool: what the bot says, shows and does with her hands -> what the user says next. go_on: it has something
        to do first and does not wait, but hears what was said meanwhile."""
        if not self.open:
            return over()
        if self.rang:                                   # how long the bot took to get up, and whether words waited for it meanwhile
            note("bot_up", ms=round((time.perf_counter() - self.rang) * 1000), waited=self.words is not None)
            self.rang = 0
        wrong = lambda: None
        if self.owed:                                   # said to words that were followed by others: not aloud, and not shown
            self.owed = 0
        else:
            if show:
                wrong = self.on_show(show) or wrong
                move = move or (None if isinstance(show, dict) and show.get("hide") else "show")
            if self.answer and not self.answer.done() and (say.strip() or self.words is None):
                self.on_move(move if say.strip() else None)
                self.answer.set_result(say.strip())     # nothing: it heard the words and has no answer to them
            elif say.strip():
                self.on_say(say.strip(), move)
        r = await self._next(go_on)
        return r | {"screen": w} if not r.get("ended") and (w := wrong()) else r

    async def _next(self, go_on):
        self._work(go_on)
        if go_on:
            return self._take() or {"go_on": True}
        if self.wait and not self.wait.done():
            self.wait.set_result(over())       # one run at a time: the newest
        self.wait = mine = asyncio.get_running_loop().create_future()
        self._hand()
        try:
            return await asyncio.wait_for(mine, self.quiet)
        except asyncio.TimeoutError:
            if self.wait is mine:
                self.end()
            return over()
        except asyncio.CancelledError:                  # the bot was stopped
            if self.wait is mine:
                self.end()
            raise

    async def http(self, req):
        if not hmac.compare_digest(req.headers.get("X-Line-Key", ""), self.secret()):
            return web.json_response({"error": "no"}, status=401)
        d = await req.json()
        r = await self.call(str(d.get("say", "")), d.get("go_on") is True, d.get("show"), d.get("gesture") if isinstance(d.get("gesture"), str) else None)
        return web.Response(text=json.dumps(r, ensure_ascii=False), content_type="application/json")
