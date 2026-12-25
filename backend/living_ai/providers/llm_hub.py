"""The bot over MCP both ways, without a Webhook: Agent Hub's MCP server gets it up (`send_message`), and from there every word goes
through its own `talk` tool (line.py). What it must know every time is in the bot's instructions (scripts/agenthub_mcp.py puts it there);
who it is in this conversation comes with the first words."""
import asyncio, logging, uuid
from .hub import Hub
from .llm_agenthub import ANY, COMPUTER, GOOGLE, HOUSE, LIVE, OPENING, OVERRIDE, SHOW, AgentHubLLM, BrainError, known, settings
from ..line import Line

log = logging.getLogger("agenthub")
HIDDEN = "[This chat has had Google data"                # its words are read in Agent Hub only; what is said aloud came through `talk`


def standing(given=None):
    """What the bot must know in every conversation; kept in its instructions in Agent Hub."""
    given = settings() if given is None else given
    text = f"""כשההודעה של המשתמש היא בדיוק "{OPENING}", נפתחה שיחה קולית באפליקציה Living AI. קוראים מיד ל-talk עם say ריק, בלי ברכה ובלי לכתוב כלום.
ב-heard יחזור מה שהמשתמש אמר, ובפעם הראשונה גם character: מי הדמות בשיחה הזאת, איך היא מדברת ומה ידוע לה. מתנהגים לפי זה עד סוף השיחה.
""" + LIVE + SHOW
    if given.get("any"):                                # a bot from the template: whatever its owner connected (scripts/voice_guard.py)
        text += ANY + COMPUTER
    if given.get("house"):
        text += HOUSE + known() + COMPUTER
    return (text + (GOOGLE % given["google"] if given.get("google") else "")).strip()


class AgentHubMCP(AgentHubLLM):
    def __init__(self, hub=None, **k):
        super().__init__(**k)
        self.line, self.hub = self.line or Line(), hub or Hub()

    async def check(self):
        if self.may is None:
            await self.hub.call("get_bot", bot=self.bot)
            self.may = {"tools": True, "memory": "bot"}
        return self.may

    def _thread(self, key):
        return key                                      # all of them talk in the bot's one chat

    def forget(self):
        """The user cleared what was said: the bot starts afresh; its chat in Agent Hub stays as it is."""
        self.hang_up()
        self.clearing = asyncio.create_task(self._clear())

    async def _clear(self):
        try:
            async with self.one:
                await self.hub.call("compact_conversation", bot=self.bot, mode="fresh")
                self.said = 0
                self._save()
        except BrainError as e:
            log.warning("the bot did not start afresh: %s", e)

    LONG, PATIENCE = 150, 6                             # answers; seconds
    tidying = False

    async def tidy(self):
        """Nobody talks: a conversation that grew long is summed up now. Left to itself Agent Hub does it when it is full, which is
        in the middle of an answer, and takes a minute or two."""
        if self.said < self.LONG or self.line.open or self.one.locked():
            return False
        async with self.one:
            before, self.said = self.said, self.LONG - 30           # refused: again after some more talk, not every minute
            self.tidying = True
            try:
                if not (await self.hub.call("get_bot", bot=self.bot)).get("replying"):
                    await self.hub.call("compact_conversation", bot=self.bot, mode="compact", most=240)
                    self.said = 0
                    log.info("the bot summed up its conversation, after %d answers", before)
                else:
                    self.said = before                              # its owner writes to it right now
            except BrainError as e:
                log.warning("the bot did not sum up its conversation: %s", e)
            finally:
                self.tidying = False
            self._save()
        return not self.said

    def hang_up(self):
        super().hang_up()
        self._save()

    def _body(self, messages, may, key, about):
        return {"character": OVERRIDE + messages[0]["content"]}, key, None

    async def _open(self, thread, make, ring=False):
        try:
            await asyncio.wait_for(self.one.acquire(), self.PATIENCE if self.tidying else None)
        except asyncio.TimeoutError:                    # somebody turned to her in that very minute: better told than kept waiting
            raise BrainError("the bot is summing up its conversation", "רגע, אני מסדרת לעצמי את הזיכרון. אפשר לשאול שוב בעוד דקה?")
        try:
            self._room()
            hello, _ = make()
        except BaseException:
            self.one.release()
            raise
        self.line.ring(thread, hello)
        self.run = asyncio.create_task(self._keep(None, None))
        self.run.add_done_callback(lambda t: t.cancelled() or t.exception())

    async def _begin(self, thread, make, words):
        await self._open(thread, make)
        return self.line.ask(words)

    async def _reply(self, body, told=None):
        d, said, asks = await self.hub.call("send_message", bot=self.bot, text=OPENING, wait=False, id=uuid.uuid4().hex), {}, None
        start = asyncio.get_running_loop().time()
        while True:
            said |= {m["id"]: m.get("text", "") for m in d.get("messages") or [] if m.get("from") == "assistant"}
            if d["status"] == "finished":
                break
            if d["status"] == "waiting_for_you" and asks is None:
                asks = (d.get("waiting_for_you") or {}).get("kind", "")
                log.warning("the bot waits for the user in Agent Hub: %s", asks)
            if not self.line.open and asyncio.get_running_loop().time() - start > self.give_up:
                raise BrainError("no answer in time", "לא קיבלתי תשובה מאייג'נט האב בזמן. אפשר לנסות שוב?")
            if asks is not None:
                await asyncio.sleep(1)                  # such a wait comes back at once
            d = await self.hub.call("wait_for_bot", cursor=d["cursor"], timeout_seconds=40)
        reply = "\n".join(t for t in said.values() if t)
        if HIDDEN in reply:
            raise BrainError("the bot wrote its answer instead of saying it", "התשובה כתובה בצ'אט באייג'נט האב.")
        return {"ok": True, "status": "answered", "reply": reply}

    async def _stop(self):
        try:
            await self.hub.call("stop_reply", bot=self.bot)
        except BrainError as e:
            log.warning("stop failed: %s", e)
        finally:
            self.one.release()

    async def _answer(self, messages, may, key, about):
        now, words = messages[-1]["content"], {}
        if isinstance(now, list):
            words = {"image": p["file"]["base64"] for p in now if p["type"] == "file"}
            now = "\n".join(p["text"] for p in now if p["type"] == "text")
        words |= {"heard": now} | ({"about": about} if about else {})

        def make():
            hello, *_ = self._body(messages, may, key, about)
            return hello, None
        for _ in range(2):
            text = await self._live(now, key, words, make)
            if text is not None:
                break
        self.said += 1
        return text

    async def close(self):
        await super().close()
        await self.hub.close()
