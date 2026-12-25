"""Tools the language model may call. `Tools` merges several providers and enforces permissions."""
import inspect, re

REMEMBER = re.compile(r"(?<!\w)(?:ת?זכרי|ת?זכור|תשמרי בזיכרון|תשמור בזיכרון)(?: לי| בבקשה|,)* (ש\w.*)")


EYES = re.compile(r"(?<!\w)(?:[בד]?מצלמה|תסתכלי?|הסתכלי?|תראי מה|מה (?:את|אתה) רוא[הי]|(?:את|אתה) רוא[הי] (?:אותי|מה|את)|"
                  r"מה אני (?:מחזיק|מחזיקה|לובש|לובשת|מראה)|מה כתוב (?:פה|כאן)|(?:תקראי?|תזהי?) (?:לי )?(?:את )?(?:מה ש|זה|הטקסט|הדף|השלט)|"
                  r"איך אני נרא[הי]|what do you see|look at)", re.I)


SAVED = re.compile(r"(?<!\w)(?<!לא )(?:רשמתי|שמרתי|נרשם|אזכור|אני זוכרת? את זה)(?!\w)")


def claims_saved(answer):
    return bool(SAVED.search(answer))


def wants_eyes(text):
    return bool(EYES.search(text))


def fact_in(text):
    """'תזכרי שאני אוהב קפה' -> 'אני אוהב קפה'; None when nothing was asked to be remembered."""
    m = REMEMBER.search(text)
    if not m or re.search(r"(?<!\w)(אל|לא|האם|מה)$", text[:m.start()].strip()) or text.strip().endswith("?"):
        return None
    fact = m[1][1:].strip(" .,!")
    return fact if len(fact.split()) > 1 else None


class Tools:
    def __init__(self):
        self.t = {}

    def add(self, name, description, params, fn, sensitive=False):
        self.t[name] = ({"type": "function", "function": {"name": name, "description": description, "parameters": {
            "type": "object", "properties": params, "required": [k for k, v in params.items() if not v.pop("optional", False)]}}}, fn, sensitive)

    def schemas(self):
        return [s for s, _, sens in self.t.values() if not sens]        # sensitive tools need an approval flow first

    async def call(self, name, args):
        if name not in self.t or self.t[name][2]:
            return "הכלי לא קיים או שאין הרשאה להפעיל אותו."
        r = self.t[name][1](**args)
        return await r if inspect.isawaitable(r) else r


def memory_tools(tools, memory, engine):
    def remember(text):
        if engine().private:
            return "שיחה פרטית: לא נשמר."
        memory.remember(engine().user, text)
        return "נשמר."
    tools.add("remember", "Save one lasting fact the user asked to remember or clearly wants kept.",
              {"text": {"type": "string", "description": "The fact, one Hebrew sentence"}}, remember)
    tools.add("recall", "Search what is remembered about the user.",
              {"query": {"type": "string"}},
              lambda query: "\n".join(memory.recall(engine().user, query, 10)) or "לא נמצא דבר.")
