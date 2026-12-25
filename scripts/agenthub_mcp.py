"""Connects the app to its bot over Agent Hub's own MCP server (Settings -> Connect apps (MCP): on, this computer only, OAuth).
From the project root:
  agenthub_mcp.py --sign-in     asks to be let in; the owner allows it in Agent Hub, for the conversation bot only
  agenthub_mcp.py --join        for a bot made from the template: signs in, keeps which bot was allowed, teaches it (a json line for each step)
  agenthub_mcp.py --look        what the bot is set to (nothing changes)
  agenthub_mcp.py --teach       puts what the bot must know into its instructions, between two marks; the rest of them stays"""
import asyncio, json, os, sys
sys.path.insert(0, "backend"); sys.stdout.reconfigure(encoding="utf-8")
from living_ai.providers.hub import Hub
from living_ai.providers.llm_agenthub import BOT, SETTINGS, settings
from living_ai.providers.llm_hub import standing

BEGIN, END = "<<< Living AI", "Living AI >>>"


def merged(old, new):
    """The bot's instructions with ours in them: in place of the ones from before, or after the owner's."""
    if BEGIN in old and END in old:
        a, rest = old.split(BEGIN, 1)
        return f"{a}{BEGIN}\n{new}\n{END}{rest.split(END, 1)[1]}"
    return f"{old.rstrip()}\n\n{BEGIN}\n{new}\n{END}\n".lstrip()


async def teach(hub, bot):
    b = await hub.call("get_bot", bot=bot)
    os.makedirs("data/backup", exist_ok=True)
    with open("data/backup/bot-instructions.txt", "a", encoding="utf8") as f:
        f.write(b["instructions"] + "\n\n=====\n\n")
    await hub.call("update_bot", bot=bot, instructions=merged(b["instructions"], standing()))
    return await hub.call("get_bot", bot=bot)


def her():
    """What she is called on this computer: the name that asks for the way in."""
    try:
        with open("data/setup.json", encoding="utf-8-sig") as f:
            return json.load(f).get("name") or "נועה"
    except (OSError, ValueError):
        return "נועה"


async def join(hub):
    """The owner chooses in Agent Hub which bot Noa talks through; exactly one."""
    tell = lambda **d: print(json.dumps(d, ensure_ascii=False), flush=True)
    await hub.sign_in(lambda n: tell(step="allow", number=n), name=her())
    bots = await hub.call("list_bots")
    bots = bots if isinstance(bots, list) else bots.get("bots", [])
    if len(bots) != 1:
        tell(step="which", bots=[b["name"] for b in bots][:9], say="choose exactly one bot when allowing, and run again")
        return 1
    with open(SETTINGS, "w", encoding="utf8") as f:
        json.dump(settings() | {"bot": bots[0]["id"], "line": True, "mcp": True, "any": True}, f, ensure_ascii=False)
    await teach(hub, bots[0]["id"])
    tell(step="joined", bot=bots[0]["name"])
    return 0


async def main(what):
    hub, bot = Hub(), settings().get("bot", BOT)
    try:
        if what == "--join":
            return await join(hub)
        if what == "--sign-in":
            await hub.sign_in(lambda n: print("the number in Agent Hub must be:", n, flush=True))
            print("signed in")
        b = await hub.call("get_bot", bot=bot)
        if what == "--teach":
            b = await teach(hub, bot)
        print({k: v for k, v in b.items() if k != "instructions"})
        print(b["instructions"])
    finally:
        await hub.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1])))
