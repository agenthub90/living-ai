"""Puts voice_guard.py in front of the tools of a bot made from the template: the hook in .claude/settings.json of the bot's own folder.
voice_guard_setup.py <the bot's folder>     Whatever else that file holds stays."""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
py = os.path.abspath(here + "/../.venv/Scripts/python.exe").replace("\\", "/")
path = os.path.join(sys.argv[1], ".claude", "settings.json")
d = {}
if os.path.exists(path):
    with open(path, encoding="utf8") as f:
        d = json.load(f)
rows = d.setdefault("hooks", {}).setdefault("PreToolUse", [])
rows[:] = [r for r in rows if "voice_guard" not in json.dumps(r)]
rows.append({"matcher": "*", "hooks": [{"type": "command", "command": f'"{py}" -I -S "{here}/voice_guard.py" || exit 2', "timeout": 90}]})
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w", encoding="utf8") as f:
    json.dump(d, f, indent=2, ensure_ascii=False)
print("the guard stands before", sys.argv[1])
