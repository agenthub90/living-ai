"""Any OpenAI-compatible chat server (llama-server locally; a cloud address works the same way)."""
import base64, json, os
from aiohttp import ClientSession, ClientTimeout


class OpenAICompatLLM:
    def __init__(self, url="http://127.0.0.1:8081/v1", model="local", key_env=None, extra=None, max_tokens=400, key=None):
        self.url, self.model, self.extra, self.max_tokens = url, model, extra or {}, max_tokens
        key = key or key_env and os.environ[key_env]
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.http = None
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    warm = True                                         # reading the fixed part ahead is free; not so at a company

    async def check(self):
        pass

    def _session(self):
        if self.http is None or self.http.closed:
            self.http = ClientSession(headers=self.headers, timeout=ClientTimeout(total=120, sock_connect=3))
        return self.http

    async def stream(self, messages, tools=None, max_tokens=None, said=None):
        body = {"model": self.model, "messages": messages, "stream": True, "max_tokens": max_tokens or self.max_tokens,
                "stream_options": {"include_usage": True}, **self.extra}
        if tools:
            body["tools"] = tools
        calls = {}
        async with self._session().post(self.url + "/chat/completions", json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"LLM {r.status}: {(await r.text())[:200]}")
            async for line in r.content:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                d = json.loads(line[6:])
                for k in self.usage:
                    self.usage[k] += (d.get("usage") or {}).get(k, 0)
                if not d.get("choices"):
                    continue
                delta = d["choices"][0]["delta"]
                if delta.get("content"):
                    yield {"text": delta["content"]}
                for c in delta.get("tool_calls") or []:
                    e = calls.setdefault(c.get("index", len(calls)), {"id": "", "name": "", "arguments": ""})
                    e["id"] = c.get("id") or e["id"]
                    f = c.get("function", {})
                    e["name"] += f.get("name") or ""
                    e["arguments"] += f.get("arguments") or ""
                    if c.get("extra_content"):                  # Gemini wants its own mark back with the answer of the tool
                        e["extra_content"] = c["extra_content"]
        if calls:
            yield {"tool_calls": [calls[i] for i in sorted(calls)]}

    def picture(self, jpeg):
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}

    async def describe(self, jpeg, question):
        msg = [{"role": "user", "content": [self.picture(jpeg), {"type": "text", "text": question}]}]
        return "".join([p["text"] async for p in self.stream(msg) if "text" in p]).strip()

    async def close(self):
        if self.http:
            await self.http.close()
