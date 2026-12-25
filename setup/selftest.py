"""Whether she really lives on this computer: a client as the phone is one signs in, sees her move, hears her greet and signs out again.
Nothing is said to the bot. The first time she needs a few minutes to get ready.
It also measures how fast she is drawn here (data/measured.json): a piece of 0.96 seconds of picture has to be ready in less than that."""
import asyncio, glob, json, os, re, ssl, sys, time
import aiohttp, numpy as np
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import AudioStreamTrack
sys.path.insert(0, "backend"); sys.stdout.reconfigure(encoding="utf-8")
from living_ai.server import LOCAL_PORT, PORT

x = ssl.create_default_context(); x.check_hostname = False; x.verify_mode = ssl.CERT_NONE         # its certificate is its own; this is the same computer


PIECE, LOG = .96, "logs/avatar.log"                        # a piece of picture lasts that many seconds; the engine that draws her says how long each took it


def drawn(log=LOG):
    """How long the engine now needs for one piece, and in which size of picture (None in the light way): its own last word on it, or None."""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, os.path.getsize(log) - 20000))
            said = re.findall(r"(\d+\.\d+) s a chunk(?:[^\n]*?pictures of (\d+))?", f.read().decode("utf8", "replace"))
        return float(said[-1][0]), int(said[-1][1] or 0) or None
    except (OSError, IndexError):
        return None, None


async def main():
    U, seen, pics, loud = f"127.0.0.1:{PORT}", [], [], []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=x)) as s:
        async with s.get(f"http://127.0.0.1:{LOCAL_PORT}/") as r:
            code = re.search(r">(\d{6})<", await r.text())[1]
        async with s.post(f"https://{U}/pair", json={"code": code, "name": "בדיקת התקנה"}) as r:
            A = {"Authorization": "Bearer " + (await r.json())["token"]}
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            async with s.get(f"https://{U}/avatars", headers=A) as r:
                who = (await r.json())["avatars"][0]
            async with s.ws_connect(f"wss://{U}/ws?by=touch&bot=0&avatar={who['id']}", headers=A) as ws:
                async def drain(t):
                    while True:
                        f = await t.recv()
                        if t.kind == "video":
                            pics.append((time.time(), f.to_ndarray(format="gray")[::16, ::16].astype(int)))
                        elif np.abs(f.to_ndarray()).max() > 600:
                            loud.append(time.time())
                jobs = []
                pc.on("track", lambda t: jobs.append(asyncio.ensure_future(drain(t))))
                pc.addTrack(AudioStreamTrack()); pc.addTransceiver("video", direction="recvonly")
                await pc.setLocalDescription(await pc.createOffer())
                await ws.send_json({"type": "private", "on": True})
                await ws.send_json({"type": "offer", "sdp": pc.localDescription.sdp})
                # Her short first words ("רגע.") are made in a quiet moment of a conversation, and a first real one may have none that is long enough:
                # this one stays until they are there, so that she answers fast from the first question on. She does well without them, so not for ever.
                words = lambda: glob.glob("data/sharp/*.react-*.npz") + glob.glob("data/light/words/*.react-*.npz")
                end, greeted = time.time() + 900, 0
                while time.time() < end and not (greeted and time.time() - greeted > 9 and (words() or time.time() - greeted > 120)):
                    try:
                        w = await ws.receive(timeout=.5)
                    except asyncio.TimeoutError:
                        continue
                    if w.type != aiohttp.WSMsgType.TEXT:            # she closed it: her start failed, and waiting on would take the whole quarter of an hour
                        print("she closed the conversation:", *[m.get("message", "") for m in seen if m["type"] == "error"], flush=True)
                        break
                    m = json.loads(w.data)
                    seen.append(m)
                    if m["type"] == "answer":
                        await pc.setRemoteDescription(RTCSessionDescription(m["sdp"], "answer"))
                    elif m["type"] == "progress":
                        print(m["text"], "" if m.get("done") is None else f"{m['done']:.0%}", flush=True)
                    elif m["type"] == "state" and m["state"] == "LISTENING" and not greeted:
                        greeted = time.time()
                        await ws.send_json({"type": "seen"}); await ws.send_json({"type": "greet"})
                for j in jobs:
                    j.cancel()
        finally:
            await pc.close()
            async with s.delete(f"https://{U}/pair", headers=A):
                pass
    moved = [np.abs(a[1] - b[1]).mean() for a, b in zip(pics, pics[5:])]
    size = pics[-1][1].shape[0] * 16 if pics else 0
    r = {"pictures": len(pics), "size": size, "moves": bool(moved and max(moved) > .5), "voice_s": round(len(loud) * .02, 1),
         "speaks": any(m["type"] == "bot_text" for m in seen), "first_words": bool(words())}
    took, picture = drawn()
    r |= {"piece_s": took, "picture": picture, "keeps_up": None if took is None else took <= PIECE * .875}       # .84: where the engine itself steps down
    with open("data/measured.json", "w", encoding="utf8") as f:
        json.dump(r | {"at": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
    print(json.dumps(r))
    sys.exit(0 if r["pictures"] > 100 and r["moves"] and r["voice_s"] > .5 and r["speaks"] else 1)


asyncio.run(main())
