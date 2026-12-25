"""Connections that this PC starts, for a PC whose firewall drops incoming ones.

The app listens on PHONE_PORT while it is open. The PC keeps a few idle connections to it; when the app uses one,
its bytes go to our own TLS port. TLS, the pinned certificate and the token stay between the app and that port,
so this carries nothing readable and gives no extra rights. Only the home network (a physical adapter) is dialled.
"""
import asyncio, ipaddress, json, logging, os, re, time

log = logging.getLogger("dial")
PHONE_PORT, SPARE, IDLE = 47902, 2, 20


async def home():
    """[(our address, network)] of the connected physical adapters: never a VPN."""
    p = await asyncio.create_subprocess_exec(
        "powershell", "-NoProfile", "-Command",
        "Get-NetAdapter -Physical | ? Status -eq Up | Get-NetIPAddress -AddressFamily IPv4 | % { \"$($_.IPAddress)/$($_.PrefixLength)\" }",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, creationflags=0x08000000)
    out = (await p.communicate())[0].decode(errors="replace")
    nets = [ipaddress.ip_interface(x) for x in re.findall(r"[\d.]+/\d+", out)]
    return [(str(i.ip), i.network) for i in nets if i.is_private and not i.is_link_local]


class Dialer:
    def __init__(self, port, wanted, pairing, path="data/phones.json"):
        self.port, self.wanted, self.pairing, self.path = port, wanted, pairing, path
        self.phones = json.load(open(path)) if os.path.exists(path) else []
        self.extra = [x for x in os.environ.get("LIVING_AI_PHONE", "").split(",") if x]     # tests: an emulator
        self.nets, self.idle, self.keep, self.up, self.tasks = [], {}, {}, {}, set()

    def _task(self, c):
        t = asyncio.create_task(c)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)
        return t

    def _from(self, host):
        return next((me for me, n in self.nets if ipaddress.ip_address(host) in n), None)

    async def open(self, host, timeout):
        me = self._from(host)
        if not me and host not in self.extra:
            raise OSError("not on the home network")
        return await asyncio.wait_for(asyncio.open_connection(host, PHONE_PORT, local_addr=(me, 0) if me else None), timeout)

    async def run(self):
        looked = nets = 0
        try:
            while True:
                if self.wanted() or self.pairing():
                    if time.time() - nets > (60 if not any(self.up.values()) else 600):
                        self.nets, nets = await home(), time.time()
                    for h in {*self.phones, *self.extra}:
                        if h not in self.keep or self.keep[h].done():
                            self.keep[h] = self._task(self.hold(h))
                    up = any(self.up.values())
                    if time.time() - looked > (20 if up else 5) if self.pairing() else not up and time.time() - looked > 300:
                        await self.look()
                        looked = time.time()
                await asyncio.sleep(1)
        finally:
            for t in list(self.tasks):
                t.cancel()

    async def look(self):
        """Which devices on the home network have the app open now."""
        gate = asyncio.Semaphore(64)

        async def one(h):
            async with gate:
                try:
                    _, w = await self.open(h, 0.7)
                    w.close()
                    return h
                except (OSError, asyncio.TimeoutError):
                    return None
        hosts = [str(h) for me, n in self.nets if n.prefixlen >= 24 for h in n.hosts() if str(h) != me]
        found = [h for h in await asyncio.gather(*map(one, hosts)) if h]
        if [h for h in found if h not in self.phones]:
            log.info("app found at %s", found)
            self.phones = (found + [h for h in self.phones if h not in found])[:4]
            json.dump(self.phones, open(self.path, "w"))

    async def hold(self, host):
        """Keep SPARE unused connections open to one phone."""
        while host in self.phones or host in self.extra:
            if not (self.wanted() or self.pairing()):
                await asyncio.sleep(2)
                continue
            if self.idle.get(host, 0) >= SPARE:
                await asyncio.sleep(0.1)
                continue
            try:
                r, w = await self.open(host, 3)
            except (OSError, asyncio.TimeoutError):
                self.up[host] = False
                await asyncio.sleep(2)
                continue
            self.idle[host], self.up[host] = self.idle.get(host, 0) + 1, True
            self._task(self.carry(host, r, w))
            await asyncio.sleep(0.05)

    async def carry(self, host, r, w):
        w2, idle, t = None, True, time.time()
        try:
            try:
                first = await asyncio.wait_for(r.read(65536), IDLE)
            except asyncio.TimeoutError:
                return                                  # a fresh one replaces it, so a dead one never waits for long
            if not first:
                if time.time() - t < 1:                 # nobody behind the port (adb forward does this): do not hammer it
                    self.up[host] = False
                    await asyncio.sleep(2)
                return
            self.idle[host] -= 1
            idle = False
            r2, w2 = await asyncio.open_connection("127.0.0.1", self.port)
            w2.write(first)

            async def pump(a, b):
                while d := await a.read(65536):
                    b.write(d)
                    await b.drain()
            ps = [asyncio.ensure_future(pump(r, w2)), asyncio.ensure_future(pump(r2, w))]
            try:
                await asyncio.wait(ps, return_when=asyncio.FIRST_COMPLETED)
                await asyncio.sleep(0.1)                # let the last bytes out
            finally:
                for p in ps:
                    p.cancel()
                await asyncio.gather(*ps, return_exceptions=True)
        except OSError:
            pass
        finally:
            if idle:
                self.idle[host] -= 1
            for x in (w, w2):
                if x:
                    x.close()
