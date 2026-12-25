// Passes closed letters between a browser and its owner's computer, so that the two can connect to each other directly.
// It cannot read them (they are encrypted with a key only those two have), and picture and sound never pass here.
// Every computer has a room of its own, whose name is made of a key only that computer has; nobody is told which rooms there are.
// Cloudflare lets one request ask the database 50 times at most: 14 s of asking every .4 s stays under it
const HOLD = 14000, STEP = 400, KEEP = 60000, HERE = 75000, SAY = 30000, BIG = 48000, MOST = 12, ROOMS = 300, GONE = 30 * 86400000

const json = (o, status = 200) =>
  new Response(JSON.stringify(o), { status, headers: { 'content-type': 'application/json', 'cache-control': 'no-store' } })
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const hex = (s, n) => typeof s === 'string' && s.length === n && /^[0-9a-f]+$/.test(s)

async function until(find) {
  const end = Date.now() + HOLD
  for (;;) {
    const r = await find()
    if (r || Date.now() > end) return r
    await sleep(STEP)
  }
}

/** The room of the computer that asks: it proves it with the key the room's name is made of. */
async function roomOf(request) {
  const key = request.headers.get('x-room-key') || ''
  if (key.length < 40 || key.length > 100) return null
  const d = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(key)))
  return [...d].map((b) => b.toString(16).padStart(2, '0')).join('').slice(0, 32)
}

/** The computer is here. Written down only now and then; a new one is let in while there is room. */
async function known(db, room) {
  const now = Date.now(), r = await db.prepare('SELECT seen FROM rooms WHERE room = ?').bind(room).first()
  if (r && now - r.seen < SAY) return true
  if (!r) {
    await db.prepare('DELETE FROM rooms WHERE seen < ?').bind(now - GONE).run()
    if ((await db.prepare('SELECT COUNT(*) AS n FROM rooms').first()).n >= ROOMS) return false
  }
  await db.batch([
    db.prepare('INSERT INTO rooms (room, seen) VALUES (?, ?) ON CONFLICT (room) DO UPDATE SET seen = excluded.seen').bind(room, now),
    db.prepare('DELETE FROM mail WHERE at < ?').bind(now - KEEP)
  ])
  return true
}

async function text(request) {
  const t = await request.text()
  return t.length > BIG ? null : JSON.parse(t)
}

async function api(request, env, path, query) {
  const db = env.DB, post = request.method === 'POST'

  if (path === '/api/ask' && post) {
    const m = await text(request)
    if (!m || !hex(m.room, 32) || !hex(m.id, 32) || typeof m.body !== 'string') return json({ error: 'bad' }, 400)
    const pc = await db.prepare('SELECT seen FROM rooms WHERE room = ?').bind(m.room).first()
    if (!pc) return json({ error: 'unknown' }, 404)
    if (Date.now() - pc.seen > HERE) return json({ here: false })
    const { n } = await db.prepare("SELECT COUNT(*) AS n FROM mail WHERE room = ? AND way = 'ask'").bind(m.room).first()
    if (n >= MOST) return json({ error: 'busy' }, 429)
    await db.prepare("INSERT OR IGNORE INTO mail (id, way, room, body, at) VALUES (?, 'ask', ?, ?, ?)").bind(m.id, m.room, m.body, Date.now()).run()
    return json({ here: true })
  }

  if (path === '/api/answer' && !post) {
    const id = query.get('id')
    if (!hex(id, 32)) return json({ error: 'bad' }, 400)
    const r = await until(() => db.prepare("SELECT body FROM mail WHERE id = ? AND way = 'answer'").bind(id).first())
    if (!r) return json({ body: null })
    await db.prepare('DELETE FROM mail WHERE id = ?').bind(id).run()
    return json({ body: r.body })
  }

  if (path === '/api/pc/wait' || path === '/api/pc/answer') {
    const room = await roomOf(request)
    if (!room || !(await known(db, room))) return json({ error: 'no room' }, 403)
    if (post) {
      const m = await text(request)
      if (!m || !hex(m.id, 32) || typeof m.body !== 'string') return json({ error: 'bad' }, 400)
      await db.prepare("INSERT OR REPLACE INTO mail (id, way, room, body, at) VALUES (?, 'answer', ?, ?, ?)").bind(m.id, room, m.body, Date.now()).run()
      return json({})
    }
    const asks = await until(async () => {
      const { results } = await db.prepare("SELECT id, body FROM mail WHERE room = ? AND way = 'ask' ORDER BY at").bind(room).all()
      return results.length ? results : null
    })
    if (asks) await db.batch(asks.map((a) => db.prepare("DELETE FROM mail WHERE id = ? AND way = 'ask'").bind(a.id)))
    return json({ asks: asks || [] })
  }
  return json({ error: 'not found' }, 404)
}

export default {
  async fetch(request, env) {
    const u = new URL(request.url)
    if (!u.pathname.startsWith('/api/')) return new Response('לא נמצא', { status: 404, headers: { 'content-type': 'text/plain; charset=utf-8' } })
    try {
      return await api(request, env, u.pathname, u.searchParams)
    } catch (e) {
      console.log('failed', u.pathname, String(e))
      return json({ error: 'failed' }, 500)
    }
  }
}
