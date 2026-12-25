// נועה בדפדפן. The browser finds the owner's computer through /api (closed letters only), and from there on talks with it directly.
const $ = (id) => document.getElementById(id)
const film = $('film'), live = $('live'), call = $('call')
const HOW = '127.0.0.1:47901'

// -- the key this browser was let in with: kept so that no script, ours included, can read it back ------------------------
const te = new TextEncoder(), td = new TextDecoder()
const b64 = (b) => btoa(Array.from(b, (x) => String.fromCharCode(x)).join('')).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '')
const raw = (s) => Uint8Array.from(atob(s.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0))
const hex = (b) => [...new Uint8Array(b)].map((x) => x.toString(16).padStart(2, '0')).join('')

async function seal(secret, room) {
  const mark = te.encode('living-ai kid'), both = new Uint8Array(mark.length + secret.length)
  both.set(mark); both.set(secret, mark.length)
  const base = await crypto.subtle.importKey('raw', secret, 'HKDF', false, ['deriveKey'])
  const key = await crypto.subtle.deriveKey({ name: 'HKDF', hash: 'SHA-256', salt: te.encode(room), info: te.encode('living-ai web 1') },
    base, { name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt'])
  return { room, kid: hex(await crypto.subtle.digest('SHA-256', both)).slice(0, 16), key }
}

const store = (mode, f) => new Promise((ok, no) => {
  const o = indexedDB.open('noa', 1)
  o.onupgradeneeded = () => o.result.createObjectStore('keys')
  o.onerror = () => no(o.error)
  o.onsuccess = () => { const r = f(o.result.transaction('keys', mode).objectStore('keys')); r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error) }
})

class Trouble extends Error {}
const NONET = 'אין חיבור לאתר. בודקים את הרשת במכשיר.'

/** One closed letter to the computer, and its answer. */
async function ask(me, d) {
  const id = hex(crypto.getRandomValues(new Uint8Array(16))), iv = crypto.getRandomValues(new Uint8Array(12))
  const place = (way) => te.encode(`${way}|${me.room}|${id}`)
  const box = await crypto.subtle.encrypt({ name: 'AES-GCM', iv, additionalData: place('ask') }, me.key, te.encode(JSON.stringify({ ...d, at: Date.now() })))
  const c = new Uint8Array(12 + box.byteLength); c.set(iv); c.set(new Uint8Array(box), 12)
  const r = await fetch('/api/ask', { method: 'POST', body: JSON.stringify({ room: me.room, id, body: JSON.stringify({ k: me.kid, c: b64(c) }) }) })
  if (r.status === 404) throw new Trouble('המחשב של נועה לא מוכר באתר הזה.')
  if (!r.ok) throw new Error('site ' + r.status)
  if (!(await r.json()).here) throw new Trouble('המחשב שלכם לא מחובר עכשיו. בודקים שהוא דולק ושנועה פועלת בו.')
  const a = await (await fetch('/api/answer?id=' + id)).json()
  if (!a.body) throw new Trouble('המחשב לא ענה. אם הדפדפן חובר מזמן, כדאי לחבר אותו מחדש.')
  const b = raw(a.body)
  return JSON.parse(td.decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: b.slice(0, 12), additionalData: place('answer') }, me.key, b.slice(12))))
}

// -- state --------------------------------------------------------------------------------------------------------------
let me = null, her = { id: '', film: 0 }, number = 0
let pc = null, line = null, gen = 0, tries = 0, retry = 0, state = 'SLEEPING', status = ''
let voice = null, mic = true, subs = localStorage.getItem('subs') !== '0', before = false, greeted = false
let ear = false, talking = false, mine = '', hers = '', asked = null, frames = 0, was = 0, gap = 0, gaps = 0, beat = 0, still = 0, told = 0, lock = null

const say = (o) => { if (line && line.readyState === 'open') line.send(JSON.stringify(o)) }
let toastEnd = 0
function toast(t) { $('toast').textContent = t; $('toast').hidden = false; clearTimeout(toastEnd); toastEnd = setTimeout(() => { $('toast').hidden = true }, 6000) }

function draw() {
  const on = state !== 'SLEEPING'
  document.body.dataset.mode = on ? 'call' : 'home'
  call.hidden = !on
  const t = hers || mine
  $('words').hidden = !(subs && t && on)
  $('words').textContent = t
  $('words').classList.toggle('mine', !hers)
  const e = $('ear')
  e.textContent = state === 'CONNECTING' || state === 'RECONNECTING' ? status : state === 'THINKING' || state === 'EXECUTING_TOOL' ? 'חושבת'
    : state !== 'LISTENING' ? '' : !mic ? 'המיקרופון כבוי' : talking ? 'שומעת אותך' : ear ? 'אפשר לדבר' : 'נגיעה במסך כדי לדבר'
  e.classList.toggle('open', ear && mic && state === 'LISTENING')
  e.classList.toggle('talking', talking)
  $('mic').setAttribute('aria-pressed', mic)
  $('subs').setAttribute('aria-pressed', subs)
  $('type').setAttribute('aria-pressed', !$('write').hidden)
}

// -- the conversation ----------------------------------------------------------------------------------------------------
async function begin() {
  if (state !== 'SLEEPING') return
  if (!me && !(await home())) return join()
  try {
    voice = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } })
  } catch (e) {
    voice = null
    toast('אין גישה למיקרופון. אפשר לאשר אותה בהגדרות הדפדפן, ובינתיים לכתוב לנועה.')
    $('write').hidden = false
  }
  mic = !!voice; tries = 0; mine = hers = ''; greeted = false
  live.muted = false
  live.play().catch(() => {})                            // within the touch: so that the browser lets her be heard
  navigator.wakeLock?.request('screen').then((l) => { lock = l }, () => {})
  connect()
}

async function connect() {
  const g = ++gen
  state = tries ? 'RECONNECTING' : 'CONNECTING'
  status = tries ? 'מתחברת מחדש' : 'מתחברת'
  frames = was = still = told = 0
  draw()
  const mineStill = () => g === gen
  try {
    const p = pc = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.cloudflare.com:3478' }] })
    const ch = p.createDataChannel('words')
    if (voice) for (const t of voice.getAudioTracks()) p.addTrack(t, voice); else p.addTransceiver('audio', { direction: 'recvonly' })
    p.addTransceiver('video', { direction: 'recvonly' })
    const all = new MediaStream()
    p.ontrack = (e) => { if (!mineStill()) return; all.addTrack(e.track); if (live.srcObject !== all) live.srcObject = all; live.play().catch(() => {}) }
    p.onconnectionstatechange = () => { if (mineStill() && p.connectionState === 'failed') lost('failed') }
    ch.onopen = () => {
      if (!mineStill()) return
      line = ch
      say({ type: 'can', approve: true, show: true })
    }
    ch.onmessage = (e) => { if (mineStill()) event(JSON.parse(e.data)) }
    ch.onclose = () => { if (mineStill()) lost('closed') }
    await p.setLocalDescription(await p.createOffer())
    await new Promise((ok) => {                          // our own address at home is there at once, the one from outside a moment later
      if (p.iceGatheringState === 'complete') return ok()
      p.onicecandidate = (e) => { if (!e.candidate || e.candidate.type === 'srflx') ok() }
      setTimeout(ok, 700)
    })
    const q = { by: 'touch', avatar: her.id }
    if (!tries && number && number === her.film) { q.film = number; q.at = Math.round(film.currentTime * 1000) }
    const a = await ask(me, { t: 'talk', sdp: p.localDescription.sdp, q })
    if (!mineStill()) return p.close()
    if (!a.sdp) throw new Error('no answer')
    await p.setRemoteDescription({ type: 'answer', sdp: a.sdp })
  } catch (e) {
    if (!mineStill()) return
    console.warn('not connected', e)
    if (e instanceof Trouble) { sleep(); toast(e.message) } else if (!navigator.onLine) { sleep(); toast(NONET) } else lost(String(e))
  }
}

function drop() {
  gen++
  clearTimeout(retry)
  const p = pc, l = line
  pc = line = null
  if (l) l.close()
  if (p) p.close()
  document.body.classList.remove('live')
  ear = talking = false
  closeAsk()
  $('work').hidden = true
}

function lost(why) {
  console.warn('lost', why)
  drop()
  if (++tries > 6) { sleep(); return toast('אין חיבור למחשב. אם אתם לא בבית, ייתכן שהרשת חוסמת חיבור ישיר.') }
  state = 'RECONNECTING'; status = tries < 3 ? 'מתחברת מחדש' : 'המחשב לא עונה. מנסה שוב'
  film.play().catch(() => {})
  draw()
  retry = setTimeout(connect, Math.min(10000, 700 * 2 ** (tries - 1)))
}

function sleep() {
  drop()
  voice?.getTracks().forEach((t) => t.stop())
  voice = null
  lock?.release().catch(() => {}); lock = null
  state = 'SLEEPING'; mine = hers = ''
  live.srcObject = null
  $('write').hidden = true
  hideCard()
  if (before) film.currentTime = 0
  film.play().catch(() => {})
  draw()
  $('go').focus({ preventScroll: true })
}

/** Live pictures are here: they take over from the film, which shows the same moment. */
function seen() {
  document.body.classList.add('live')
  before = true; tries = 0
  say({ type: 'seen' })
  setTimeout(() => { if (state !== 'SLEEPING' && document.body.classList.contains('live')) film.pause() }, 600)
}

function picture(now) {
  if (was) { const d = now - was; if (d > gap) gap = d; if (d > 200) gaps++ }
  was = now; still = 0
  if (++frames === 2) seen()
  live.requestVideoFrameCallback(picture)
}
if (live.requestVideoFrameCallback) live.requestVideoFrameCallback(picture)
else live.addEventListener('timeupdate', () => { still = 0; if (++frames === 2) seen() })

function event(m) {
  switch (m.type) {
    case 'state':
      if (m.state === 'SLEEPING') return
      if ((state === 'CONNECTING' || state === 'RECONNECTING') && m.state === 'LISTENING') {
        say({ type: 'mic', on: mic })
        if (!greeted && mic) say({ type: 'greet' })
        greeted = true
      }
      state = m.state
      break
    case 'progress': status = m.text; break
    case 'ear': ear = m.open; if (!ear) talking = false; break
    case 'user_speaking': talking = m.on; if (talking) mine = ''; break
    case 'user_text': mine = m.text; hers = ''; break
    case 'bot_text': hers = m.text; break
    case 'look': say({ type: 'frame', jpeg: null }); break       // no camera in the browser yet
    case 'approve': openAsk(m); break
    case 'approved': if (asked === m.id) closeAsk(); break
    case 'work': $('work').hidden = !m.on; break
    case 'show': showCard(m); return
    case 'picture': showPicture(m); return
    case 'hide': hideCard(); return
    case 'notice': toast(m.text); break
    case 'error': toast(m.message); break
    case 'replaced': sleep(); toast('השיחה עברה למכשיר אחר'); return
  }
  draw()
}

// what the user really gets, for the computer's own log: numbers only
setInterval(async () => {
  if (!line || line.readyState !== 'open') return
  if (++beat % 5) { if (++still > (document.body.classList.contains('live') ? 12 : 45) && !document.hidden) lost('no pictures'); return }   // coming up takes longer
  const o = { type: 'stats', frames: frames - told, gap_ms: gap, gaps, tries }
  gap = gaps = 0; told = frames
  try {
    for (const s of (await pc.getStats()).values())
      if (s.type === 'inbound-rtp' && s.kind === 'video') Object.assign(o, { decoded: s.framesDecoded, dropped: s.framesDropped, freezes: s.freezeCount, frozen_s: s.totalFreezesDuration, v_lost: s.packetsLost })
      else if (s.type === 'inbound-rtp' && s.kind === 'audio') o.a_lost = s.packetsLost
      else if (s.type === 'candidate-pair' && s.nominated && s.currentRoundTripTime !== undefined) o.rtt_ms = s.currentRoundTripTime * 1000
  } catch { /* the connection just ended */ }
  say(o)
}, 1000)

// -- a question that only a touch answers ----------------------------------------------------------------------------------
function openAsk(m) {
  asked = m.id
  $('askTitle').textContent = m.title
  $('askText').textContent = m.text || ''
  if (!$('ask').open) $('ask').showModal()
}
function closeAsk() { asked = null; if ($('ask').open) $('ask').close() }
function answer(ok) { if (asked) say({ type: 'approve', id: asked, ok }); closeAsk() }
$('yes').onclick = () => answer(true)
$('no').onclick = () => answer(false)
$('ask').addEventListener('cancel', (e) => { e.preventDefault(); answer(false) })

// -- what she shows ----------------------------------------------------------------------------------------------------------
let shown = null                                               // the card's number and the pieces of its picture
const el = (tag, text) => { const x = document.createElement(tag); x.textContent = text; return x }
function showCard(m) {
  shown = { id: m.id, parts: [] }
  const rows = m.rows || []
  const put = (id, on) => { $(id).hidden = !on }
  $('cardTitle').textContent = m.title || ''
  $('cardText').textContent = m.text || ''
  $('cardItems').replaceChildren(...(m.items || []).map((t) => el('li', t)))
  $('cardRows').replaceChildren(...rows.map((r, i) => { const t = document.createElement('tr'); t.append(...r.map((c) => el(i || rows.length < 2 ? 'td' : 'th', c))); return t }))
  if (m.link) { $('cardLink').href = m.link.url; $('cardLink').textContent = 'לפתוח את ' + m.link.site }
  $('cardImg').hidden = true; $('cardImg').removeAttribute('src'); $('cardImg').alt = m.title || 'תמונה'
  $('cardFrom').textContent = m.picture ? 'מביאה תמונה' : ''
  $('cardPic').classList.toggle('coming', !!m.picture)
  put('cardTitle', m.title); put('cardText', m.text); put('cardItems', m.items); put('cardTable', rows.length); put('cardLink', m.link); put('cardPic', m.picture)
  put('card', true)
  $('card').scrollTop = 0
  document.body.classList.add('showing')
}
function showPicture(m) {
  if (!shown || shown.id !== m.id) return
  if (!m.of) { $('cardPic').classList.remove('coming'); $('cardFrom').textContent = 'לא נמצאה תמונה'; return }
  shown.parts[m.n] = m.data
  if (shown.parts.filter(Boolean).length < m.of) return
  $('cardImg').src = 'data:image/jpeg;base64,' + shown.parts.join('')
  $('cardImg').hidden = false
  $('cardPic').classList.remove('coming')
  $('cardFrom').textContent = m.credit || ''
}
function hideCard() { shown = null; $('card').hidden = true; document.body.classList.remove('showing'); if ($('big').open) $('big').close() }
$('cardShut').onclick = hideCard
$('cardBig').onclick = () => { if (!$('cardImg').hidden) { $('bigImg').src = $('cardImg').src; $('bigImg').alt = $('cardImg').alt; $('big').showModal() } }
$('bigShut').onclick = () => $('big').close()
// the card ends where the buttons begin, however many of them there are
new ResizeObserver(() => document.body.style.setProperty('--foot', $('foot').offsetHeight + 'px')).observe($('foot'))

// -- buttons -------------------------------------------------------------------------------------------------------------
$('go').onclick = begin
$('end').onclick = sleep
$('tap').onclick = () => say({ type: state === 'SPEAKING' ? 'interrupt' : 'attend' })
$('halt').onclick = () => say({ type: 'halt' })
$('mic').onclick = () => {
  if (!voice) return toast('אין גישה למיקרופון. מסיימים את השיחה, מאשרים אותה בדפדפן ונכנסים שוב.')
  mic = !mic
  voice.getAudioTracks().forEach((t) => { t.enabled = mic })
  say({ type: 'mic', on: mic }); draw()
}
$('subs').onclick = () => { subs = !subs; localStorage.setItem('subs', subs ? '1' : '0'); draw() }
$('type').onclick = () => { $('write').hidden = !$('write').hidden; draw(); if (!$('write').hidden) $('line').focus() }
$('write').onsubmit = (e) => {
  e.preventDefault()
  const t = $('line').value.trim()
  if (!t || !line) return
  say({ type: 'text', text: t }); mine = t; hers = ''; $('line').value = ''; draw()
}
const join = () => $('join').showModal()
// In a browser on the computer she runs on, nobody copies a link: its own page gives one to this site, and to no other.
async function home() {
  if (/Android|iPhone|iPad/.test(navigator.userAgent) || !location.protocol.startsWith('https')) return false
  const stop = new AbortController(), t = setTimeout(() => stop.abort(), 20000)         // the browser may first ask whether this site may reach the computer
  try {
    $('go').disabled = true
    const r = await fetch(`http://${HOW}/link`, { signal: stop.signal, cache: 'no-store' })
    if (r.ok) await open('#' + (await r.json()).link)
  } catch (e) {
    console.info('not the computer she runs on', e.message)
  }
  clearTimeout(t)
  $('go').disabled = false
  return !!me
}
$('paste').onsubmit = async (e) => {
  e.preventDefault()
  const h = $('link').value.trim().match(/#[0-9a-f]{32}\.[\w-]{20,}$/)
  if (!h) return toast('זה לא קישור חיבור. מעתיקים אותו מהדף שבמחשב.')
  $('link').value = ''
  $('join').close()
  await open(h[0])
}
$('how').onclick = join
$('joinClose').onclick = () => $('join').close()
$('forget').onclick = async () => { await store('readwrite', (s) => s.delete('me')); location.reload() }
addEventListener('pagehide', () => { if (state !== 'SLEEPING') sleep() })
document.addEventListener('visibilitychange', () => {
  if (document.hidden) return
  if (state === 'SLEEPING') film.play().catch(() => {})
  else navigator.wakeLock?.request('screen').then((l) => { lock = l }, () => {})
})

// -- what she works with: chosen here, done by the computer. Keys are typed only there -------------------------------------
const PARTS = {
  brain: ['מי חושב ועונה', { own: ['הבוט ב-Agent Hub', 'עם כל המחברים, הזיכרון והפעולות שלו.'],
    gemini: ['Gemini', 'שיחה בלבד: בלי המחברים, הבית והפעולות של הבוט. מה שאומרים לה, ותמונה כשמבקשים ממנה להסתכל, נשלחים לגוגל. מתחיל בשיחה הבאה.'] }],
  voice: ['הקול שלה', { own: ['הקול שבמחשב', 'בלי עלות, ושום דבר לא יוצא מהמחשב.'], eleven: ['ElevenLabs', 'מה שהיא אומרת נשלח ל-ElevenLabs, ומחויב בחשבון שלכם שם.'],
    gemini: ['Gemini', 'מה שהיא אומרת נשלח לגוגל, ומחויב בחשבון שלכם שם.'] }],
  ear: ['השמיעה שלה', { own: ['השמיעה שבמחשב', 'בלי עלות, והקול שלכם לא יוצא מהמחשב.'], eleven: ['ElevenLabs', 'ההקלטה של כל משפט נשלחת ל-ElevenLabs. מוסיף מעט זמן לכל תשובה.'],
    gemini: ['Gemini', 'ההקלטה של כל משפט נשלחת לגוגל. מוסיף מעט זמן לכל תשובה.'] }],
}
let set = null, want = null                         // want: {part, who}, a way that was chosen and still has no key
const here = /^(127\.0\.0\.1|localhost)$/.test(location.hostname)
const phone = /Android|iPhone|iPad/.test(navigator.userAgent)
function keyBox(part, w) {
  // On the computer itself the key is typed right here (it goes to the program on it and no further); from anywhere else only there.
  const box = document.createElement('div'), name = set.names[w], where = document.createElement('a'), no = el('button', 'ביטול')
  box.className = 'key'
  box.append(el('h3', `ל-${name} צריך מפתח API משלכם`))
  where.href = set.where[w]; where.target = '_blank'; where.rel = 'noopener noreferrer'; where.textContent = `איפה מקבלים מפתח של ${name}`
  no.type = 'button'; no.className = 'quiet'; no.onclick = () => { want = null; drawSet(); $('setAll').querySelector(`[name=${part}]:checked`)?.focus() }
  if (here) {
    const f = document.createElement('form'), l = el('label', `המפתח של ${name}`), i = document.createElement('input'), go = el('button', 'בדיקה ושמירה'),
      say = el('p', 'המפתח נבדק, נשמר מוצפן במחשב הזה ולא מוצג שוב. השימוש מחויב בחשבון שלכם שם.'), acts = document.createElement('div')
    i.id = 'keyIn'; i.type = 'password'; i.dir = 'ltr'; i.autocomplete = 'off'; i.spellcheck = false; l.htmlFor = 'keyIn'
    go.className = 'go'; acts.className = 'acts'; say.setAttribute('role', 'status'); acts.append(go, no)
    f.onsubmit = async (e) => {
      e.preventDefault()
      const key = i.value.trim()
      if (!key) return i.focus()
      go.disabled = true; say.textContent = 'בודקת את המפתח'
      try {
        const r = await fetch('/api/key', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ who: w, key }) })
        if (!r.ok) throw new Trouble((await r.json().catch(() => ({}))).error || 'המחשב לא קיבל את המפתח.')
        want = null
        return putSet({ use: { [part]: w } }, `[name=${part}][value=${w}]`)
      } catch (e) { say.textContent = e instanceof Trouble ? e.message : 'המחשב לא ענה. לנסות שוב.'; go.disabled = false; i.select() }
    }
    f.append(l, i, say, acts, where); box.append(f)
  } else {
    const b = el('b', set.page.replace('http://', '')), p = el('p', 'מזינים אותו פעם אחת במחשב של נועה, בכתובת '), acts = document.createElement('div')
    b.dir = 'ltr'; p.append(b, '. הוא נבדק, נשמר שם מוצפן, ואז אפשר לבחור כאן.'); acts.className = 'acts'
    if (!phone) { const a = el('a', 'פתיחת דף המפתחות'); a.className = 'go'; a.href = `${set.page}#${w}`; a.target = '_blank'; acts.append(a) }
    acts.append(no); box.append(p, acts, where)
  }
  return box
}
function drawSet() {
  if (want && set.keys[want.w]) want = null
  $('setAll').replaceChildren(...Object.entries(PARTS).map(([part, [title, ways]]) => {
    const f = document.createElement('fieldset'), now = set.use[part]
    f.append(el('legend', title))
    const row = document.createElement('div')
    row.className = 'picks'
    for (const w of set.may[part]) {
      const l = document.createElement('label'), i = document.createElement('input')
      const locked = w !== 'own' && !set.keys[w]
      i.type = 'radio'; i.name = part; i.value = w; i.checked = w === now
      i.onchange = () => { if (!locked) return putSet({ use: { [part]: w } }, `[name=${part}][value=${w}]`); want = { part, w }; drawSet(); ($('keyIn') || $('setAll').querySelector('.key .go'))?.focus() }
      l.append(i, el('span', ways[w][0]))
      if (locked) { l.className = 'locked'; l.lastChild.append(el('small', 'צריך מפתח')) }
      row.append(l)
    }
    f.append(row)
    if (want && want.part === part) f.append(keyBox(part, want.w))
    if (part === 'voice' && now !== 'own') {
      const s = document.createElement('select')
      s.setAttribute('aria-label', 'איזה קול'); s.id = 'whichVoice'
      s.append(...set.voices[now].map(([id, name]) => { const o = el('option', name); o.value = id; o.selected = id === set.voice[now]; return o }))
      s.onchange = () => putSet({ voice: { [now]: s.value } }, '#whichVoice')
      f.append(s)
    }
    f.append(el('p', ways[now][1]))
    return f
  }))
  const k = $('setKeys'), a = document.createElement('a')
  a.href = set.page; a.target = '_blank'; a.textContent = 'דף המפתחות'
  k.replaceChildren('החלפה או מחיקה של מפתחות: ')
  if (here || !phone) k.append(a); else { const b = el('b', set.page.replace('http://', '')); b.dir = 'ltr'; k.append('במחשב של נועה, בכתובת ', b) }
  k.hidden = !Object.values(set.keys).some(Boolean)
}
async function putSet(change, focus) {
  $('setAll').inert = true
  $('setText').textContent = change ? 'שומרת' : 'שואלת את המחשב'
  try {
    const r = await ask(me, change ? { t: 'choices', set: change } : { t: 'choices' })
    if (r.error) throw new Trouble(r.error)
    set = r
    $('setText').textContent = change ? 'נשמר.' : ''
  } catch (e) { $('setText').textContent = e instanceof Trouble ? e.message : NONET }
  $('setAll').inert = false
  if (set) drawSet()
  if (focus) $('setAll').querySelector(focus)?.focus()
}
$('gear').onclick = () => { if (!me) return join(); $('set').showModal(); putSet() }
$('setClose').onclick = () => { want = null; $('set').close() }
addEventListener('focus', async () => {             // back from the page of the keys: what waited for its key is chosen now
  if (!$('set').open || $('setAll').inert || $('keyIn')?.value) return
  const w = want
  await putSet()
  if (w && set?.keys[w.w] && set.use[w.part] !== w.w) putSet({ use: { [w.part]: w.w } }, `[name=${w.part}][value=${w.w}]`)
})

// -- as an app -------------------------------------------------------------------------------------------------------------
const installed = matchMedia('(display-mode: standalone)').matches || navigator.standalone === true
const UA = navigator.userAgent, android = /Android/.test(UA), apple = /iPhone|iPad/.test(UA) || (/Macintosh/.test(UA) && navigator.maxTouchPoints > 1)
let offer = null                                               // the browser's own question, where it lets us ask it
function drawInstall() {
  $('get').hidden = installed
  $('installNow').hidden = !offer
  const app = !!her.apk && !apple                  // the Android app itself: here on a phone, by a code to scan from a computer
  $('android').hidden = $('webTitle').hidden = !app
  $('apkHere').hidden = !android; $('apkFar').hidden = android
  $('apkScan').hidden = !her.qr; $('apkOpen').hidden = !!her.qr
  $('apkQr').hidden = android || !her.qr
  if (app && !android && her.qr) $('apkQr').src = her.qr
  $('apk').textContent = android ? 'הורדת האפליקציה' : 'הורדת הקובץ למחשב'
  $('apk').className = android ? 'go' : 'quiet'
  $('apkV').textContent = her.v ? `גרסה ${her.v}, ${her.mb || 22} מ"ב` : ''
  const steps = offer ? [] : apple ? ['פותחים את האתר ב-Safari ולוחצים על כפתור השיתוף.', 'בוחרים "הוספה למסך הבית".',
    'פותחים את נועה מהמסך הבית, לוחצים "איך מתחברים" ומדביקים שם קישור חיבור מהמחשב. באייפון האפליקציה מתחברת בנפרד מהדפדפן.']
    : android ? ['פותחים את תפריט הדפדפן.', 'בוחרים "התקנת האפליקציה" או "הוספה למסך הבית".']
    : ['פותחים את האתר ב-Chrome או ב-Edge.', 'לוחצים על סמל ההתקנה בסוף שורת הכתובת.']
  $('installText').textContent = offer ? 'נפתחת מהמסך הבית, במסך מלא, בלי להוריד קובץ. החיבור למחשב נשאר.' : 'כך מתקינים מהדפדפן הזה:'
  $('installSteps').hidden = !steps.length
  $('installSteps').replaceChildren(...steps.map((t) => { const l = document.createElement('li'); l.textContent = t; return l }))
}
addEventListener('beforeinstallprompt', (e) => { e.preventDefault(); offer = e; drawInstall() })
addEventListener('appinstalled', () => { offer = null; $('install').close(); $('get').hidden = true; toast('נועה הותקנה. פותחים אותה מהמסך הבית או מרשימת האפליקציות.') })
$('get').onclick = () => { drawInstall(); $('install').showModal() }
$('installClose').onclick = () => $('install').close()
$('installNow').onclick = async () => { const o = offer; offer = null; if (o) await o.prompt(); drawInstall() }
navigator.serviceWorker?.register('/sw.js').catch((e) => console.info('opens only with a network', e.message))
addEventListener('online', () => { if (state === 'SLEEPING') open('') })

// -- opening ----------------------------------------------------------------------------------------------------------------
async function enter(link) {
  const m = /^#([0-9a-f]{32})\.([\w-]{20,})$/.exec(link)
  if (!m) return
  history.replaceState(null, '', location.pathname)            // a key does not stay in the address or the history
  $('where').textContent = 'מחברת את הדפדפן הזה'
  $('go').disabled = true
  try {
    const kind = /Android/.test(navigator.userAgent) ? 'Android' : /iPhone|iPad/.test(navigator.userAgent) ? 'iPhone' : 'מחשב'
    const r = await ask(await seal(raw(m[2]), m[1]), { t: 'pair', name: `דפדפן · ${kind}` })
    const kept = await seal(raw(r.secret), m[1])
    await store('readwrite', (s) => s.put(kept, 'me'))
    navigator.storage?.persist?.()
    toast('הדפדפן חובר. אפשר לדבר עם נועה.')
  } catch (e) {
    console.warn(e)
    toast(e instanceof Trouble && !/לא ענה/.test(e.message) ? e.message : `הקישור הזה כבר לא תקף. קישור חדש יש במחשב, ב-${HOW}`)
  }
  $('go').disabled = false
}

async function open(link = location.hash) {
  her = await (await fetch('/files/her.json')).json().catch(() => her)
  if (her.apk) $('apk').href = her.apk
  await enter(link)
  if (link === '#app') {                             // from the code that a phone scanned: straight to the download
    history.replaceState(null, '', location.pathname)
    if (!installed) { drawInstall(); $('install').showModal() }
  }
  me = await store('readonly', (s) => s.get('me')).catch(() => null) || null
  $('forget').hidden = !me
  $('how').textContent = me ? 'חיבור' : 'איך מתחברים'
  $('where').textContent = ''
  if (!me) return
  try {
    const r = await ask(me, { t: 'warm', avatar: her.id })       // she gets up now, not when she is first spoken to
    number = r.film || 0
    $('where').textContent = 'המחשב מחובר'
  } catch (e) {
    $('where').textContent = e instanceof Trouble ? e.message : NONET
  }
}
draw()
drawInstall()
open()
