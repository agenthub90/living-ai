// Lets the installed app open without a network. Always the site's newest files first; what is kept here is only for when it does not answer.
// Never touched: /api (the letters), the film (asked for in parts) and the Android file.
const KEEP = 'noa'
const SHELL = ['/', '/files/app.js', '/files/style.css', '/files/her.json', '/files/frank-he.woff2', '/files/frank-la.woff2', '/files/assistant-he.woff2',
  '/files/assistant-la.woff2', '/images/noa.jpg', '/images/room.jpg', '/images/icon-192.png', '/favicon.svg', '/manifest.webmanifest']

self.addEventListener('install', (e) => {
  self.skipWaiting()
  e.waitUntil(caches.open(KEEP).then((c) => Promise.allSettled(SHELL.map((f) => c.add(new Request(f, { cache: 'reload' }))))))
})
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()))

async function answer(request) {
  const cache = await caches.open(KEEP), url = new URL(request.url)
  const name = request.mode === 'navigate' ? '/' : url.pathname
  const net = fetch(request).then((r) => {
    if (r.ok && r.status === 200 && !r.redirected) cache.put(name, r.clone())
    return r
  })
  const slow = new Promise((ok) => setTimeout(ok, 4000)).then(() => cache.match(name)).then((r) => r || net)
  try {
    return await Promise.race([net, slow])
  } catch (e) {
    const r = await cache.match(name)
    if (r) return r
    throw e
  }
}

self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url)
  if (e.request.method !== 'GET' || u.origin !== location.origin || e.request.headers.has('range')) return
  if (e.request.mode === 'navigate' ? u.pathname === '/' : SHELL.includes(u.pathname)) e.respondWith(answer(e.request))
})
