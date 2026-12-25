// Opened by the code on the computer's page, the address carries the site's password. The browser knows it by now, and under such an
// address it lets a page ask for nothing: once more, at the address itself. What connects this browser (after the #) stays.
{
  const u = new URL(document.URL)
  if (u.username || u.password) location.replace(u.origin + u.pathname + u.search + u.hash)
}
