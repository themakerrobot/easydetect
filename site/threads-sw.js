// Apache-2.0
/* Lets the pages that run models use more than one CPU core. A browser gives a page
   threads only when it is served with these two headers, which GitHub Pages does not
   send: they are added here. Nothing is cached, and no other request is touched. */
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));
self.addEventListener("fetch", (e) => {
  if (e.request.mode !== "navigate" || !/\/(try|inspect)(\.html)?$/.test(new URL(e.request.url).pathname)) return;
  e.respondWith(fetch(e.request).then((r) => {
    if (r.type !== "basic" || r.redirected) return r;
    const h = new Headers(r.headers); h.set("Cross-Origin-Opener-Policy", "same-origin"); h.set("Cross-Origin-Embedder-Policy", "credentialless");
    return new Response(r.body, { status: r.status, statusText: r.statusText, headers: h });
  }));
});
