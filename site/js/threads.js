// Apache-2.0
/* Without a GPU the models run on the CPU, on one core unless the page is served with
   the headers threads-sw.js adds. It is put in place on the first visit, and the page
   loaded once more, unless something has been started in it by then. */
export async function threads() {
  try {
    if (self.crossOriginIsolated || self !== top || !navigator.serviceWorker || (navigator.hardwareConcurrency || 1) < 2) return;
    if (navigator.gpu && await navigator.gpu.requestAdapter()) return;
    let touched = false; for (const n of ["pointerdown", "keydown", "drop"]) addEventListener(n, () => { touched = true; }, { once: true, capture: true });
    if (sessionStorage.getItem("hub.threads")) return;            // it was tried: this browser has none
    await navigator.serviceWorker.register("threads-sw.js"); await navigator.serviceWorker.ready;
    if (touched) return;
    sessionStorage.setItem("hub.threads", "1"); location.reload();
  } catch { /* one core, then */ }
}
