// Apache-2.0
/* Defects from good products only, in the browser: the same as easydetect's
   Inspector (easydetect/inspector.py). Two networks (DINOv2 and a ResNet-18) say
   what each 14 x 14 patch looks like, the good pictures' patches are kept, and a
   new patch unlike all of them is odd. Pictures never leave the page. */
import { runtime, fetchModel, ASSETS } from "./engine.js";
import { read, write } from "./npz.js";

export const NETWORK = `${ASSETS}/inspector/patches.onnx`;
const PATCH = 14, DIM = 384, FOLDS = 5, BANK = 8000, ODDEST = .003, UNDER = .95, UNDER_FEW = .9, ROOM = .85;
/* few good pictures, or all alike (a webcam's): each is also seen moved, turned and
   relit a little, until there are about 48 (24 without a GPU, which is slow here). As easydetect/inspector.py */
const SHIFT = .08, TURN = 10, ZOOM = .05, LIGHT = .12;
/* chance that is the same every time, so the same pictures are learnt the same way */
let seed = 0;
function chance() { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }
export const sameChance = () => { seed = 0; };
/** A picture as if the product in ``area`` (shares of it) lay a little elsewhere
    under slightly other light: moved by a share of the area, not of the picture. */
export function moved(src, [x1, y1, x2, y2] = [0, 0, 1, 1]) {
  const w = src.width, h = src.height, u = () => chance() * 2 - 1, c = document.createElement("canvas"); c.width = w; c.height = h;
  const g = c.getContext("2d"), z = 1 + u() * ZOOM, light = u() * LIGHT;
  const cx = (x1 + x2) / 2 * w, cy = (y1 + y2) / 2 * h; g.translate(cx + u() * SHIFT * (x2 - x1) * w, cy + u() * SHIFT * (y2 - y1) * h); g.rotate(u() * TURN * Math.PI / 180); g.scale(z, z); g.translate(-cx, -cy);
  for (const i of [-1, 0, 1]) for (const j of [-1, 0, 1]) {          // the edges mirrored, not black
    g.save(); g.translate(i ? (i > 0 ? 2 * w : 0) : 0, j ? (j > 0 ? 2 * h : 0) : 0); g.scale(i ? -1 : 1, j ? -1 : 1); g.drawImage(src, 0, 0); g.restore();
  }
  // lighter or darker by drawing over it: Safari has no canvas filters
  g.setTransform(1, 0, 0, 1, 0, 0); g.globalAlpha = Math.abs(light);
  if (light > 0) { g.globalCompositeOperation = "lighter"; g.drawImage(c, 0, 0); } else g.fillRect(0, 0, w, h);
  return c;
}

/* 24 x 24 pixels with the light evened out: enough to see that something moved */
export function glimpse(src) {
  const s = document.createElement("canvas"); s.width = s.height = 24; const g = s.getContext("2d", { willReadFrequently: true }); g.imageSmoothingQuality = "high"; g.drawImage(src, 0, 0, 24, 24);
  const p = g.getImageData(0, 0, 24, 24).data, v = []; for (let i = 0; i < p.length; i += 4) v.push(p[i], p[i + 1], p[i + 2]);
  const m = v.reduce((x, y) => x + y, 0) / v.length || 1; return v.map((x) => x / m);
}
export const apart = (a, b) => a.reduce((s, v, i) => s + Math.abs(v - b[i]), 0) / a.length;

/** The webcam's answers, evened out (inspector.py's Steady): the looks of the last
    second are averaged while nothing moves, and nothing is judged while it does. */
const LOOKS = 5, WITHIN = 1000, STIR = .02, PATIENCE = 1500;
export class Steady {
  constructor() { this.last = null; this.since = null; this.looks = []; }
  /** Is something moving in ``src``? Not more than a second and a half (a camera held by hand). */
  moving(src) {
    const seen = glimpse(src), now = performance.now(), moved = this.last && apart(seen, this.last) > STIR; this.last = seen;
    if (!moved) { this.since = null; return false; }
    this.looks = []; this.since ??= now; return now - this.since < PATIENCE;
  }
  even(r) {
    const now = performance.now(), fresh = this.looks.filter((x) => now - x.at < WITHIN); this.looks = [...fresh.slice(1 - LOOKS), { at: now, heat: r.heat }];
    const heat = r.heat.map((_, i) => this.looks.reduce((s, x) => s + x.heat[i], 0) / this.looks.length), s = score(heat);
    return { ...r, heat, score: s, ok: s <= 1 };
  }
}

/* the closest of a memory's columns to each row of q, as two small ONNX files:
   the most alike (MatMul, ReduceMax), and the nearest in a straight line */
const ALIKE = "CAg6hwEKEQoBcQoBbRIBcyIGTWF0TXVsCi8KAXMSAXkiCVJlZHVjZU1heCoLCgRheGVzQAGgAQcqDwoIa2VlcGRpbXMYAKABAhIBY1oVCgFxEhAKDggBEgoKAxIBbgoDCIADWhUKAW0SEAoOCAESCgoDCIADCgMSAWtiEAoBeRILCgkIARIFCgMSAW5CBAoAEA0=";
const NEAREST = "CAg6vwEKEQoBcQoBbRIBcyIGTWF0TXVsCg4KAXMKAXMSAWQiA0FkZAoPCgJtMgoBZBIBZSIDU3ViCi8KAWUSAXkiCVJlZHVjZU1pbioLCgRheGVzQAGgAQcqDwoIa2VlcGRpbXMYAKABAhIBbFoVCgFxEhAKDggBEgoKAxIBbgoDCIADWhUKAW0SEAoOCAESCgoDCIADCgMSAWtaFQoCbTISDwoNCAESCQoCCAEKAxIBa2IQCgF5EgsKCQgBEgUKAxIBbkIECgAQDQ==";

export class Inspector {
  /** The network, fetched once (44 MB) and kept in the browser's cache. */
  static async load(onProgress, want = "auto") {
    const { ort, gpu } = await runtime(want);
    const bytes = await fetchModel(NETWORK, onProgress);
    const me = new Inspector(); me.ort = ort; me.gpu = gpu;
    const open = async (b) => {
      for (const ep of gpu ? ["webgpu", "wasm"] : ["wasm"]) {
        try { return await ort.InferenceSession.create(b, { executionProviders: [ep], graphOptimizationLevel: "all" }); }
        catch (e) { if (ep === "wasm") throw e; }
      }
    };
    me.net = await open(bytes);
    const small = (s) => open(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)));
    me.alike = await small(ALIKE); me.nearest = await small(NEAREST);
    me.side = gpu ? 448 : await me.sideFor(); me.views = gpu ? 48 : 24;
    return me;
  }

  /** The size a CPU looks at in about a second: with a few cores (threads.js), 448 px. */
  async sideFor() {
    if (!self.crossOriginIsolated) return 280;
    let took = Infinity; const x = new this.ort.Tensor("float32", new Float32Array(3 * 280 * 280), [1, 3, 280, 280]);
    for (let i = 0; i < 3; i++) { const at = performance.now(); await this.net.run({ images: x }); took = Math.min(took, performance.now() - at); }
    return took < 380 ? 448 : took < 700 ? 336 : 280;
  }

  /** How many moved copies of each of ``n`` pictures to learn from besides. */
  copiesFor(n) { return Math.max(Math.round(this.views / n) - 1, 0); }

  /** The shape pictures like ``src`` are seen at: their own, with ``side``'s pixels. */
  shapeFor(src) {
    const w = src.videoWidth || src.naturalWidth || src.width, h = src.videoHeight || src.naturalHeight || src.height;
    const s = Math.sqrt(Math.min(Math.max(w / h, 1 / 3), 3)), fit = (v) => Math.max(Math.round(this.side * v / PATCH), 5);
    this.cols = fit(s); this.rows = fit(1 / s);
  }

  /** What each patch of a picture looks like, 384 numbers from each network. */
  async patches(src) {
    const W = this.cols * PATCH, H = this.rows * PATCH, c = this.pad ??= document.createElement("canvas"); c.width = W; c.height = H;
    const g = c.getContext("2d", { willReadFrequently: true }); g.imageSmoothingQuality = "high"; g.drawImage(src, 0, 0, W, H);
    const px = g.getImageData(0, 0, W, H).data, n = W * H, x = new Float32Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) { x[i] = px[j] / 255; x[n + i] = px[j + 1] / 255; x[2 * n + i] = px[j + 2] / 255; }
    const out = await this.net.run({ images: new this.ort.Tensor("float32", x, [1, 3, H, W]) });
    return [Float32Array.from(out.what.data), Float32Array.from(out.texture.data)];
  }

  /** How far each patch is from the closest one remembered; k: which network. */
  async distance(patches, bank, k) {
    const { Tensor } = this.ort, q = new Tensor("float32", patches, [patches.length / DIM, DIM]), m = new Tensor("float32", bank.turned, [DIM, bank.square.length]);
    if (k === 0) { const { y } = await this.alike.run({ q, m }); return Float32Array.from(y.data, (v) => 1 - v); }
    const { y } = await this.nearest.run({ q, m, m2: new Tensor("float32", bank.square, [1, bank.square.length]) });
    return Float32Array.from(y.data, (v, i) => { let s = 0; for (let j = i * DIM; j < (i + 1) * DIM; j++) s += patches[j] ** 2; return Math.sqrt(Math.max(v + s, 0)); });
  }

  /** Learn from the patches of good pictures; the limit is what they differ by. */
  async learn(all, given, onProgress = () => {}) {     // view i is of picture i % given
    const each = all[0][0].length / DIM, keep = Math.min(each, Math.floor(BANK / all.length)), folds = Math.min(FOLDS, given), fold = (i) => i % given % folds;
    const picks = all.map(() => {                      // as many patches from every picture
      const order = Array.from({ length: each }, (_, i) => i);
      for (let i = 0; i < keep; i++) { const j = i + Math.floor(chance() * (each - i)); [order[i], order[j]] = [order[j], order[i]]; }
      return order.slice(0, keep);
    });
    const kept = [0, 1].map((k) => all.map((p, a) => picks[a].map((i) => p[k].subarray(i * DIM, (i + 1) * DIM))));
    const apart = [[], []]; let done = 0;              // each good picture against the others
    for (let f = 0; f < folds; f++) for (const k of [0, 1]) {
      const others = remember(kept[k].filter((_, i) => fold(i) !== f).flat());
      for (let i = 0; i < all.length; i++) if (fold(i) === f) { apart[k][i] = await this.distance(all[i][k], others, k); onProgress(++done, 2 * all.length); }
    }
    this.norms = apart.map((d) => spread(d.flatMap((v) => Array.from(v))));
    // few pictures: most of the pictures themselves, with room for one moved a little (as inspector.py)
    const seen = all.map((_, i) => score(this.odd([apart[0][i], apart[1][i]])));
    this.limit = Math.max(all.length > given ? Math.max(quantile(seen.slice(0, given), UNDER_FEW), quantile(seen, ROOM)) : quantile(seen, UNDER), 1e-6);
    this.banks = kept.map((v) => remember(v.flat())); this.pictures = given; this.scores = seen;
  }

  /** What it learnt as a file, the same as Python's Inspector.save; ``strict`` over 1 is stricter. */
  file(area, strict = 1) {
    const rows = ({ turned, square: { length: k } }) => { const out = new Float32Array(turned.length); for (let i = 0; i < DIM; i++) for (let j = 0; j < k; j++) out[j * DIM + i] = turned[i * k + j]; return out; };
    const info = { kind: "inspect", imgsz: this.side, shape: [this.rows * PATCH, this.cols * PATCH], limit: this.limit / strict, norms: this.norms, good: this.scores.map((v) => Math.round(v * 1000) / 1000).sort((a, b) => a - b),
      area: area && area.some((v, i) => v !== (i > 1 ? 1 : 0)) ? area : null, pictures: this.pictures, copies: Math.round(this.scores.length / this.pictures) - 1, network: "inspector/patches" };
    return write({ info, what: rows(this.banks[0]), texture: rows(this.banks[1]) });
  }
  /** Take up a file that file() or Python wrote; answers its ``{area, pictures}``. */
  async open(file) {
    const { info, what, texture } = await read(file), split = (a) => Array.from({ length: a.length / DIM }, (_, i) => a.subarray(i * DIM, (i + 1) * DIM));
    [this.rows, this.cols] = info.shape.map((v) => v / PATCH); this.limit = info.limit; this.norms = info.norms; this.pictures = info.pictures; this.scores = info.good;
    this.banks = [what, texture].map((a) => remember(split(a))); return { area: info.area, pictures: info.pictures };
  }
  odd([a, b]) { const [[ma, sa], [mb, sb]] = this.norms; return a.map((v, i) => (v - ma) / sa + (b[i] - mb) / sb); }

  /** ``{ok, score, heat, cols, rows}`` of a picture: heat has a number a patch, over 1 is odd. */
  async check(src) {
    const p = await this.patches(src), d = [await this.distance(p[0], this.banks[0], 0), await this.distance(p[1], this.banks[1], 1)];
    const heat = this.odd(d).map((v) => Math.max(v / this.limit, 0)), s = score(heat);
    return { ok: s <= 1, score: s, heat, cols: this.cols, rows: this.rows };
  }
}

function quantile(v, q) { const s = v.slice().sort((a, b) => a - b), at = q * (s.length - 1), lo = Math.floor(at), hi = Math.min(lo + 1, s.length - 1); return s[lo] + (at - lo) * (s[hi] - s[lo]); }
/* the mean of the oddest patches */
function score(heat) { const k = Math.max(1, Math.round(heat.length * ODDEST)); return heat.slice().sort().slice(-k).reduce((a, b) => a + b, 0) / k; }
function spread(v) { let m = 0; for (const x of v) m += x; m /= v.length; let s = 0; for (const x of v) s += (x - m) ** 2; return [m, Math.max(Math.sqrt(s / v.length), 1e-6)]; }
function remember(rows) {                              // k vectors -> 384 x k, and their squared lengths
  const k = rows.length, turned = new Float32Array(DIM * k), square = new Float32Array(k);
  rows.forEach((r, j) => { let s = 0; for (let i = 0; i < DIM; i++) { turned[i * k + j] = r[i]; s += r[i] ** 2; } square[j] = s; });
  return { turned, square };
}

/** The picture with its odd parts tinted and boxed, onto ``c``; ``area`` is the part
    of it that was looked at (shares), the rest is dimmed. */
export function drawInspection(c, src, { heat, cols, rows, ok }, [ax, ay, bx, by] = [0, 0, 1, 1]) {
  const w = src.videoWidth || src.naturalWidth || src.width, h = src.videoHeight || src.naturalHeight || src.height;
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const g = c.getContext("2d"); g.drawImage(src, 0, 0, w, h);
  const small = document.createElement("canvas"); small.width = cols; small.height = rows;
  const sg = small.getContext("2d"), px = sg.createImageData(cols, rows);
  heat.forEach((v, i) => px.data.set([235, 40, 40, Math.round(Math.min(Math.max((v - .7) / .6, 0), 1) * 150)], i * 4));
  sg.putImageData(px, 0, 0); const X = ax * w, Y = ay * h, W = (bx - ax) * w, H = (by - ay) * h;
  g.imageSmoothingEnabled = true; g.drawImage(small, X, Y, W, H);
  if (W < w || H < h) { g.fillStyle = "rgba(5,17,24,.62)"; g.beginPath(); g.rect(0, 0, w, h); g.rect(X, Y, W, H); g.fill("evenodd"); g.strokeStyle = ok ? "#3DDB86" : "rgb(235,40,40)"; g.lineWidth = Math.max(3, w / 220); g.strokeRect(X, Y, W, H); }
  if (ok) return;
  g.strokeStyle = "rgb(235,40,40)"; g.lineWidth = Math.max(2, w / 260);
  for (const [x1, y1, x2, y2] of spots(heat, cols, rows)) g.strokeRect(X + x1 / cols * W, Y + y1 / rows * H, (x2 - x1) / cols * W, (y2 - y1) / rows * H);
}

const ALONE = 1.5;
/** Boxes, in patches, around the touching patches over the limit. */
function spots(heat, cols, rows) {
  const n = cols * rows, seen = new Uint8Array(n), out = [];
  for (let s = 0; s < n; s++) {
    if (seen[s] || heat[s] <= 1) continue;
    const todo = [s]; seen[s] = 1; let size = 0, top = 0, x1 = cols, y1 = rows, x2 = 0, y2 = 0;
    while (todo.length) {
      const i = todo.pop(), x = i % cols, y = (i - x) / cols; size++; top = Math.max(top, heat[i]);
      x1 = Math.min(x1, x); y1 = Math.min(y1, y); x2 = Math.max(x2, x + 1); y2 = Math.max(y2, y + 1);
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const a = x + dx, b = y + dy, j = b * cols + a;
        if (a >= 0 && b >= 0 && a < cols && b < rows && !seen[j] && heat[j] > 1) { seen[j] = 1; todo.push(j); }
      }
    }
    out.push([x1, y1, x2, y2, size, top]);
  }
  // beside a defect a few single patches are just over 1: tinted, not boxed
  const first = Math.max(...out.map((o) => o[5])); return out.filter((o) => o[4] > 1 || o[5] >= Math.min(ALONE, first));
}
