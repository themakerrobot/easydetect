// Apache-2.0
/* The hub's robot: a drawing, not a recording. A crate on a floor, a robot whose
   camera sees it, and the arithmetic of easydetect's Follower (easydetect/robot.py)
   turning the box in the camera's picture into turn, forward and distance. */
const FOV = 60, HEIGHT = .4, STOP = .7, CENTER = .08;        // degrees, metres
const VW = 320, VH = 200;                                    // the camera's picture
const FOCAL = VW / 2 / Math.tan(FOV / 2 * Math.PI / 180);

/** Follower.__call__ for one box: the same numbers as the Python class. */
export function follow(box) {
  if (!box) return { found: false, turn: 0, forward: 0, distance: null };
  const off = ((box[0] + box[2]) / 2 - VW / 2) / (VW / 2), distance = HEIGHT * FOCAL / Math.max(box[3] - box[1], 1);
  const left = 1 - STOP / distance, near = left <= .02;
  const turn = Math.abs(off) <= CENTER ? 0 : Math.sign(off) * Math.min((Math.abs(off) - CENTER) / (1 - CENTER), 1);
  return { found: true, near, turn, distance, forward: near ? 0 : Math.min(left * 2, 1) * Math.max(1 - Math.abs(off), 0) };
}

export function start(canvas, words) {
  const g = canvas.getContext("2d"), still = matchMedia("(prefers-reduced-motion: reduce)");
  let W = 0, H = 0, fw = 0, fh = 0, unit = 1, wide = true, seen = false, held = false, moved = false, last = 0, turns = 0, side = 1;
  const robot = { x: .8, y: 3.2, a: -.5 }, crate = { x: 3.4, y: 1.3 };       // metres; a: heading, clockwise
  const room = { w: 4.6, h: 4.3 }, trail = [];
  const size = () => {
    const r = canvas.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2); wide = r.width > 560;
    W = r.width; H = r.height; fw = wide ? W * .6 : W; fh = wide ? H : H * .58;        // the floor, and beside it the camera
    room.w = wide ? 4.6 : 4.2; unit = fw / room.w; room.h = fh / unit;
    canvas.width = W * d; canvas.height = H * d; g.setTransform(d, 0, 0, d, 0, 0); clamp(crate); clamp(robot);
  };
  const clamp = (p) => { p.x = Math.min(Math.max(p.x, .35), room.w - .35); p.y = Math.min(Math.max(p.y, .35), room.h - .35); };
  const look = () => {                                       // the crate in the camera's picture
    const dx = crate.x - robot.x, dy = crate.y - robot.y, c = Math.cos(robot.a), s = Math.sin(robot.a);
    const ahead = dx * c + dy * s, across = -dx * s + dy * c;
    if (ahead < .15) return null;
    const px = VW / 2 + across / ahead * FOCAL, tall = HEIGHT / ahead * FOCAL;
    const box = [px - tall * .55, VH * .56 - tall / 2, px + tall * .55, VH * .56 + tall / 2];
    return box[2] < 4 || box[0] > VW - 4 ? null : box;
  };
  function step(dt) {
    const box = look(), m = follow(box);
    // out of sight: Follower stands still; this robot's own habit is to look around, the way it went
    if (box) side = box[0] + box[2] < VW ? -1 : 1;
    robot.a += (m.found ? m.turn * 1.9 : side * .9) * dt;
    robot.x += Math.cos(robot.a) * m.forward * 1.0 * dt; robot.y += Math.sin(robot.a) * m.forward * 1.0 * dt; clamp(robot);
    if (m.forward > .05 && (!trail.length || Math.hypot(trail.at(-1)[0] - robot.x, trail.at(-1)[1] - robot.y) > .09)) { trail.push([robot.x, robot.y]); if (trail.length > 60) trail.shift(); }
    if (m.near && !held && !moved && (turns += dt) > 1.6) {     // until someone takes over, the crate moves by itself
      turns = 0; const spots = [[.25, .25], [.8, .75], [.78, .22], [.2, .8], [.5, .3]]; const p = spots[(step.i = ((step.i ?? 0) + 1) % spots.length)]; crate.x = p[0] * room.w; crate.y = p[1] * room.h; clamp(crate);
    }
    return { box, m };
  }
  const round = (x, y, w, h, r) => { g.beginPath(); g.roundRect(x, y, w, h, r); };
  function draw({ box, m }) {
    g.clearRect(0, 0, W, H); g.fillStyle = "#0B1D27"; g.fillRect(0, 0, W, H);
    g.save(); g.beginPath(); g.rect(0, 0, fw, fh); g.clip(); g.fillStyle = "rgba(127,227,255,.14)"; for (let x = .4; x < room.w; x += .4) for (let y = .4; y < room.h; y += .4) g.fillRect(x * unit - 1, y * unit - 1, 2, 2);
    g.fillStyle = "rgba(127,227,255,.45)"; for (const [x, y] of trail) { g.beginPath(); g.arc(x * unit, y * unit, 2.2, 0, 7); g.fill(); }
    g.save(); g.translate(robot.x * unit, robot.y * unit); g.rotate(robot.a);
    g.beginPath(); g.moveTo(.2 * unit, 0); g.arc(0, 0, 2.6 * unit, -FOV / 360 * Math.PI, FOV / 360 * Math.PI); g.closePath(); g.fillStyle = m.found ? "rgba(127,227,255,.16)" : "rgba(255,255,255,.06)"; g.fill();
    g.fillStyle = "#04090C"; for (const s of [-1, 1]) { round(-.17 * unit, (s * .235 - .05) * unit, .34 * unit, .1 * unit, .03 * unit); g.fill(); }
    g.fillStyle = "#F2F8FB"; round(-.25 * unit, -.2 * unit, .5 * unit, .4 * unit, .1 * unit); g.fill();
    g.fillStyle = "#1F5F7A"; round(.06 * unit, -.12 * unit, .13 * unit, .24 * unit, .05 * unit); g.fill(); g.fillStyle = "#7FE3FF"; g.beginPath(); g.arc(.145 * unit, 0, .035 * unit, 0, 7); g.fill(); g.restore();
    crateAt(crate.x * unit, crate.y * unit, .34 * unit);
    if (held) { g.strokeStyle = "#7FE3FF"; g.lineWidth = 2; g.beginPath(); g.arc(crate.x * unit, crate.y * unit, .34 * unit, 0, 7); g.stroke(); }
    g.restore();
    // what the camera sees
    const k = wide ? (W - fw - 28) / VW : Math.min((W - 28) / VW, (H - fh - 14) / VH), x0 = wide ? fw + 14 : (W - VW * k) / 2, y0 = wide ? (H - VH * k) / 2 : fh;
    g.save(); round(x0, y0, VW * k, VH * k, 12); g.clip(); g.translate(x0, y0); g.scale(k, k);
    g.fillStyle = "#D5E2E8"; g.fillRect(0, 0, VW, VH); g.fillStyle = "#A9BCC5"; g.fillRect(0, VH * .56, VW, VH);
    if (box) { const s = box[3] - box[1]; crateAt((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, s); g.strokeStyle = m.near ? "#1E7A46" : "#D9480F"; g.lineWidth = 3.5; g.strokeRect(box[0], box[1], box[2] - box[0], s); }
    g.restore(); g.strokeStyle = "rgba(255,255,255,.5)"; g.lineWidth = 1; round(x0, y0, VW * k, VH * k, 12); g.stroke();
    words(m);
  }
  function crateAt(x, y, s) {
    g.fillStyle = "#E8912D"; round(x - s / 2, y - s / 2, s, s, s * .08); g.fill(); g.strokeStyle = "#8A4B0B"; g.lineWidth = Math.max(1.5, s * .06);
    g.stroke(); g.beginPath(); g.moveTo(x - s / 2, y - s * .17); g.lineTo(x + s / 2, y - s * .17); g.moveTo(x - s / 2, y + s * .17); g.lineTo(x + s / 2, y + s * .17); g.stroke();
  }
  const at = (e) => { const r = canvas.getBoundingClientRect(); return [(e.clientX - r.left) / unit, (e.clientY - r.top) / unit]; };
  const place = (x, y) => { crate.x = x; crate.y = y; clamp(crate); moved = true; };
  canvas.addEventListener("pointerdown", (e) => { const [x, y] = at(e); if (e.pointerType === "touch" && Math.hypot(x - crate.x, y - crate.y) > .5) return; held = true; canvas.setPointerCapture(e.pointerId); place(x, y); });
  canvas.addEventListener("pointermove", (e) => { if (held) place(...at(e)); });
  for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, () => { held = false; });
  canvas.addEventListener("touchstart", (e) => { const [x, y] = at(e.touches[0]); if (Math.hypot(x - crate.x, y - crate.y) <= .5) e.preventDefault(); }, { passive: false });
  canvas.addEventListener("keydown", (e) => { const d = { ArrowLeft: [-.2, 0], ArrowRight: [.2, 0], ArrowUp: [0, -.2], ArrowDown: [0, .2] }[e.key]; if (d) { e.preventDefault(); place(crate.x + d[0], crate.y + d[1]); if (still.matches) draw(step(0)); } });
  const run = (now) => { if (!seen) return; draw(step(Math.min((now - last) / 1000, .05))); last = now; requestAnimationFrame(run); };
  new IntersectionObserver(([e]) => { const was = seen; seen = e.isIntersecting; if (seen && !was) { last = performance.now(); requestAnimationFrame(run); } }).observe(canvas);
  new ResizeObserver(size).observe(canvas); size();
}
