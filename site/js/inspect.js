// Apache-2.0
/* inspect.html: show it good products (pictures or the webcam), then it says
   good or defect and where. js/inspector.js does the looking. */
import { Inspector, drawInspection, moved } from "./inspector.js";

const $ = (id) => document.getElementById(id);
const T = {
  en: {
    navModels: "Models", navTry: "Try it on the web", navTryS: "Try it", navInspect: "Defect inspection", navInspectS: "Inspect", navUse: "Use in code",
    hello: "Show it good products. It finds the defects.", hello2: "No pictures of defects and no labels. Everything runs in this browser.",
    demo: "See it on a robot sensor", camOn: "Turn on the webcam", camOff: "Stop the webcam",
    s1: "1. Good products", s1Hint: "Five or more, taken from the same place under the same light.", goodPick: "Choose pictures", drop: "Remove", here: "Fill the dashed line with the product", tip: "Drag around the product: only that part is learnt and inspected.", tipSet: "Only inside the frame is learnt and inspected. The product should fill about 80% of it. Drag to move or resize the frame.", whole: "Whole picture", redo: "Change the part looked at", shoot: "Take one", auto: "One every 3 seconds", autoOn: "Next in {0}. Press to stop", shotHint: "Move or turn the product a little between pictures. The space bar takes one too. Then press Learn.",
    s2: "2. Learn what good is", learn: "Learn", learnt: "Learnt {0} good pictures.", few: "{0} more needed.", slow: "Without a GPU this browser looks at 280 px, so small flaws may be missed; Python and the lab look at 448.",
    s3: "3. Inspect", testPick: "Choose pictures", strict: "Strictness",
    privacy: "Pictures are processed in this browser only: nothing is uploaded. The network (50 MB) is downloaded once and stays in the browser.",
    ok: "Good", ng: "Defect", score: "score {0}, over 1 is a defect", loading: "Downloading the network", starting: "Starting", looking: "Looking at the good ones", limit: "Setting the limit",
    codeHead: "The same thing in Python", c1: "# a folder of good pictures", c2: "# webcam",
    camErr: "Could not open the webcam: ", err: "Could not load: ", credit: "Sample pictures: VisA (Zou et al., ECCV 2022), CC BY 4.0. None of the ones inspected were learnt from.",
  },
  ko: {
    navModels: "모델", navTry: "웹에서 해 보기", navTryS: "해 보기", navInspect: "불량 검사", navInspectS: "검사", navUse: "코드로 쓰기",
    hello: "정상 제품만 보여 주면 불량을 찾습니다", hello2: "불량 사진도 라벨도 필요 없습니다. 모두 이 브라우저 안에서 실행됩니다.",
    demo: "로봇 센서로 먼저 보기", camOn: "웹캠 켜기", camOff: "웹캠 끄기",
    s1: "1. 정상 제품", s1Hint: "같은 자리, 같은 조명에서 찍은 사진 5장 이상이 필요합니다.", goodPick: "사진 고르기", drop: "빼기", here: "점선을 채우도록 제품을 놓으십시오", tip: "제품만 들어오도록 끌어서 틀을 정하십시오. 그 부분만 배우고 검사합니다.", tipSet: "틀 안쪽만 배우고 검사합니다. 제품이 틀의 80%쯤을 채워야 잘 찾습니다. 끌면 틀이 바뀝니다.", whole: "전체 보기", redo: "볼 부분 다시 정하기", shoot: "한 장 찍기", auto: "3초마다 한 장씩", autoOn: "{0}초 뒤 촬영, 누르면 멈춤", shotHint: "한 장 찍을 때마다 제품을 조금씩 옮기거나 돌려 주십시오. 스페이스바로도 찍습니다. 다 찍은 뒤 배우기를 누르십시오.",
    s2: "2. 정상 배우기", learn: "배우기", learnt: "정상 사진 {0}장을 배웠습니다.", few: "{0}장이 더 필요합니다.", slow: "이 브라우저는 GPU를 쓰지 못해 280px로 봅니다. 작은 흠집은 놓칠 수 있으며, 파이썬과 lab은 448px로 봅니다.",
    s3: "3. 검사", testPick: "사진 고르기", strict: "엄격함",
    privacy: "사진은 이 브라우저 안에서만 처리되며, 어디에도 업로드되지 않습니다. 모델(50 MB)은 최초 1회 내려받아 브라우저에 저장됩니다.",
    ok: "정상", ng: "불량", score: "점수 {0}, 1을 넘으면 불량", loading: "모델을 받는 중", starting: "준비 중", looking: "정상 제품을 보는 중", limit: "기준을 정하는 중",
    codeHead: "파이썬에서도 똑같이", c1: "# 정상 사진 폴더", c2: "# 웹캠",
    camErr: "웹캠을 열지 못했습니다: ", err: "불러오지 못했습니다: ", credit: "예시 사진: VisA (Zou et al., ECCV 2022), CC BY 4.0. 검사한 사진은 배울 때 쓰지 않았습니다.",
  },
};
let lang = (() => { try { return localStorage.getItem("hub.lang"); } catch { return null; } })()
  || (location.hostname.endsWith(".hf.space") ? "en" : (navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
const t = (k, v) => (T[lang][k] ?? k).replace("{0}", v ?? "");
const S = { area: null, drag: null, good: [], tests: [], at: -1, tool: null, learnt: 0, cam: null, busy: false, last: null };
const LEAST = 5;

let toastTimer;
function toast(s) { const e = $("toast"); e.textContent = s; e.classList.add("on"); clearTimeout(toastTimer); toastTimer = setTimeout(() => e.classList.remove("on"), 3500); }
function progress(name, share) {
  $("prg").hidden = name === null; if (name === null) return;
  $("prgName").textContent = name; $("prgN").textContent = share === undefined ? "" : `${Math.round(share * 100)}%`; $("prgFill").style.width = `${(share ?? 1) * 100}%`;
}
function grab(src, max = 1280) {
  const w = src.videoWidth || src.naturalWidth || src.width, h = src.videoHeight || src.naturalHeight || src.height, k = Math.min(1, max / Math.max(w, h));
  const c = document.createElement("canvas"); c.width = Math.round(w * k); c.height = Math.round(h * k); c.getContext("2d").drawImage(src, 0, 0, c.width, c.height); return c;
}
async function open(source) {
  // fetched, not linked: a Space sends its pictures from another address, whose pixels a page may not read
  if (typeof source === "string") { const r = await fetch(source); if (!r.ok) throw new Error(`HTTP ${r.status}`); source = await r.blob(); }
  const img = new Image(); img.src = URL.createObjectURL(source); await img.decode();
  const c = grab(img); URL.revokeObjectURL(img.src); return c;
}
const small = (c) => { const s = document.createElement("canvas"); s.width = s.height = 96; const k = Math.min(c.width, c.height); s.getContext("2d").drawImage(c, (c.width - k) / 2, (c.height - k) / 2, k, k, 0, 0, 96, 96); return s.toDataURL("image/jpeg", .8); };
/* the part to look at, as shares of the picture: only that is learnt and inspected,
   so a product far away or small in the picture still fills it */
function view(c) {
  if (!S.area) return c;
  const [x1, y1, x2, y2] = S.area, w = c.videoWidth || c.width, h = c.videoHeight || c.height, o = document.createElement("canvas");
  o.width = Math.max(1, Math.round((x2 - x1) * w)); o.height = Math.max(1, Math.round((y2 - y1) * h));
  o.getContext("2d").drawImage(c, x1 * w, y1 * h, o.width, o.height, 0, 0, o.width, o.height); return o;
}
function setArea(a) {
  S.area = a; S.learnt = 0;
  for (const g of S.good) { g.p = null; g.more = null; g.thumb = small(view(g.c)); }
  for (const x of S.tests) { x.r = null; x.thumb = small(view(x.c)); }
}
/* the frame a camera starts with: a square in the middle */
const FRAME = (v) => { const s = Math.min(1, .86 * v.videoHeight / v.videoWidth) / 2; return [.5 - s, .07, .5 + s, .93]; };
function drawArea(a, guide = false) {
  const o = $("out"), g = o.getContext("2d"), [x1, y1, x2, y2] = a, w = o.width, h = o.height;
  g.fillStyle = "rgba(5,17,24,.62)"; g.beginPath(); g.rect(0, 0, w, h); g.rect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h); g.fill("evenodd");
  g.strokeStyle = "#7FE3FF"; g.lineWidth = Math.max(3, w / 220); g.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
  if (!guide) return;                                  // the product should reach about this far
  const px = (x2 - x1) * w * .1, py = (y2 - y1) * h * .1; g.setLineDash([w / 60, w / 90]); g.lineWidth = Math.max(2, w / 400); g.strokeStyle = "rgba(255,255,255,.85)";
  g.strokeRect(x1 * w + px, y1 * h + py, (x2 - x1) * w - 2 * px, (y2 - y1) * h - 2 * py); g.setLineDash([]);
  g.font = `700 ${Math.round(w / 42)}px Pretendard Variable, Pretendard, sans-serif`; g.textAlign = "center"; g.textBaseline = "top"; g.fillStyle = "#fff"; g.shadowColor = "#000"; g.shadowBlur = 8;
  g.fillText(t("here"), (x1 + x2) / 2 * w, y1 * h + py + w / 80); g.shadowBlur = 0; g.textAlign = "start"; g.textBaseline = "alphabetic";
}
const addGood = (c) => S.good.push({ c, thumb: small(view(c)) });

async function tool() {
  if (S.tool) return S.tool;
  S.tool = await Inspector.load((done, total) => progress(t("loading"), total ? done / total : undefined));
  progress(t("starting")); return S.tool;
}
async function learn() {
  if (S.busy || S.good.length < LEAST) return;
  S.busy = true; draw();
  try {
    const it = await tool(), n = S.good.length;
    if (!S.good.some((g) => g.p)) it.shapeFor(view(S.good[0].c));
    const more = it.copiesFor(n), all = n * (1 + more); let k = 0;
    const see = async (c) => { progress(t("looking"), k++ / all); const p = await it.patches(c); await new Promise((r) => setTimeout(r)); return p; };
    for (const g of S.good) {
      g.p ??= await see(view(g.c)); g.more = (g.more || []).slice(0, more);
      while (g.more.length < more) g.more.push(await see(view(moved(g.c, S.area || undefined))));
    }
    await it.learn([0, ...Array(more).keys()].map((_, j) => S.good.map((g) => (j ? g.more[j - 1] : g.p))).flat(), n, (i, m) => progress(t("limit"), i / m));
    S.learnt = n;
    for (const x of S.tests) x.r = null;
  } catch (e) { console.error(e); toast(t("err") + (e.message || e)); }
  progress(null); S.busy = false; draw();
  await lookAll();
}
async function lookAll() {
  if (!S.learnt || S.busy) return;
  S.busy = true;
  for (const [i, x] of S.tests.entries()) if (!x.r) { x.r = await S.tool.check(view(x.c)); if (!S.cam) { S.at = i; } draw(); await new Promise((r) => setTimeout(r)); }
  S.busy = false; draw();
}
/* the strictness turns the scores up or down after the fact */
const strict = () => Number($("strict").value);
const judge = (r) => { const k = strict(); return { ...r, score: r.score * k, ok: r.score * k <= 1, heat: r.heat.map((v) => v * k) }; };

function verdict(r) {
  const v = $("verdict"); v.hidden = !r; if (!r) return;
  v.className = `verdict ${r.ok ? "ok" : "ng"}`; v.children[0].textContent = t(r.ok ? "ok" : "ng"); v.children[1].textContent = t("score", r.score.toFixed(2));
}
function show(src, r) { $("hello").hidden = true; $("out").hidden = false; if (r) drawInspection($("out"), src, r); else { const o = $("out"); o.width = src.width || src.videoWidth; o.height = src.height || src.videoHeight; o.getContext("2d").drawImage(src, 0, 0, o.width, o.height); } verdict(r); }

function draw() {
  $("goodN").textContent = S.good.length || "";
  $("goods").innerHTML = S.good.map((g, i) => `<button type="button" data-g="${i}" title="${t("drop")}" aria-label="${t("drop")}"><img alt="" src="${g.thumb}"></button>`).reverse().join("");
  $("learn").disabled = S.busy || S.good.length < LEAST;
  $("learnt").textContent = S.learnt ? t("learnt", S.learnt) + (S.tool.gpu ? "" : " " + t("slow")) : S.good.length && S.good.length < LEAST ? t("few", LEAST - S.good.length) : "";
  $("test").disabled = !S.learnt; $("testL").classList.toggle("off", !S.learnt);
  $("tests").innerHTML = S.tests.map((x, i) => { const r = x.r && judge(x.r); return `<button type="button" data-i="${i}" class="${r ? (r.ok ? "ok" : "ng") : ""}" aria-pressed="${i === S.at}"><img alt="" src="${x.thumb}">${r ? `<span>${t(r.ok ? "ok" : "ng")}</span>` : ""}</button>`; }).join("");
  if (!S.cam && S.tests[S.at]) { const x = S.tests[S.at]; if (x.r) show(view(x.c), judge(x.r)); else { show(x.c, null); if (S.area) drawArea(S.area); } }
  else if (!S.cam && S.good.length) { show(S.good.at(-1).c, null); const a = S.drag || S.area; if (a) drawArea(a); }
  const tip = S.good.length || S.cam ? (S.learnt ? "" : "tip") : ""; $("tip").hidden = !tip && !S.learnt; $("tipSaid").textContent = tip ? t(S.area ? "tipSet" : "tip") : ""; $("redo").textContent = t(S.learnt ? "redo" : "whole"); $("redo").hidden = !S.learnt && !S.area;
  $("cam").textContent = t(S.cam ? "camOff" : "camOn"); $("shots").hidden = !S.cam;
}

async function camera() {
  if (S.cam) { auto(false); S.cam.getTracks().forEach((k) => k.stop()); S.cam = null; verdict(null); if (!S.tests.length) { $("out").hidden = true; $("hello").hidden = false; } draw(); return; }
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("https");
    S.cam = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (e) { toast(t("camErr") + (e.message || e.name)); return; }
  const v = $("vid"); v.srcObject = S.cam; await v.play(); if (!S.area && !S.learnt) setArea(FRAME(v)); draw();
  const mine = S.cam;
  while (S.cam === mine) {                             // what the camera sees, inspected once it has learnt
    if (S.learnt && !S.busy) { const c = view(grab(v, 1280)); const r = judge(await S.tool.check(c)); if (S.cam !== mine) break; show(c, r); }
    else if (v.videoWidth) { show(v, null); const a = S.drag || S.area; if (a) drawArea(a, !S.drag); }
    await new Promise(requestAnimationFrame);
  }
}
/* one good picture a press (or the space bar), so there is time to move the product;
   or one every three seconds, with both hands free */
let timer = null;
function shoot() {
  if (!S.cam || S.busy || !$("vid").videoWidth) return;
  if (S.learnt) { S.learnt = 0; verdict(null); }
  addGood(grab($("vid"), 1280)); $("stage").classList.remove("snap"); void $("stage").offsetWidth; $("stage").classList.add("snap"); draw();
}
function auto(on = !timer) {
  clearInterval(timer); timer = null; let left = 3;
  if (on && S.cam) timer = setInterval(() => { left -= 1; if (!S.cam || S.busy) return auto(false); if (!left) { shoot(); left = 3; } $("auto").textContent = t("autoOn", left); }, 1000);
  $("auto").textContent = t(timer ? "autoOn" : "auto", 3); $("auto").classList.toggle("on", !!timer);
}
async function demo() {
  $("demo").disabled = true;
  try {
    const { good, test } = await (await fetch("samples/inspect/list.json")).json();
    S.good = []; S.tests = []; S.learnt = 0; S.area = null;
    for (const n of good) addGood(await open(`samples/inspect/${n}`));
    for (const n of test) { const c = await open(`samples/inspect/${n}`); S.tests.push({ c, thumb: small(c), r: null }); }
    S.at = 0; $("credit").textContent = t("credit"); draw(); await learn();
  } catch (e) { toast(t("err") + (e.message || e)); }
  $("demo").disabled = false;
}

$("demo").onclick = demo; $("demoCam").onclick = $("cam").onclick = camera; $("shoot").onclick = shoot; $("auto").onclick = () => auto(); $("learn").onclick = () => { auto(false); learn(); };
addEventListener("keydown", (e) => { if (e.code === "Space" && S.cam && !e.target.closest("input, button, a, select")) { e.preventDefault(); shoot(); } });
$("good").onchange = async (e) => { const files = [...e.target.files]; e.target.value = ""; if (S.learnt) { S.learnt = 0; } for (const f of files) try { addGood(await open(f)); } catch { toast(t("err") + f.name); } draw(); };
async function test(files) { if (S.cam) camera(); for (const f of files) try { const c = await open(f); S.tests.push({ c, thumb: small(view(c)), r: null }); } catch { toast(t("err") + f.name); } S.at = S.tests.length - 1; draw(); lookAll(); }
$("test").onchange = (e) => { const files = [...e.target.files]; e.target.value = ""; test(files); };
$("tests").onclick = (e) => { const b = e.target.closest("[data-i]"); if (b) { S.at = Number(b.dataset.i); draw(); } };
$("goods").onclick = (e) => { const b = e.target.closest("[data-g]"); if (b && !S.busy) { S.good.splice(Number(b.dataset.g), 1); S.learnt = 0; draw(); } };
/* drag over the picture to say which part to look at */
const spot = (e) => { const r = $("out").getBoundingClientRect(); return [Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1), Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1)]; };
let from = null;
$("out").addEventListener("pointerdown", (e) => { if (S.learnt || S.busy) return; from = spot(e); $("out").setPointerCapture(e.pointerId); });
$("out").addEventListener("pointermove", (e) => { if (!from) return; const to = spot(e); S.drag = [Math.min(from[0], to[0]), Math.min(from[1], to[1]), Math.max(from[0], to[0]), Math.max(from[1], to[1])]; if (!S.cam) draw(); });
for (const n of ["pointerup", "pointercancel"]) $("out").addEventListener(n, () => {
  if (!from) return; from = null; const a = S.drag; S.drag = null;
  if (a && a[2] - a[0] > .05 && a[3] - a[1] > .05) setArea(a); draw();
});
$("redo").onclick = () => { if (S.busy) return; if (S.learnt) { S.learnt = 0; for (const x of S.tests) x.r = null; verdict(null); if (S.good.length) S.at = -1; } else setArea(null); draw(); };
$("strict").oninput = () => { $("strictV").textContent = strict().toFixed(2); draw(); };
$("stage").addEventListener("dragover", (e) => { e.preventDefault(); $("stage").classList.add("over"); });
$("stage").addEventListener("dragleave", () => $("stage").classList.remove("over"));
$("stage").addEventListener("drop", async (e) => {
  e.preventDefault(); $("stage").classList.remove("over");
  const files = [...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"));
  if (S.learnt) { test(files); return; }
  for (const f of files) try { addGood(await open(f)); } catch { toast(t("err") + f.name); } draw();
});
function words() { document.documentElement.lang = lang; document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = t(e.dataset.t); }); $("lang").textContent = lang === "ko" ? "EN" : "한국어"; if (S.tests.length) $("credit").textContent = t("credit"); auto(false); draw(); }
$("lang").onclick = () => { lang = lang === "ko" ? "en" : "ko"; try { localStorage.setItem("hub.lang", lang); } catch {} words(); };
words();
