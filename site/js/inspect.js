// Apache-2.0
/* inspect.html: show it good products (pictures or the webcam), then it says
   good or defect and where. js/inspector.js does the looking. */
import { Inspector, drawInspection } from "./inspector.js";

const $ = (id) => document.getElementById(id);
const T = {
  en: {
    navModels: "Models", navTry: "Try it on the web", navTryS: "Try it", navInspect: "Defect inspection", navInspectS: "Inspect", navUse: "Use in code",
    hello: "Show it good products. It finds the defects.", hello2: "No pictures of defects and no labels. Everything runs in this browser.",
    demo: "See it on a robot sensor", camOn: "Turn on the webcam", camOff: "Stop the webcam",
    s1: "1. Good products", s1Hint: "Five or more, taken from the same place under the same light.", goodPick: "Choose pictures", shoot: "Take good ones (3 seconds)", shooting: "Turn it a little… {0}",
    s2: "2. Learn what good is", learn: "Learn", learnt: "Learnt {0} good pictures.", few: "{0} more needed.",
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
    s1: "1. 정상 제품", s1Hint: "같은 자리, 같은 조명에서 찍은 사진 5장 이상이 필요합니다.", goodPick: "사진 고르기", shoot: "정상 제품 찍기 (3초)", shooting: "조금씩 움직여 주십시오… {0}",
    s2: "2. 정상 배우기", learn: "배우기", learnt: "정상 사진 {0}장을 배웠습니다.", few: "{0}장이 더 필요합니다.",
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
const S = { good: [], tests: [], at: -1, tool: null, learnt: 0, cam: null, busy: false, last: null };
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
const addGood = (c) => S.good.push({ c, thumb: small(c) });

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
    if (!S.good.some((g) => g.p)) it.shapeFor(S.good[0].c);
    for (let i = 0; i < n; i++) { progress(t("looking"), i / n); S.good[i].p ??= await it.patches(S.good[i].c); await new Promise((r) => setTimeout(r)); }
    await it.learn(S.good.map((g) => g.p), (i, m) => progress(t("limit"), i / m));
    S.learnt = n;
    for (const x of S.tests) x.r = null;
  } catch (e) { console.error(e); toast(t("err") + (e.message || e)); }
  progress(null); S.busy = false; draw();
  await lookAll();
}
async function lookAll() {
  if (!S.learnt || S.busy) return;
  S.busy = true;
  for (const [i, x] of S.tests.entries()) if (!x.r) { x.r = await S.tool.check(x.c); if (!S.cam) { S.at = i; } draw(); await new Promise((r) => setTimeout(r)); }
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
  $("goods").innerHTML = S.good.slice(-18).map((g) => `<img alt="" src="${g.thumb}">`).join("");
  $("learn").disabled = S.busy || S.good.length < LEAST;
  $("learnt").textContent = S.learnt ? t("learnt", S.learnt) : S.good.length && S.good.length < LEAST ? t("few", LEAST - S.good.length) : "";
  $("test").disabled = !S.learnt; $("testL").classList.toggle("off", !S.learnt);
  $("tests").innerHTML = S.tests.map((x, i) => { const r = x.r && judge(x.r); return `<button type="button" data-i="${i}" class="${r ? (r.ok ? "ok" : "ng") : ""}" aria-pressed="${i === S.at}"><img alt="" src="${x.thumb}">${r ? `<span>${t(r.ok ? "ok" : "ng")}</span>` : ""}</button>`; }).join("");
  if (!S.cam && S.tests[S.at]) show(S.tests[S.at].c, S.tests[S.at].r && judge(S.tests[S.at].r));
  $("cam").textContent = t(S.cam ? "camOff" : "camOn"); $("shoot").hidden = !S.cam;
}

async function camera() {
  if (S.cam) { S.cam.getTracks().forEach((k) => k.stop()); S.cam = null; verdict(null); if (!S.tests.length) { $("out").hidden = true; $("hello").hidden = false; } draw(); return; }
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("https");
    S.cam = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (e) { toast(t("camErr") + (e.message || e.name)); return; }
  const v = $("vid"); v.srcObject = S.cam; await v.play(); draw();
  const mine = S.cam;
  while (S.cam === mine) {                             // what the camera sees, inspected once it has learnt
    if (S.learnt && !S.busy) { const c = grab(v, 960); const r = judge(await S.tool.check(c)); if (S.cam !== mine) break; show(c, r); }
    else if (v.videoWidth) show(v, null);
    await new Promise(requestAnimationFrame);
  }
}
async function shoot() {
  if (S.busy) return; S.busy = true; $("shoot").disabled = true;
  if (S.learnt) { S.learnt = 0; S.good = []; }
  for (let i = 0; i < 12 && S.cam; i++) { addGood(grab($("vid"), 960)); $("shoot").textContent = t("shooting", i + 1); $("goods").innerHTML = S.good.slice(-18).map((g) => `<img alt="" src="${g.thumb}">`).join(""); await new Promise((r) => setTimeout(r, 250)); }
  S.busy = false; $("shoot").disabled = false; $("shoot").textContent = t("shoot"); draw(); learn();
}
async function demo() {
  $("demo").disabled = true;
  try {
    const { good, test } = await (await fetch("samples/inspect/list.json")).json();
    S.good = []; S.tests = []; S.learnt = 0;
    for (const n of good) addGood(await open(`samples/inspect/${n}`));
    for (const n of test) { const c = await open(`samples/inspect/${n}`); S.tests.push({ c, thumb: small(c), r: null }); }
    S.at = 0; $("credit").textContent = t("credit"); draw(); await learn();
  } catch (e) { toast(t("err") + (e.message || e)); }
  $("demo").disabled = false;
}

$("demo").onclick = demo; $("demoCam").onclick = $("cam").onclick = camera; $("shoot").onclick = shoot; $("learn").onclick = learn;
$("good").onchange = async (e) => { const files = [...e.target.files]; e.target.value = ""; if (S.learnt) { S.learnt = 0; } for (const f of files) try { addGood(await open(f)); } catch { toast(t("err") + f.name); } draw(); };
async function test(files) { if (S.cam) camera(); for (const f of files) try { const c = await open(f); S.tests.push({ c, thumb: small(c), r: null }); } catch { toast(t("err") + f.name); } S.at = S.tests.length - 1; draw(); lookAll(); }
$("test").onchange = (e) => { const files = [...e.target.files]; e.target.value = ""; test(files); };
$("tests").onclick = (e) => { const b = e.target.closest("[data-i]"); if (b) { S.at = Number(b.dataset.i); draw(); } };
$("strict").oninput = () => { $("strictV").textContent = strict().toFixed(2); draw(); };
$("stage").addEventListener("dragover", (e) => { e.preventDefault(); $("stage").classList.add("over"); });
$("stage").addEventListener("dragleave", () => $("stage").classList.remove("over"));
$("stage").addEventListener("drop", async (e) => {
  e.preventDefault(); $("stage").classList.remove("over");
  const files = [...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"));
  if (S.learnt) { test(files); return; }
  for (const f of files) try { addGood(await open(f)); } catch { toast(t("err") + f.name); } draw();
});
function words() { document.documentElement.lang = lang; document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = t(e.dataset.t); }); $("lang").textContent = lang === "ko" ? "EN" : "한국어"; if (S.tests.length) $("credit").textContent = t("credit"); draw(); }
$("lang").onclick = () => { lang = lang === "ko" ? "en" : "ko"; try { localStorage.setItem("hub.lang", lang); } catch {} words(); };
words();
