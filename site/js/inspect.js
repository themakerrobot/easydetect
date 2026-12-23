// Apache-2.0
/* inspect.html: show it good products (pictures or the webcam), then it says
   good or defect and where. js/inspector.js does the looking. */
import { threads } from "./threads.js";
import { Inspector, Steady, apart, drawInspection, glimpse, moved, sameChance } from "./inspector.js";

const $ = (id) => document.getElementById(id);
const T = {
  en: {
    navModels: "Models", navTry: "Try it on the web", navTryS: "Try it", navInspect: "Defect inspection", navInspectS: "Inspect", navUse: "Use in code",
    hello: "Show it good products. It finds the defects.", hello2: "No pictures of defects and no labels. Everything runs in this browser.",
    demo: "See it on a robot sensor", startCam: "Start with the webcam", camOn: "Turn on the webcam", camOff: "Stop the webcam", from: "Pictures from",
    f1: "Good products", f2: "Learn", f3: "Inspect",
    say0: "Put a good product inside the dashed line, then press the shutter.", say1: "Move or turn it a little and take another.", say5: "Enough to try. Ten or more are more accurate.", say10: "Press Learn. The more you take, the more accurate it gets.",
    sayAlike: "Almost the same picture as the last. Move the product a little first.", sayPics: "Drag a frame around the product: only the inside is learnt and inspected.", sayFew: "{0} more pictures of good products are needed.",
    sayLearn: "Learning what a good product looks like. Leave it as it is.", sayCam: "Put a product inside the frame.", sayTest: "Choose pictures to inspect, or turn on the webcam.",
    shapes: ["Square", "Wide", "Tall", "Whole"], here: "Fill the dashed line with the product", shoot: "Take one (space bar)", auto: "One every 3 s", autoOn: "In {0} · stop", learn: "Learn", again: "Take more", isGood: "This one is good", isGoodDone: "Added to the good pictures; learning again.",
    s1: "Good products", s1Hint: "Only what is inside the frame. The product should fill about 80% of it.", goodPick: "Choose pictures", drop: "Remove", left: "about {0} s left",
    learnt: "Learnt {0} good pictures.", slow: "This browser is slow without a GPU, so it looks at {0} px and may miss small flaws; Python and the lab look at 448.",
    s3: "Inspected pictures", testPick: "Inspect pictures", strict: "Strictness", strictHint: "Right: stops more. Left: lets more through.",
    privacy: "Pictures are processed in this browser only: nothing is uploaded. The network (50 MB) is downloaded once and stays in the browser.",
    ok: "Good", ng: "Defect", wait: "Moving", waitHint: "It is judged once it is still.", score: "score {0}, over 1 is a defect", loading: "Downloading the network", starting: "Starting", looking: "Looking at the good ones", limit: "Setting the limit",
    keep: "What it learnt", save: "Save as a file", openFile: "Open a file", keepHint: "The file works as it is in Python and ROS 2.", opened: "Opened: learnt from {0} good pictures.", notFile: "Not an inspection file (.npz): ", c3: "# or the file saved above", codeHead: "The same thing in Python", c1: "# a folder of good pictures", c2: "# webcam",
    camErr: "Could not open the webcam: ", camGone: "The webcam was disconnected.", camDenied: "The camera is blocked: allow it in the address bar, then try again.", camNone: "No camera found.", camBusy: "Another app is using the camera. Close it and try again.", camNoApi: "This browser cannot open a camera here (it needs https).", err: "Could not load: ", credit: "Sample pictures: VisA (Zou et al., ECCV 2022), CC BY 4.0. None of the ones inspected were learnt from.",
  },
  ko: {
    navModels: "모델", navTry: "웹에서 해 보기", navTryS: "해 보기", navInspect: "불량 검사", navInspectS: "검사", navUse: "코드로 쓰기",
    hello: "정상 제품만 보여 주면 불량을 찾습니다", hello2: "불량 사진도 라벨도 필요 없습니다. 모두 이 브라우저 안에서 실행됩니다.",
    demo: "로봇 센서 예시 보기", startCam: "웹캠으로 시작하기", camOn: "웹캠 켜기", camOff: "웹캠 끄기", from: "사진 넣기",
    f1: "정상 찍기", f2: "배우기", f3: "검사",
    say0: "점선 안에 정상 제품을 놓고 셔터를 누르십시오.", say1: "조금 옮기거나 돌려 놓고 또 찍으십시오.", say5: "시험해 볼 수 있습니다. 10장 이상이면 더 정확합니다.", say10: "배우기를 누르십시오. 더 찍을수록 정확해집니다.",
    sayAlike: "방금과 거의 같은 장면입니다. 제품을 조금 옮긴 뒤 찍으십시오.", sayPics: "제품만 들어오도록 끌어서 틀을 정하십시오. 틀 안쪽만 배우고 검사합니다.", sayFew: "정상 사진이 {0}장 더 필요합니다.",
    sayLearn: "정상 제품을 익히는 중입니다. 그대로 두십시오.", sayCam: "틀 안에 검사할 제품을 놓으십시오.", sayTest: "검사할 사진을 고르거나 웹캠을 켜십시오.",
    shapes: ["정사각", "가로", "세로", "전체"], here: "점선을 채우도록 제품을 놓으십시오", shoot: "한 장 찍기 (스페이스바)", auto: "3초마다 자동", autoOn: "{0}초 뒤 · 멈추기", learn: "배우기", again: "정상 더 찍기", isGood: "이건 정상입니다", isGoodDone: "정상 사진에 넣고 다시 배웁니다.",
    s1: "정상 제품", s1Hint: "틀 안쪽만 배웁니다. 제품이 틀의 80%쯤을 채워야 잘 찾습니다.", goodPick: "사진 고르기", drop: "빼기", left: "약 {0}초 남음",
    learnt: "정상 사진 {0}장을 배웠습니다.", slow: "이 브라우저는 GPU를 쓰지 못하고 느려 {0}px로 봅니다. 작은 흠집은 놓칠 수 있으며, 파이썬과 lab은 448px로 봅니다.",
    s3: "검사한 사진", testPick: "사진으로 검사", strict: "엄격함", strictHint: "오른쪽은 더 엄격하게, 왼쪽은 더 너그럽게 판정합니다.",
    privacy: "사진은 이 브라우저 안에서만 처리되며, 어디에도 업로드되지 않습니다. 모델(50 MB)은 최초 1회 내려받아 브라우저에 저장됩니다.",
    ok: "정상", ng: "불량", wait: "움직이는 중", waitHint: "멈추면 판정합니다.", score: "점수 {0}, 1을 넘으면 불량", loading: "모델을 받는 중", starting: "준비 중", looking: "정상 제품을 보는 중", limit: "기준을 정하는 중",
    keep: "배운 것", save: "파일로 저장", openFile: "파일 열기", keepHint: "저장한 파일은 파이썬과 ROS 2에서도 그대로 씁니다.", opened: "열었습니다. 정상 사진 {0}장으로 배운 파일입니다.", notFile: "검사 파일(.npz)이 아닙니다: ", c3: "# 위에서 저장한 파일로", codeHead: "파이썬에서도 똑같이", c1: "# 정상 사진 폴더", c2: "# 웹캠",
    camErr: "웹캠을 열지 못했습니다: ", camGone: "웹캠 연결이 끊겼습니다.", camDenied: "카메라 권한이 차단되어 있습니다. 주소창에서 카메라를 허용한 뒤 다시 시도해 주십시오.", camNone: "카메라를 찾을 수 없습니다.", camBusy: "다른 앱이 카메라를 사용 중입니다. 해당 앱을 종료한 뒤 다시 시도해 주십시오.", camNoApi: "이 브라우저에서는 카메라를 사용할 수 없습니다(https 필요).", err: "불러오지 못했습니다: ", credit: "예시 사진: VisA (Zou et al., ECCV 2022), CC BY 4.0. 검사한 사진은 배울 때 쓰지 않았습니다.",
  },
};
let lang = (() => { try { return localStorage.getItem("hub.lang"); } catch { return null; } })()
  || (location.hostname.endsWith(".hf.space") ? "en" : (navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
const t = (k, v) => (T[lang][k] ?? k).replace("{0}", v ?? "");
const S = { area: null, drag: null, good: [], tests: [], at: -1, tool: null, learnt: 0, cam: null, busy: false, last: null };
const LEAST = 5, ENOUGH = 10;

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
/* a sample's file; a server too busy for a moment is asked again */
async function get(url) {
  for (let i = 0; ; i++) {
    let why; try { const r = await fetch(url); if (r.ok) return r; why = new Error(`HTTP ${r.status}`); if (r.status < 500) i = 9; } catch (e) { why = e; }
    if (i >= 3) throw why; await new Promise((r) => setTimeout(r, 700 * 2 ** i));
  }
}
async function open(source) {
  // fetched, not linked: a Space sends its pictures from another address, whose pixels a page may not read
  if (typeof source === "string") source = await (await get(source)).blob();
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
/* a frame in the middle of a w x h picture: square, wide (3:2), tall (2:3), or all of it */
const SHAPES = [1, 1.6, .625, 0];
function frameOf(ratio, w, h) {
  if (!ratio) return [0, 0, 1, 1];
  let fh = .86, fw = fh * h / w * ratio; if (fw > .92) { fh *= .92 / fw; fw = .92; }
  return [.5 - fw / 2, .5 - fh / 2, .5 + fw / 2, .5 + fh / 2];
}
function drawArea(a, guide = false, grips = true) {
  const o = $("out"), g = o.getContext("2d"), [x1, y1, x2, y2] = a, w = o.width, h = o.height;
  g.fillStyle = "rgba(5,17,24,.62)"; g.beginPath(); g.rect(0, 0, w, h); g.rect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h); g.fill("evenodd");
  g.strokeStyle = "#7FE3FF"; g.lineWidth = Math.max(3, w / 220); g.strokeRect(x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h);
  g.fillStyle = "#7FE3FF"; if (grips) for (const x of [x1, x2]) for (const y of [y1, y2]) { g.beginPath(); g.arc(x * w, y * h, w / 90, 0, 7); g.fill(); }
  if (!guide) return;                                  // the product should reach about this far
  const px = (x2 - x1) * w * .1, py = (y2 - y1) * h * .1; g.setLineDash([w / 60, w / 90]); g.lineWidth = Math.max(2, w / 400); g.strokeStyle = "rgba(255,255,255,.85)";
  g.strokeRect(x1 * w + px, y1 * h + py, (x2 - x1) * w - 2 * px, (y2 - y1) * h - 2 * py); g.setLineDash([]);
  g.font = `700 ${Math.round(Math.max(w / 42, 12.5 * w / (o.clientWidth || w)))}px Pretendard Variable, Pretendard, sans-serif`; g.textAlign = "center"; g.textBaseline = "top"; g.fillStyle = "#fff"; g.shadowColor = "#000"; g.shadowBlur = 8;
  g.fillText(t("here"), (x1 + x2) / 2 * w, y1 * h + py + w / 80); g.shadowBlur = 0; g.textAlign = "start"; g.textBaseline = "alphabetic";
}
const addGood = (c) => S.good.push({ c, thumb: small(view(c)) });
/* is this almost the picture before it? 24 x 24 pixels of the frame, light evened out */
const alike = (a, b) => apart(glimpse(view(a)), glimpse(view(b))) < .035;

async function tool() {
  if (S.tool) return S.tool;
  S.tool = await Inspector.load((done, total) => progress(t("loading"), total ? done / total : undefined));
  progress(t("starting")); return S.tool;
}
async function learn() {
  if (S.busy || S.good.length < LEAST) return;
  S.busy = S.learning = true; sameChance(); draw();
  try {
    const it = await tool(), n = S.good.length;
    if (!S.good.some((g) => g.p)) it.shapeFor(view(S.good[0].c));
    const more = it.copiesFor(n), all = n * (1 + more); let k = 0;
    const began = performance.now();
    const see = async (c) => { const left = k > 2 ? " · " + t("left", Math.ceil((performance.now() - began) / k * (all - k) / 1000)) : ""; progress(t("looking") + left, k++ / all); const p = await it.patches(c); await new Promise((r) => setTimeout(r)); return p; };
    for (const g of S.good) {
      g.p ??= await see(view(g.c)); g.more = (g.more || []).slice(0, more);
      while (g.more.length < more) g.more.push(await see(view(moved(g.c, S.area || undefined))));
    }
    await it.learn([0, ...Array(more).keys()].map((_, j) => S.good.map((g) => (j ? g.more[j - 1] : g.p))).flat(), n, (i, m) => progress(t("limit"), i / m));
    S.learnt = n;
    for (const x of S.tests) x.r = null;
  } catch (e) { console.error(e); toast(t("err") + (e.message || e)); }
  progress(null); S.busy = S.learning = false; draw();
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
  $("isGood").hidden = r.ok || S.good.length + 1 < LEAST; v.className = `verdict ${r.ok ? "ok" : "ng"}`; v.children[0].textContent = t(r.ok ? "ok" : "ng"); v.children[1].textContent = t("score", r.score.toFixed(2));
}
function waiting() { const v = $("verdict"); v.hidden = false; $("isGood").hidden = true; v.className = "verdict wait"; v.children[0].textContent = t("wait"); v.children[1].textContent = t("waitHint"); }
function show(src, r, area) { $("hello").hidden = true; $("out").hidden = false; if (r) drawInspection($("out"), src, r, area); else { const o = $("out"); o.width = src.width || src.videoWidth; o.height = src.height || src.videoHeight; o.getContext("2d").drawImage(src, 0, 0, o.width, o.height); } verdict(r); }

/* which of the three steps this is, and the one thing to do now */
function words1() {
  const n = S.good.length, started = S.cam || n || S.busy || S.learnt;
  const step = S.learning ? 2 : S.learnt ? 3 : 1;
  $("flow").hidden = $("now").hidden = !started; $("flow").dataset.at = step;
  $("flow").querySelectorAll("li").forEach((li) => { const k = Number(li.dataset.step); li.className = k === step ? "on" : k < step ? "done" : ""; li.setAttribute("aria-current", k === step ? "step" : "false"); });
  $("redo").disabled = step !== 3;
  $("say").textContent = step === 2 ? t("sayLearn") : step === 3 ? t(S.cam ? "sayCam" : S.tests.length ? "sayTest" : "sayTest")
    : S.alike ? t("sayAlike") : !S.cam ? (n < LEAST ? t("sayFew", LEAST - n) + " " : "") + t("sayPics") : t(!n ? "say0" : n < LEAST ? "say1" : n < ENOUGH ? "say5" : "say10");
  $("now").classList.toggle("warn", !!S.alike && step === 1);
  $("shapes").hidden = step !== 1;
  const src = S.cam ? $("vid") : S.good.at(-1)?.c, w = src?.videoWidth || src?.width || 16, h = src?.videoHeight || src?.height || 9;
  $("shapes").innerHTML = SHAPES.map((r, i) => { const f = frameOf(r, w, h), on = (S.area || [0, 0, 1, 1]).every((v, j) => Math.abs(v - f[j]) < .004); return `<button type="button" data-shape="${i}" aria-pressed="${on}"><i class="sh${i}"></i>${T[lang].shapes[i]}</button>`; }).join("");
  $("deck").hidden = step !== 1 || !started; $("looks").hidden = step !== 3;
  $("shoot").hidden = $("auto").hidden = !S.cam; $("shoot").title = t("shoot"); $("shoot").setAttribute("aria-label", t("shoot"));
  $("shotN").innerHTML = `${n}<small>/${ENOUGH}</small>`; $("ring").style.strokeDasharray = `${Math.min(n / ENOUGH, 1) * 100} 100`;
  $("learn").disabled = S.busy || n < LEAST; $("learn").classList.toggle("ready", n >= ENOUGH);
}
function draw() {
  words1();
  $("goodN").textContent = S.good.length || "";
  $("goods").innerHTML = S.good.map((g, i) => `<button type="button" data-g="${i}" title="${t("drop")}" aria-label="${t("drop")}"><img alt="" src="${g.thumb}"></button>`).reverse().join("");
  $("goodHint").hidden = !!S.learnt; $("save").disabled = !S.learnt || S.busy;
  $("out").style.touchAction = S.learnt || S.busy ? "auto" : "";      // a phone scrolls past it then
  $("learnt").textContent = S.learnt ? t("learnt", S.learnt) + (S.tool.side >= 448 ? "" : " " + t("slow", S.tool.side)) : "";
  $("testBox").hidden = !S.tests.length;
  $("tests").innerHTML = S.tests.map((x, i) => { const r = x.r && judge(x.r); return `<button type="button" data-i="${i}" class="${r ? (r.ok ? "ok" : "ng") : ""}" aria-pressed="${i === S.at}"><img alt="" src="${x.thumb}">${r ? `<span>${t(r.ok ? "ok" : "ng")}</span>` : ""}</button>`; }).join("");
  if (!S.cam && S.learnt && S.tests[S.at]) { const x = S.tests[S.at]; if (x.r) show(view(x.c), judge(x.r)); else show(view(x.c), null); }
  else if (!S.cam && S.good.length) { show(S.good.at(-1).c, null); if (!S.learnt) drawArea(S.drag || S.area || [0, 0, 1, 1]); }
  else if (!S.cam) { $("out").hidden = true; $("hello").hidden = false; verdict(null); }
  $("cam").textContent = t(S.cam ? "camOff" : "camOn");
}

/* why a camera did not open, in words */
function camWhy({ name = "", message = "" }) {
  return /NotAllowed|Security/.test(name) ? t("camDenied") : /NotFound|Overconstrained/.test(name) ? t("camNone") : /NotReadable|Abort/.test(name) ? t("camBusy") : t("camErr") + (message || name);
}
async function camera() {
  if (S.cam) { auto(false); S.cam.getTracks().forEach((k) => k.stop()); S.cam = null; verdict(null); draw(); return; }
  try {
    if (!navigator.mediaDevices?.getUserMedia) { toast(t("camNoApi")); return; }
    S.cam = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (e) { toast(camWhy(e)); return; }
  const v = $("vid"); v.srcObject = S.cam; await v.play(); if (!S.area && !S.learnt) setArea(frameOf(1, v.videoWidth, v.videoHeight)); draw();
  const mine = S.cam; let steady = null;
  mine.getVideoTracks()[0].onended = () => { if (S.cam === mine) { toast(t("camGone")); camera(); } };
  while (S.cam === mine) {                             // what the camera sees, inspected once it has learnt
    if (S.learnt && !S.busy) {
      const c = grab(v, 1280), part = view(c); steady ??= new Steady();
      if (steady.moving(part)) { show(c, null); drawArea(S.area || [0, 0, 1, 1], false, false); waiting(); await new Promise((r) => setTimeout(r, 120)); continue; }
      let r; try { r = steady.even(await S.tool.check(part)); } catch (e) { console.error(e); if (S.cam === mine) { toast(t("err") + (e.message || e)); camera(); } break; }
      if (S.cam !== mine) break; if (S.learnt) { S.frame = c; show(c, judge(r), S.area || undefined); }
    }
    else if (v.videoWidth) { show(v, null); const a = S.drag || S.area; if (a) drawArea(a, !S.drag && !S.learning); }
    if (!S.learnt) steady = null;
    await new Promise(requestAnimationFrame);
  }
}
/* one good picture a press (or the space bar), so there is time to move the product;
   or one every three seconds, with both hands free */
let timer = null;
function shoot() {
  if (!S.cam || S.busy || !$("vid").videoWidth) return;
  if (S.learnt) return;
  const c = grab($("vid"), 1280); S.alike = !!S.good.length && alike(c, S.good.at(-1).c); addGood(c); $("stage").classList.remove("snap"); void $("stage").offsetWidth; $("stage").classList.add("snap"); draw();
}
function auto(on = !timer) {
  clearInterval(timer); timer = null; let left = 3;
  if (on && S.cam) timer = setInterval(() => { left -= 1; if (!S.cam || S.busy) return auto(false); if (!left) { shoot(); left = 3; } $("auto").textContent = t("autoOn", left); }, 1000);
  $("auto").textContent = t(timer ? "autoOn" : "auto", 3); $("auto").classList.toggle("on", !!timer);
}
async function demo() {
  $("demo").disabled = true;
  try {
    const { good, test } = await (await get("samples/inspect/list.json")).json();
    S.good = []; S.tests = []; S.learnt = 0; S.area = null; S.alike = false; if (S.cam) await camera();
    for (const n of good) addGood(await open(`samples/inspect/${n}`));
    for (const n of test) { const c = await open(`samples/inspect/${n}`); S.tests.push({ c, thumb: small(c), r: null }); }
    S.at = 0; $("credit").textContent = t("credit"); draw(); await learn();
  } catch (e) { toast(t("err") + (e.message || e)); }
  $("demo").disabled = false;
}

$("demo").onclick = demo; $("demoCam").onclick = $("cam").onclick = camera; $("shoot").onclick = shoot; $("auto").onclick = () => auto(); $("learn").onclick = () => { auto(false); learn(); };
addEventListener("keydown", (e) => { if (e.code === "Space" && S.cam && !e.target.closest("input, button, a, select")) { e.preventDefault(); shoot(); } });
$("good").onchange = async (e) => { const files = [...e.target.files]; e.target.value = ""; S.learnt = 0; S.alike = false; verdict(null); for (const f of files) try { addGood(await open(f)); } catch { toast(t("err") + f.name); } draw(); };
async function test(files) { if (S.cam) camera(); for (const f of files) try { const c = await open(f); S.tests.push({ c, thumb: small(view(c)), r: null }); } catch { toast(t("err") + f.name); } S.at = S.tests.length - 1; draw(); lookAll(); }
$("test").onchange = (e) => { const files = [...e.target.files]; e.target.value = ""; test(files); };
$("tests").onclick = (e) => { const b = e.target.closest("[data-i]"); if (b) { S.at = Number(b.dataset.i); draw(); } };
$("goods").onclick = (e) => { const b = e.target.closest("[data-g]"); if (b && !S.busy) { S.good.splice(Number(b.dataset.g), 1); S.learnt = 0; S.alike = false; verdict(null); draw(); } };
/* the frame: its corners resize it, its inside moves it, and outside it a new one is drawn */
const spot = (e) => { const r = $("out").getBoundingClientRect(); return [Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1), Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1)]; };
function grip([x, y]) {
  const r = $("out").getBoundingClientRect(), a = S.area; if (!a || (a[2] - a[0] > .99 && a[3] - a[1] > .99)) return { new: true };
  for (const [i, j] of [[0, 1], [2, 1], [0, 3], [2, 3]]) if (Math.hypot((x - a[i]) * r.width, (y - a[j]) * r.height) < 26) return { corner: [a[2 - i], a[4 - j]] };
  return x > a[0] && x < a[2] && y > a[1] && y < a[3] ? { move: a } : { new: true };
}
let from = null;
const box = ([a, b], [c, d]) => [Math.min(a, c), Math.min(b, d), Math.max(a, c), Math.max(b, d)];
$("out").addEventListener("pointerdown", (e) => { if (S.learnt || S.busy) return; const p = spot(e); from = { at: p, ...grip(p) }; $("out").setPointerCapture(e.pointerId); });
$("out").addEventListener("pointermove", (e) => {
  const p = spot(e);
  if (!from) { const g = S.learnt || S.busy ? null : grip(p); $("out").style.cursor = !g ? "default" : g.move ? "move" : g.corner ? "nwse-resize" : "crosshair"; return; }
  if (from.move) { const [a, b, c, d] = from.move, dx = Math.min(Math.max(p[0] - from.at[0], -a), 1 - c), dy = Math.min(Math.max(p[1] - from.at[1], -b), 1 - d); S.drag = [a + dx, b + dy, c + dx, d + dy]; }
  else S.drag = box(from.corner || from.at, p);
  if (!S.cam) draw();
});
for (const n of ["pointerup", "pointercancel"]) $("out").addEventListener(n, () => {
  if (!from) return; from = null; const a = S.drag; S.drag = null;
  if (a && a[2] - a[0] > .05 && a[3] - a[1] > .05) setArea(a); draw();
});
$("shapes").onclick = (e) => { const b = e.target.closest("[data-shape]"); if (!b || S.busy) return; const src = S.cam ? $("vid") : S.good.at(-1).c, r = SHAPES[b.dataset.shape]; setArea(frameOf(r, src.videoWidth || src.width, src.videoHeight || src.height)); draw(); };
/* a good one called a defect: it joins the good ones, and what it learnt is brought up to date */
$("isGood").onclick = () => { const c = S.cam ? S.frame : S.tests[S.at]?.c; if (!c || S.busy) return; addGood(c); S.learnt = 0; verdict(null); toast(t("isGoodDone")); learn(); };
$("again").onclick = $("redo").onclick = () => { if (S.busy || !S.learnt) return; S.learnt = 0; S.alike = false; for (const x of S.tests) x.r = null; verdict(null); draw(); };
/* what it learnt, to a file and back */
$("save").onclick = () => { if (!S.learnt) return; const a = document.createElement("a"); a.href = URL.createObjectURL(S.tool.file(S.area, strict())); a.download = "inspect.npz"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 10000); };
$("open").onchange = async (e) => {
  const [file] = e.target.files; e.target.value = ""; if (!file || S.busy) return;
  S.busy = true; draw();
  try { const it = await tool(), { area, pictures } = await it.open(file); S.good = []; setArea(area); S.learnt = pictures; S.alike = false; $("strict").value = 1; $("strictV").textContent = "1.00"; toast(t("opened", pictures)); }
  catch (x) { console.error(x); toast(t("notFile") + file.name); }
  progress(null); S.busy = false; draw(); lookAll();
};
$("strict").oninput = () => { $("strictV").textContent = strict().toFixed(2); draw(); };
$("stage").addEventListener("dragover", (e) => { e.preventDefault(); $("stage").classList.add("over"); });
$("stage").addEventListener("dragleave", () => $("stage").classList.remove("over"));
$("stage").addEventListener("drop", async (e) => {
  e.preventDefault(); $("stage").classList.remove("over");
  const files = [...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"));
  if (S.learnt) { test(files); return; }
  for (const f of files) try { addGood(await open(f)); } catch { toast(t("err") + f.name); } draw();
});
function words() { document.documentElement.lang = lang; document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = t(e.dataset.t); }); $("strict").setAttribute("aria-label", t("strict")); $("lang").textContent = lang === "ko" ? "EN" : "한국어"; if (S.tests.length) $("credit").textContent = t("credit"); auto(false); draw(); }
$("lang").onclick = () => { lang = lang === "ko" ? "en" : "ko"; try { localStorage.setItem("hub.lang", lang); } catch {} words(); };
words();
threads();
