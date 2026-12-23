// Apache-2.0
/* The "try it" page: pick a hub model (or drop your own .onnx), then a picture,
   a video or the webcam. Everything runs in this page (js/engine.js). */
import { threads } from "./threads.js";
import { runtime, preferred, fetchModel, headKind, Model, render, colour, topk, live as live$, ENCODER, SAM_DECODER, POSE } from "./engine.js";

const REPO = "leeyunjai/easydetect-hub";
const RAW = `https://huggingface.co/${REPO}/resolve/main`;
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const TASKS = ["detect", "segment", "pose", "classify"];
const RANK = (v) => ["ed-n", "ed-s", "ed-m", "ed-l", "ed-x"].indexOf(v.model || "ed-s");
const HEAD = { segment: "mask_decoder.onnx", pose: "pose.onnx" };

const T = {
  en: {
    navModels: "Models", navTry: "Try it on the web", navTryS: "Try it", navUse: "Use in code", navInspect: "Defect inspection", navInspectS: "Inspect", model: "Model", fromHub: "Hub models", fromMine: "My model",
    mineDrop: "Drop .onnx files here, or click to choose",
    mineHint: "A model exported from the lab or easydetect. For keypoints or masks, also choose the .pose.onnx / .mask_decoder.onnx beside it.",
    input: "Input", open: "Open a picture or video", camOn: "Turn on the webcam", camOff: "Stop the webcam", camSwap: "Switch camera", drawOn: "Draw", drawOff: "Stop drawing", padClear: "Clear", padHint: "Draw with the mouse or a finger: it guesses as you draw",
    conf: "Score threshold", runOn: "Run on", epAuto: "Auto (WebGPU when there is a GPU)", epWasm: "CPU only (WASM)",
    found: "Found", foundHint: "Click a name to hide it or show it again.",
    privacy: "Pictures and videos are processed in this browser only: nothing is uploaded. Models download once and stay in the browser.",
    save: "Save the result", hello: "Start with one of these pictures", hello2: "Or drop your own picture or video here, or turn on the webcam.", samples: "Sample pictures", lazy: "The model is downloaded when you open a picture", tally: "found",
    sAquarium: "Aquarium", sChess: "Chess", sRoad: "Road", sCat: "Cat", sDrawing: "Drawings", sRail: "Rail fasteners", sPcb: "Board defects", sScrew: "Screws", sWaste: "Waste",
    detect: "Detection", segment: "Segmentation", pose: "Keypoints", classify: "Classification", px: "px", int8: "8-bit",
    loading: "Downloading", loadingRt: "Starting the runtime", ready: "Ready", noModel: "Pick a model first.",
    err: "Could not load: ", errList: "Could not read the model list from Hugging Face.", again: "Try again",
    mineNeed: "Choose the detector's .onnx (the one without .pose / .mask_decoder in its name).",
    mineHeadless: "No {0} beside it: easydetect's general one is used ({1}).",
    noteSeg: "Masks also need MobileSAM's encoder (28 MB, once).",
    notePose: "Keypoints go on the boxes named \"person\" (every box when there is none).",
    noteLic: "This model follows its dataset's terms. Check them before commercial use.",
    camErr: "Could not open the webcam: ",
    camDenied: "The camera is blocked: allow it in the address bar, then try again.", camNone: "No camera found.",
    camBusy: "Another app is using the camera. Close it and try again.", camGone: "The webcam was disconnected.", aDs: "Dataset", camNoApi: "This browser cannot open a camera here (it needs https).", count: "{n} found", ms: "{0} ms", fps: "{0} fps",
    samDefault: "MobileSAM", poseDefault: "COCO people", epNow: "running on {0}",
  },
  ko: {
    navModels: "모델", navTry: "웹에서 해 보기", navTryS: "해 보기", navUse: "코드로 쓰기", navInspect: "불량 검사", navInspectS: "검사", model: "모델", fromHub: "허브 모델", fromMine: "내 모델",
    mineDrop: ".onnx 파일을 끌어다 놓거나 클릭하여 선택하십시오",
    mineHint: "lab 또는 easydetect에서 내보낸 모델입니다. 포즈·세그 모델은 함께 있는 .pose.onnx / .mask_decoder.onnx도 같이 선택하십시오.",
    input: "입력", open: "사진 · 영상 열기", camOn: "웹캠 켜기", camOff: "웹캠 끄기", camSwap: "카메라 바꾸기", drawOn: "그려 보기", drawOff: "그리기 끝", padClear: "지우기", padHint: "마우스나 손가락으로 그려 보세요. 그리는 동안 맞혀요",
    conf: "점수 기준", runOn: "실행", epAuto: "자동 (GPU가 있으면 WebGPU)", epWasm: "CPU만 (WASM)",
    found: "찾은 것", foundHint: "이름을 클릭하면 숨기거나 다시 표시합니다.",
    privacy: "사진과 영상은 이 브라우저 안에서만 처리되며, 어디에도 업로드되지 않습니다. 모델은 최초 1회 내려받아 브라우저에 저장됩니다.",
    save: "결과 저장", hello: "예시 사진으로 시작하십시오", hello2: "직접 찍은 사진이나 영상을 여기에 끌어다 놓거나, 웹캠을 켜도 됩니다.", samples: "예시 사진", lazy: "사진을 열면 모델을 내려받습니다", tally: "개 찾음",
    sAquarium: "수족관", sChess: "체스", sRoad: "도로", sCat: "고양이", sDrawing: "손그림", sRail: "철도 체결구", sPcb: "기판 불량", sScrew: "나사", sWaste: "폐기물",
    detect: "감지", segment: "세그멘테이션", pose: "키포인트", classify: "분류", px: "px", int8: "8비트",
    loading: "받는 중", loadingRt: "실행기 준비 중", ready: "준비되었습니다", noModel: "먼저 모델을 선택하십시오.",
    err: "불러오지 못했습니다: ", errList: "Hugging Face에서 모델 목록을 불러오지 못했습니다.", again: "다시 시도",
    mineNeed: "감지 모델 .onnx(이름에 .pose / .mask_decoder가 없는 파일)를 선택하십시오.",
    mineHeadless: "{0} 파일이 없어 easydetect 기본 모델을 사용합니다({1}).",
    noteSeg: "마스크에는 MobileSAM 인코더(28 MB)를 최초 1회 함께 내려받습니다.",
    notePose: "키포인트는 \"person\" 상자에 표시됩니다(해당 클래스가 없으면 모든 상자).",
    noteLic: "이 모델은 데이터셋 라이선스를 따릅니다. 상업적 사용 전 확인하시기 바랍니다.",
    camErr: "웹캠을 열지 못했습니다: ",
    camDenied: "카메라 권한이 차단되어 있습니다. 주소창에서 카메라를 허용한 뒤 다시 시도해 주십시오.", camNone: "카메라를 찾을 수 없습니다.",
    camBusy: "다른 앱이 카메라를 사용 중입니다. 해당 앱을 종료한 뒤 다시 시도해 주십시오.", camGone: "웹캠 연결이 끊겼습니다.", aDs: "데이터셋", camNoApi: "이 브라우저에서는 카메라를 사용할 수 없습니다(https 필요).", count: "{n}개", ms: "{0} ms", fps: "{0} fps",
    samDefault: "MobileSAM", poseDefault: "COCO 사람", epNow: "{0}에서 실행 중",
  },
};
let lang = (() => { try { return localStorage.getItem("hub.lang"); } catch { return null; } })()
  || (location.hostname.endsWith(".hf.space") ? "en"   // the Hugging Face Space opens in English
      : (navigator.language || "").toLowerCase().startsWith("ko") ? "ko" : "en");
const t = (k) => (T[lang] && T[lang][k]) ?? T.en[k] ?? k;


const S = {
  src: "hub", list: [], ds: "", task: "detect", size: 640, int8: false,
  mine: { det: null, head: null, task: "detect" },
  model: null, loadId: 0, conf: null, hidden: new Set(),
  frame: null, last: null, live: null, facing: matchMedia("(pointer: coarse)").matches ? "environment" : "user", busy: false,
};
const ep = (() => { try { return localStorage.getItem("try.ep") || "auto"; } catch { return "auto"; } })();

/* ---------------------------------------------------------------- the model list */

// the list of models; a dropped connection gets two more tries
async function fetchList() {
  for (let left = 2; ; left--) {
    try {
      const r = await fetch(`${RAW}/index.json`, { cache: "no-cache" });
      if (!r.ok) throw new Error("HTTP " + r.status);
      return await r.json();
    } catch (e) {
      if (!left) throw e;
      await new Promise((go) => setTimeout(go, 1200));
    }
  }
}
async function loadList() {
  try {
    const by = new Map();
    for (const [key, m] of Object.entries(await fetchList())) {
      const [id, name] = key.split("/");
      if (!by.has(id)) by.set(id, { id, variants: [] });
      by.get(id).variants.push({ key, name, ...m, task: m.task || "detect" });
    }
    S.list = [...by.values()].map((d) => {
      const m = d.variants.find((v) => v.task === "detect") || d.variants[0];
      d.title = prettyName(d.id, m.title || d.id); d.category = m.category || "Other"; d.meta = m;
      d.tasks = TASKS.filter((k) => d.variants.some((v) => v.task === k));
      return d;
    }).sort((a, b) => a.category.localeCompare(b.category) || a.title.localeCompare(b.title));
  } catch (e) {
    $("modelNote").textContent = t("errList") + ` (${e.message})`;
    $("tiles").innerHTML = `<button type="button" class="db go again">${esc(t("again"))}</button>`;
    $("tiles").firstChild.onclick = () => location.reload();
    $("hello").querySelector("b").textContent = t("errList");
    return;
  }
  const [want, variant] = decodeURIComponent(location.hash.slice(1)).split("/");
  const d = S.list.find((x) => x.id === want) || S.list.find((x) => x.id === "coco") || S.list[0];
  S.ds = d.id;
  const v = variant && d.variants.find((x) => x.name === variant.replace(/-int8$/, ""));
  if (v) { S.task = v.task; S.size = v.imgsz; S.kind = v.model || "ed-s"; S.int8 = /-int8$/.test(variant); }
  else { S.task = d.tasks[0]; S.size = 320; S.kind = "ed-s"; S.int8 = false; }
  drawHub();
  const pick = new URLSearchParams(location.search).get("s");
  try { samples = await (await fetch("samples/samples.json")).json(); } catch { samples = []; }
  const s = samples.find((x) => x.id === pick);
  if (s) { S.ds = ""; await openSample(s.id); } else { if (want) loadHub(); else { S.waiting = true; $("title").textContent = t("lazy"); } drawSamples(); }
}
function prettyName(id, title) {
  if (id.startsWith("rf100-")) {
    const n = id.slice(6).replace(/(?:-(?!(?:types|parts|weeds|board|cells|posts)$)[a-z0-9]{5})$/, "").replace(/-/g, " ");
    return n.charAt(0).toUpperCase() + n.slice(1);
  }
  return title.split(" (")[0].replace(" Dataset", "");
}
const dataset = () => S.list.find((x) => x.id === S.ds);
const variant = () => { const d = dataset(); return d && (d.variants.find((v) => v.task === S.task && v.imgsz === S.size && (v.model || "ed-s") === (S.kind || "ed-s")) || d.variants.find((v) => v.task === S.task && v.imgsz === S.size) || d.variants.find((v) => v.task === S.task)); };
function stemOf(d, v) {
  const named = `${d.id}-${v.name}`;
  return !(v.files || []).length || v.files.some((f) => f.startsWith(named)) ? named : v.name;
}
function headOf(d, v) {
  const head = HEAD[v.task]; if (!head) return null;
  const own = `${stemOf(d, v)}.${head}`;
  return !(v.files || []).length || v.files.includes(own) ? own : head;
}
const url = (v, f) => `${RAW}/${v.key.split("/").map(encodeURIComponent).join("/")}/${encodeURIComponent(f)}`;

function drawHub() {
  const groups = new Map();
  for (const d of S.list) { if (!groups.has(d.category)) groups.set(d.category, []); groups.get(d.category).push(d); }
  $("ds").innerHTML = [...groups].map(([c, ds]) => `<optgroup label="${esc(c)}">${ds.map((d) =>
    `<option value="${esc(d.id)}"${d.id === S.ds ? " selected" : ""}>${esc(d.title)}</option>`).join("")}</optgroup>`).join("");
  const d = dataset(); if (!d) return;
  $("tasks").innerHTML = d.tasks.length > 1 ? d.tasks.map((k) => `<button type="button" class="db${k === S.task ? " on" : ""}" data-task="${k}">${esc(t(k))}</button>`).join("") : "";
  const v = variant();
  const sizes = d.variants.filter((x) => x.task === S.task).sort((a, b) => a.imgsz - b.imgsz || RANK(a) - RANK(b));
  $("sizes").innerHTML = sizes.map((x) => {
    const i8 = x.score_int8 != null || x.map50_95_int8 != null;
    const label = `${x.imgsz} ${t("px")}` + (RANK(x) === 1 ? "" : ` · ${x.model}`);
    return `<button type="button" class="db${x === v && !S.int8 ? " on" : ""}" data-size="${x.imgsz}" data-model="${x.model || "ed-s"}">${label}</button>`
      + (i8 ? `<button type="button" class="db${x === v && S.int8 ? " on" : ""}" data-size="${x.imgsz}" data-int8="1">${x.imgsz} ${t("int8")}</button>` : "");
  }).join("");
}

/* the sample pictures (samples/samples.json, as the hub page's first screen): each
   comes with the model that knows what is in it, picked along with it */
let samples = [];
const sampleName = (s) => t("s" + s.id[0].toUpperCase() + s.id.slice(1));
function drawSamples() {
  $("tiles").innerHTML = $("strip").innerHTML = samples.map((s) => `<button type="button" data-s="${s.id}"${S.sample === s.id ? ' aria-current="true"' : ""}><img src="samples/${s.id}.jpg" alt="" width="160" height="160"><span>${esc(sampleName(s))}</span></button>`).join("");
}
async function openSample(id) {
  const s = samples.find((x) => x.id === id); if (!s) return;
  endPad(); stopLive(false); S.sample = id;
  // fetched, not linked: a Space sends its pictures from another address, whose pixels a page may not read
  const img = new Image(); img.src = URL.createObjectURL(await (await fetch(`samples/${id}.jpg`)).blob()); await img.decode();
  const c = grab(img, false); URL.revokeObjectURL(img.src);
  const d = S.list.find((x) => x.id === s.ds); const v = d && d.variants.find((x) => x.name === s.model);
  const now = S.src === "hub" ? variant() : null;
  if (v && !(now && S.ds === s.ds && now.task === v.task)) {        // another model: this picture waits for it
    S.last = { src: c }; drawPlain(c); clearFound();
    S.src = "hub"; $("src").querySelectorAll(".db").forEach((x) => x.classList.toggle("on", x.dataset.src === "hub"));
    $("hubBox").hidden = false; $("mineBox").hidden = true;
    S.ds = s.ds; S.task = v.task; S.size = v.imgsz; S.kind = v.model || "ed-s"; S.int8 = false;
    S.model?.release(); S.model = null; drawHub(); loadHub(); syncDraw();
  } else if (S.model) await analyse(c, true);
  else { S.last = { src: c }; drawPlain(c); }
  drawSamples();
}
function clearFound() { $("found").innerHTML = ""; $("stat").textContent = ""; }

/* ---------------------------------------------------------------- loading */

function progress(name, done, total) {
  $("prg").hidden = false; $("prgName").textContent = `${t("loading")} · ${name}`;
  const mb = (n) => (n / 1e6).toFixed(1);
  $("prgN").textContent = total ? `${mb(done)} / ${mb(total)} MB` : `${mb(done)} MB`;
  $("prgFill").style.width = total ? `${Math.round(done / total * 100)}%` : "100%";
}
async function get(u, name) { return fetchModel(u, (a, b) => progress(name, a, b)); }

async function build(id, make, note) {
  $("modelNote").textContent = note; $("save").disabled = true;
  try {
    $("prg").hidden = false; $("prgName").textContent = t("loadingRt"); $("prgN").textContent = ""; $("prgFill").style.width = "0";
    await runtime(ep);
    const model = await make();
    if (id !== S.loadId) { model.release(); return; }
    S.model?.release(); S.model = model;
    S.conf = model.conf; $("conf").value = model.conf; $("confV").textContent = model.conf.toFixed(2);
    S.hidden.clear();
    $("prg").hidden = true; syncDraw();
    $("title").textContent = `${t("ready")} · ${t(model.task)} · ${model.size} ${t("px")} · ${t("epNow").replace("{0}", model.ep === "webgpu" ? "WebGPU" : "WASM")}`;
    if (S.pad) padRun(); else if (S.last) analyse(S.last.src, true).catch((e) => console.error(e));
  } catch (e) {
    if (id !== S.loadId) return;
    $("prg").hidden = true; $("modelNote").textContent = t("err") + (e.message || e);
    console.error(e);
  }
}

/* arriving with nothing chosen downloads nothing: the model comes with the first
   picture, video, webcam or drawing (tens of MB on somebody's phone) */
function needModel() { if (S.waiting && S.src === "hub" && !S.model) loadHub(); }
function loadHub() {
  S.waiting = false;
  const d = dataset(); const v = variant(); if (!d || !v) return;
  const id = ++S.loadId;
  history.replaceState(null, "", `${location.pathname}#${d.id}/${v.name}${S.int8 ? "-int8" : ""}`);
  const stem = stemOf(d, v); const det = `${stem}${S.int8 ? "-int8" : ""}.onnx`; const head = headOf(d, v);
  const notes = [t("noteLic")];
  if (v.task === "segment") notes.unshift(t("noteSeg"));
  if (v.task === "pose") notes.unshift(t("notePose"));
  build(id, async () => {
    const bytes = await get(url(v, det), det);
    const h = head ? await get(url(v, head), head) : null;
    const enc = v.task === "segment" ? await get(ENCODER, "encoder.onnx") : null;
    return Model.create({ det: bytes, head: h, task: v.task, encoder: enc, names: Object.fromEntries(Object.entries(d.meta.classes || {}).map(([k, x]) => [Number(k), x])),
      prefer: preferred(), int8: S.int8 });
  }, notes.join(" "));
}


/* your own model: the detector, and a keypoint net or mask decoder if one came with it */
async function addMine(files) {
  for (const f of files) {
    if (!/\.onnx$/i.test(f.name)) continue;
    const bytes = new Uint8Array(await f.arrayBuffer());
    const kind = /\.pose\.onnx$/i.test(f.name) ? "pose" : /\.mask_decoder\.onnx$/i.test(f.name) ? "segment"
      : await headKind(await ensureRt(bytes));
    if (kind) { S.mine.head = { name: f.name, bytes, kind }; S.mine.task = kind; }
    else S.mine.det = { name: f.name, bytes };
  }
  drawMine();
  loadMine();
}
async function ensureRt(bytes) { await runtime(ep); return bytes; }
function drawMine() {
  const m = S.mine;
  $("mineList").innerHTML = [m.det, m.head].filter(Boolean).map((f) => `<div class="file"><span class="ic">ONNX</span><span><b>${esc(f.name)}</b><small>${(f.bytes.length / 1e6).toFixed(1)} MB${f.kind ? " · " + esc(t(f.kind)) : ""}</small></span></div>`).join("");
  $("mineTasks").innerHTML = m.det ? TASKS.map((k) => `<button type="button" class="db${k === m.task ? " on" : ""}" data-mtask="${k}">${esc(t(k))}</button>`).join("") : "";
}
function loadMine() {
  const m = S.mine;
  if (!m.det) {
    S.loadId++; S.model?.release(); S.model = null; $("prg").hidden = true;
    $("modelNote").textContent = m.head ? t("mineNeed") : ""; $("title").textContent = t("mineDrop");
    return;
  }
  const id = ++S.loadId;
  const own = m.head && m.head.kind === m.task ? m.head.bytes : null;
  const notes = [];
  if (m.task !== "detect" && !own) notes.push(t("mineHeadless").replace("{0}", m.task === "pose" ? ".pose.onnx" : ".mask_decoder.onnx").replace("{1}", t(m.task === "pose" ? "poseDefault" : "samDefault")));
  if (m.task === "segment") notes.push(t("noteSeg"));
  if (m.task === "pose") notes.push(t("notePose"));
  build(id, async () => {
    const head = m.task === "detect" ? null : own || await get(m.task === "pose" ? POSE : SAM_DECODER, m.task === "pose" ? "pose-s.onnx" : "decoder.onnx");
    const enc = m.task === "segment" ? await get(ENCODER, "encoder.onnx") : null;
    return Model.create({ det: m.det.bytes, head, task: m.task, encoder: enc, prefer: preferred() });
  }, notes.join(" "));
}

/* ---------------------------------------------------------------- running */

/* the picture the model reads: a canvas no bigger than 1600 px (1280 live) */
function grab(el, live) {
  const w0 = el.videoWidth || el.naturalWidth || el.width, h0 = el.videoHeight || el.naturalHeight || el.height;
  if (!w0 || !h0) return null;
  const k = Math.min(1, (live ? 1280 : 1600) / Math.max(w0, h0));
  const w = Math.round(w0 * k), h = Math.round(h0 * k);
  const c = S.frame && S.frame.width === w && S.frame.height === h && live ? S.frame : Object.assign(document.createElement("canvas"), { width: w, height: h });
  c.getContext("2d").drawImage(el, 0, 0, w, h);
  if (live) S.frame = c;
  return c;
}

async function analyse(src, still) {
  const model = S.model; if (!model) { toast(t("noModel")); return; }
  if (still) {                               // the light on, and a frame to show it before the model takes the thread
    drawPlain(src); $("view").classList.add("scan");
    await new Promise((go) => requestAnimationFrame(() => setTimeout(go, 30)));
  }
  try { await analyseOnce(model, src, still); } catch (e) {
    if (!(await model.toWasm())) { toast(t("err") + (e.message || e)); throw e; }   // the GPU gave up: once more on the CPU
    await analyseOnce(model, src, still);
  } finally { $("view").classList.remove("scan"); }
}
/* what a still picture came to, in its corner */
function tally(n, said) { $("tally").hidden = Boolean(S.live || S.pad); $("tallyN").textContent = n; $("tallySaid").textContent = said; }
async function analyseOnce(model, src, still) {
  const w = src.width, h = src.height;
  const t0 = performance.now();
  const raw = model.task === "classify" ? { probs: await model.classify(src) } : await model.detect(src);
  const emb = model.task === "segment" ? await model.embed(src, w, h) : null;
  const job = { src, raw, emb, model };
  if (still) S.last = job;
  await finish(job);
  S.ms = performance.now() - t0;
  stat();
}

async function finish({ src, raw, emb, model }) {
  if (model !== S.model) return;
  const w = src.width, h = src.height;
  if (model.task === "classify") {
    const top = []; top.top = topk(raw.probs);
    const [cls, prob] = top.top[0] || [0, 0];
    S.said = `${model.names[cls] ?? cls} ${prob.toFixed(2)}`;
    render($("out"), src, top, model);
    $("out").hidden = false; $("hello").hidden = true; $("save").disabled = false;
    drawFound([], model);
    S.count = 0; stat(); tally(`${Math.round(prob * 100)}%`, model.names[cls] ?? cls);
    return;
  }
  const all = model.boxes(raw, w, h, S.conf ?? model.conf);
  const dets = all.filter((d) => !S.hidden.has(d.cls));
  if (model.task === "pose" && model.pose) await model.keypoints(src, dets, { flip: !S.live });
  if (model.task === "segment" && emb) await model.masks(emb, dets);
  render($("out"), src, dets, model);
  $("out").hidden = false; $("hello").hidden = true; $("save").disabled = false;
  drawFound(all, model);
  S.count = dets.length; stat(); tally(dets.length, t("tally"));
}
function stat() {
  const speed = S.live ? (S.fps ? t("fps").replace("{0}", S.fps.toFixed(1)) : "") : (S.ms ? t("ms").replace("{0}", Math.round(S.ms)) : "");
  const what = S.model?.task === "classify" ? S.said || "" : t("count").replace("{n}", S.count || 0);
  $("stat").textContent = `· ${what}${speed ? " · " + speed : ""}`;
}

function drawFound(all, model) {
  const n = new Map();
  for (const d of all) n.set(d.cls, (n.get(d.cls) || 0) + 1);
  for (const k of S.hidden) if (!n.has(k)) n.set(k, 0);
  $("found").innerHTML = [...n].sort((a, b) => b[1] - a[1]).map(([k, v]) => {
    const [r, g, b] = colour(k);
    return `<button type="button" class="db${S.hidden.has(k) ? " off" : ""}" data-cls="${k}"><i style="background:rgb(${r},${g},${b})"></i>${esc(model.names[k] ?? k)} <small>${v}</small></button>`;
  }).join("");
}

/* pictures, videos and the webcam */
async function openFile(f) {
  needModel();
  endPad(); stopLive(); S.sample = null; drawSamples();
  if (f.type.startsWith("video/")) { const v = $("vid"); v.srcObject = null; v.src = URL.createObjectURL(f); await v.play(); startLive(v, false); return; }
  const img = new Image(); img.src = URL.createObjectURL(f);
  await img.decode();
  const c = grab(img, false); URL.revokeObjectURL(img.src);
  if (S.model) await analyse(c, true);
  else { S.last = { src: c }; drawPlain(c); }
}
function drawPlain(c) { $("tally").hidden = true; const o = $("out"); o.width = c.width; o.height = c.height; o.getContext("2d").drawImage(c, 0, 0); o.hidden = false; $("hello").hidden = true; }

/* why a camera did not open, in words */
function camWhy(e) {
  const n = e && e.name;
  return n === "NotAllowedError" || n === "SecurityError" ? t("camDenied")
    : n === "NotFoundError" || n === "OverconstrainedError" ? t("camNone")
    : n === "NotReadableError" || n === "AbortError" ? t("camBusy")
    : t("camErr") + ((e && (e.message || e.name)) || e);
}
let camTicket = 0;
async function camera() {
  if ((S.live && S.live.cam) || S.camOpening) {
    S.camOpening = false; camTicket++; stopLive();
    $("cam").textContent = t("camOn"); $("cam").classList.remove("on"); return;
  }
  endPad(); stopLive(); needModel();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { toast(t("camNoApi")); return; }
  const ticket = ++camTicket; S.camOpening = true;
  $("cam").textContent = t("camOff"); $("cam").classList.add("on");
  let stream;
  try {
    const size = { width: { ideal: 1280 }, height: { ideal: 720 } };
    // a phone may still hold the camera just closed: busy once, try again shortly
    const open = async (video) => {
      try { return await navigator.mediaDevices.getUserMedia({ video, audio: false }); }
      catch (e) {
        if (e && (e.name === "NotReadableError" || e.name === "AbortError")) { await new Promise((r) => setTimeout(r, 500)); return navigator.mediaDevices.getUserMedia({ video, audio: false }); }
        throw e;
      }
    };
    // a camera picked by its id (the switch button), else the side asked for
    try { stream = await open(S.camId ? { deviceId: { exact: S.camId }, ...size } : { facingMode: { ideal: S.facing }, ...size }); }
    catch (e) { if (!S.camId) throw e; S.camId = null; stream = await open({ facingMode: { ideal: S.facing }, ...size }); }
  } catch (e) {
    if (ticket === camTicket) { S.camOpening = false; $("cam").textContent = t("camOn"); $("cam").classList.remove("on"); toast(camWhy(e)); }
    return;
  }
  if (ticket !== camTicket) { stream.getTracks().forEach((tr) => tr.stop()); return; }   // stopped meanwhile
  S.camOpening = false;
  const v = $("vid"); v.removeAttribute("src"); v.srcObject = stream;
  try { await v.play(); } catch (e) { stream.getTracks().forEach((tr) => tr.stop()); v.srcObject = null; $("cam").textContent = t("camOn"); $("cam").classList.remove("on"); toast(camWhy(e)); return; }
  stream.getVideoTracks()[0].onended = () => { if (S.live?.cam && v.srcObject === stream) { camera(); toast(t("camGone")); } };
  startLive(v, true);
  navigator.mediaDevices.enumerateDevices().then((ds) => { $("flipCam").hidden = ds.filter((d) => d.kind === "videoinput").length < 2; }).catch(() => {});
}
function startLive(video, cam) {
  S.last = null; S.fps = 0;
  const live = { video, cam };
  S.live = live; $("tally").hidden = true;
  $("out").hidden = false; $("hello").hidden = true; $("save").disabled = false;
  live.loop = live$({ video, canvas: $("out"), max: 1280, getModel: () => S.model,
    conf: () => S.conf, hidden: () => S.hidden,
    onResult: ({ all, dets, fps }) => { if (S.live !== live) return; S.fps = fps; S.count = dets.length; drawFound(all, S.model); stat(); },
    onError: (e) => { console.error(e); if (S.live === live) { toast(t("err") + (e.message || e)); stopLive(); } } });
}
function stopLive(keep = true) {
  const live = S.live; if (!live) return;
  live.loop.stop(); S.live = null;
  const v = live.video; const f = live.loop.frame;
  if (f && keep) { const c = document.createElement("canvas"); c.width = f.width; c.height = f.height; c.getContext("2d").drawImage(f, 0, 0); S.last = { src: c }; if (S.model) analyse(c, true).catch((e) => console.error(e)); }
  if (v.srcObject) { v.srcObject.getTracks().forEach((tr) => tr.stop()); v.srcObject = null; }
  v.pause(); if (v.src && v.src.startsWith("blob:")) URL.revokeObjectURL(v.src);
  $("cam").textContent = t("camOn"); $("cam").classList.remove("on"); $("flipCam").hidden = true;
}

/* the next camera: by its id (a laptop's cameras name no side), the other side
   as well for a phone; the frame shown is not analysed, the new camera is */
async function flipCamera() {
  const v = $("vid");
  const now = v.srcObject && v.srcObject.getVideoTracks()[0];
  const id = now && now.getSettings ? now.getSettings().deviceId : null;
  let cams = [];
  try { cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput" && d.deviceId); } catch {}
  const at = cams.findIndex((d) => d.deviceId === id);
  S.camId = cams.length > 1 ? cams[(at + 1) % cams.length].deviceId : null;
  S.facing = S.facing === "user" ? "environment" : "user";
  stopLive(false);
  await camera();
}

/* ---------------------------------------------------------------- drawing */

/* datasets drawn by hand: "light" lines on black (MNIST's way), "dark" on white */
const DRAW = { quickdraw: "dark", "quickdraw-100": "dark", "quickdraw-det": "dark", "quickdraw-det-100": "dark", mnist: "light", kmnist: "light", "rf100-number-ops": "dark" };
/* classifiers taught on 28 x 28 pictures blown up to 224: they know soft,
   blurred lines, and a pen's sharp ones fool them (MNIST 0.78 -> 0.99,
   KMNIST 0.30 -> 0.89, Quick, Draw! 0.24 -> 0.83 drawn on a pad), so the
   drawing is shrunk to that size and blown up again the same way */
const SMALL = { quickdraw: 28, "quickdraw-100": 28, mnist: 28, kmnist: 28 };
/* the pad is drawn at 640 px so it looks sharp; the model reads it at its own
   input size (224 for a classifier, 320 or 640 for a detector), scaled down
   smoothly, the way its training pictures were */
const PAD = 640;
const padSize = () => PAD;
function drawable() { return S.src === "hub" ? !!DRAW[S.ds] : S.model?.task === "classify"; }
function syncDraw() {
  const on = drawable() && (!S.model || ["classify", "detect"].includes(S.model.task));
  if (!on && S.pad) endPad();
  if (S.pad && S.pad.n !== padSize()) resizePad(padSize());
  $("drawBtn").hidden = !on;
  $("drawBtn").textContent = t(S.pad ? "drawOff" : "drawOn");
  $("drawBtn").classList.toggle("on", !!S.pad);
}
function clearInk() { const g = S.pad.ink.getContext("2d"); g.fillStyle = S.pad.light ? "#000" : "#fff"; g.fillRect(0, 0, S.pad.n, S.pad.n); }
function lineFor(n, light) { return Math.max(2, Math.round(n * (light ? 0.075 : 0.042))); }
/* another model while drawing: the drawing carried over to its size */
function resizePad(n) {
  const old = S.pad.ink;
  S.pad.ink = Object.assign(document.createElement("canvas"), { width: n, height: n });
  S.pad.n = n; S.pad.line = lineFor(n, S.pad.light);
  const g = S.pad.ink.getContext("2d"); g.imageSmoothingQuality = "high"; g.drawImage(old, 0, 0, n, n);
  showPad();
}
function startPad() {
  camTicket++; S.camOpening = false; stopLive(false);
  const light = S.src === "hub" && DRAW[S.ds] === "light";
  const n = padSize();
  S.pad = { ink: Object.assign(document.createElement("canvas"), { width: n, height: n }), n, light, line: lineFor(n, light), last: null, busy: false, again: false, at: 0 };
  $("tally").hidden = true; clearInk(); S.last = null; S.said = ""; S.count = 0; S.ms = 0;
  $("out").classList.add("pad"); $("padClear").hidden = false;
  showPad(); syncDraw(); stat(); toast(t("padHint"));
}
function endPad() {
  if (!S.pad) return;
  S.pad = null; $("out").classList.remove("pad"); $("padClear").hidden = true; syncDraw();
}
function showPad() {
  const n = S.pad.n, o = $("out"); if (o.width !== n || o.height !== n) { o.width = n; o.height = n; }
  o.getContext("2d").drawImage(S.pad.ink, 0, 0); o.hidden = false; $("hello").hidden = true;
}
function padAt(e) { const r = $("out").getBoundingClientRect(), n = S.pad.n; return { x: (e.clientX - r.left) * n / r.width, y: (e.clientY - r.top) * n / r.height }; }
function stroke(a, b) {
  const g = S.pad.ink.getContext("2d");
  g.strokeStyle = S.pad.light ? "#fff" : "#000"; g.lineWidth = S.pad.line; g.lineCap = "round"; g.lineJoin = "round";
  g.beginPath(); g.moveTo(a.x, a.y); g.lineTo(b.x, b.y); g.stroke();
}
function padDown(e) {
  if (!S.pad) return;
  e.preventDefault(); $("out").setPointerCapture(e.pointerId);
  const p = padAt(e); S.pad.last = p; stroke(p, { x: p.x + 0.01, y: p.y }); showPad();
}
function padMove(e) {
  if (!S.pad || !S.pad.last) return;
  const p = padAt(e); stroke(S.pad.last, p); S.pad.last = p; showPad();
  if (performance.now() - S.pad.at > 300) padRun();
}
function padUp() { if (!S.pad || !S.pad.last) return; S.pad.last = null; padRun(); }
/* the drawing as the model was taught: a classifier sees it cut to its lines
   and centred (MNIST's digits fill 20 of 28 px, Quick, Draw!'s the whole) */
function padInput() {
  const { ink, light, n: P } = S.pad; const px = ink.getContext("2d").getImageData(0, 0, P, P).data;
  let x0 = P, y0 = P, x1 = -1, y1 = -1;
  for (let y = 0; y < P; y++) for (let x = 0; x < P; x++) {
    const v = px[(y * P + x) * 4];
    if (light ? v > 128 : v < 128) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return null;
  const N = S.model?.size || 224, side = Math.max(x1 - x0, y1 - y0) + 2, k = (light ? 0.72 : 0.9) * N / side;
  const c = Object.assign(document.createElement("canvas"), { width: N, height: N }); const g = c.getContext("2d");
  g.fillStyle = light ? "#000" : "#fff"; g.fillRect(0, 0, N, N); g.imageSmoothingQuality = "high";
  const w = (x1 - x0 + 2) * k, h = (y1 - y0 + 2) * k;
  g.drawImage(ink, x0 - 1, y0 - 1, x1 - x0 + 2, y1 - y0 + 2, (N - w) / 2, (N - h) / 2, w, h);
  const s = S.src === "hub" && SMALL[S.ds];
  if (!s) return c;
  const t = Object.assign(document.createElement("canvas"), { width: s, height: s }); const tg = t.getContext("2d");
  tg.imageSmoothingQuality = "high"; tg.drawImage(c, 0, 0, s, s);
  g.imageSmoothingQuality = "low"; g.drawImage(t, 0, 0, N, N);
  return c;
}
async function padRun() {
  const pad = S.pad, m = S.model; if (!pad || !m) return;
  if (pad.busy) { pad.again = true; return; }
  pad.busy = true; pad.at = performance.now();
  try {
    const t0 = performance.now();
    if (m.task === "classify") {
      const input = padInput();
      if (!input) { S.said = ""; stat(); return; }
      const probs = await m.classify(input);
      if (S.pad !== pad || S.model !== m) return;
      const top = []; top.top = topk(probs); top.scale = 0.05;       // the pad is seen whole: larger names
      const [cls, prob] = top.top[0] || [0, 0];
      S.said = `${m.names[cls] ?? cls} ${prob.toFixed(2)}`;
      if (!pad.last) render($("out"), pad.ink, top, m);
    } else {
      const raw = await m.detect(pad.ink);
      if (S.pad !== pad || S.model !== m) return;
      const all = m.boxes(raw, pad.n, pad.n, S.conf ?? m.conf);
      const dets = all.filter((d) => !S.hidden.has(d.cls));
      if (!pad.last) render($("out"), pad.ink, dets, m);
      drawFound(all, m); S.count = dets.length;
    }
    S.ms = performance.now() - t0; $("save").disabled = false; stat();
  } catch (e) { console.error(e); toast(t("err") + (e.message || e)); }
  finally {
    pad.busy = false;
    if (pad.again && S.pad === pad) { pad.again = false; padRun(); }
  }
}

let toastTimer;
function toast(s) { const e = $("toast"); e.textContent = s; e.classList.add("on"); clearTimeout(toastTimer); toastTimer = setTimeout(() => e.classList.remove("on"), 2400); }

/* ---------------------------------------------------------------- events */

function applyLang() {
  document.documentElement.lang = lang;
  $("lang").textContent = lang === "ko" ? "EN" : "한국어";
  document.querySelectorAll("[data-t]").forEach((e) => { e.textContent = t(e.dataset.t); });
  if (S.live && S.live.cam) $("cam").textContent = t("camOff");
  for (const [id, k] of [["ds", "aDs"], ["conf", "conf"], ["ep", "runOn"]]) $(id).setAttribute("aria-label", t(k));
  $("confV").textContent = Number($("conf").value).toFixed(2);
  if (S.list.length) drawHub();
  drawMine(); syncDraw(); drawSamples();
  if (S.waiting) $("title").textContent = t("lazy");
  if (!$("tally").hidden && S.model?.task !== "classify") $("tallySaid").textContent = t("tally");
}
$("lang").addEventListener("click", () => { lang = lang === "ko" ? "en" : "ko"; try { localStorage.setItem("hub.lang", lang); } catch {} applyLang(); });
$("src").addEventListener("click", (e) => {
  const b = e.target.closest("[data-src]"); if (!b || b.dataset.src === S.src) return;
  S.src = b.dataset.src;
  $("src").querySelectorAll(".db").forEach((x) => x.classList.toggle("on", x === b));
  $("hubBox").hidden = S.src !== "hub"; $("mineBox").hidden = S.src !== "mine";
  if (S.src === "hub") loadHub(); else loadMine();
  syncDraw();
});
$("ds").addEventListener("change", () => {
  S.ds = $("ds").value; const d = dataset();
  if (!d.tasks.includes(S.task)) S.task = d.tasks[0];
  if (!d.variants.some((v) => v.task === S.task && v.imgsz === S.size)) S.size = 320;
  S.int8 = false; drawHub(); loadHub(); syncDraw();
});
$("tasks").addEventListener("click", (e) => { const b = e.target.closest("[data-task]"); if (!b) return; S.task = b.dataset.task; S.int8 = false; drawHub(); loadHub(); });
$("sizes").addEventListener("click", (e) => { const b = e.target.closest("[data-size]"); if (!b) return; S.size = Number(b.dataset.size); S.kind = b.dataset.model || "ed-s"; S.int8 = !!b.dataset.int8; drawHub(); loadHub(); });
$("mineFiles").addEventListener("change", (e) => { addMine([...e.target.files]); e.target.value = ""; });
$("mineTasks").addEventListener("click", (e) => { const b = e.target.closest("[data-mtask]"); if (!b) return; S.mine.task = b.dataset.mtask; drawMine(); loadMine(); });
for (const [zone, on] of [[$("mineDrop"), (fs) => addMine(fs)], [$("stage"), (fs) => fs[0] && openFile(fs[0])]]) {
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", (e) => { e.preventDefault(); e.stopPropagation(); zone.classList.remove("over"); on([...e.dataTransfer.files]); });
}
$("pick").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) openFile(f); e.target.value = ""; });
for (const at of ["tiles", "strip"]) $(at).addEventListener("click", (e) => { const b = e.target.closest("[data-s]"); if (b) openSample(b.dataset.s).catch((x) => { console.error(x); toast(t("err") + (x.message || x)); }); });
$("cam").addEventListener("click", camera);
$("flipCam").addEventListener("click", flipCamera);
$("drawBtn").addEventListener("click", () => { if (S.pad) endPad(); else startPad(); });
$("padClear").addEventListener("click", () => { if (!S.pad) return; clearInk(); showPad(); S.said = ""; S.count = 0; drawFound([], S.model || { names: {} }); stat(); });
for (const [kind, on] of [["pointerdown", padDown], ["pointermove", padMove], ["pointerup", padUp], ["pointercancel", padUp]]) $("out").addEventListener(kind, on);
let ct;
$("conf").addEventListener("input", () => {
  S.conf = Number($("conf").value); $("confV").textContent = S.conf.toFixed(2);
  clearTimeout(ct); ct = setTimeout(() => { if (S.pad) padRun(); else if (!S.live && S.last && S.last.raw) finish(S.last); }, 60);
});
$("found").addEventListener("click", (e) => {
  const b = e.target.closest("[data-cls]"); if (!b) return; const k = Number(b.dataset.cls);
  if (S.hidden.has(k)) S.hidden.delete(k); else S.hidden.add(k);
  if (!S.live && S.last && S.last.raw) finish(S.last);
});
$("ep").value = ep;
$("ep").addEventListener("change", () => { try { localStorage.setItem("try.ep", $("ep").value); } catch {} location.reload(); });
$("save").addEventListener("click", () => {
  $("out").toBlob((b) => { const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "easydetect.png"; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 30000); }, "image/png");
});
window.addEventListener("hashchange", () => {
  const [want, name] = decodeURIComponent(location.hash.slice(1)).split("/");
  const d = S.list.find((x) => x.id === want); if (!d) return;
  const v = name && d.variants.find((x) => x.name === name.replace(/-int8$/, ""));
  const int8 = /-int8$/.test(name || "");
  if (S.ds === d.id && v && v.task === S.task && v.imgsz === S.size && int8 === S.int8) return;
  S.ds = d.id; if (v) { S.task = v.task; S.size = v.imgsz; S.kind = v.model || "ed-s"; S.int8 = int8; } else { S.task = d.tasks[0]; S.size = 320; S.kind = "ed-s"; S.int8 = false; }
  if (S.src !== "hub") $("src").querySelector('[data-src="hub"]').click(); else { drawHub(); loadHub(); }
});

applyLang();
loadList();
threads();
