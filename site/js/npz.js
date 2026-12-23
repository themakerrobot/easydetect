// Apache-2.0
/* What an inspector learnt, as the .npz easydetect's Inspector writes and reads: a zip
   of plain arrays (NumPy's format), so a file made here runs in Python and ROS 2. */

const text = (s) => new TextEncoder().encode(s), said = (b) => new TextDecoder().decode(b);

/* ---- half floats, as the file keeps them */
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
function half(v) {                                      // to the nearest, ties to even
  f32[0] = v; const x = u32[0], sign = (x >>> 16) & 0x8000, e = (x >>> 23) & 255; let m = x & 0x7fffff;
  if (e === 255) return sign | 0x7c00 | (m ? 0x200 : 0);
  let k = e - 112; if (k >= 31) return sign | 0x7c00;
  if (k <= 0) { if (k < -10) return sign; m |= 0x800000; const s = 14 - k, r = m >>> s, rest = m & ((1 << s) - 1), mid = 1 << (s - 1); return sign | (r + (rest > mid || (rest === mid && r & 1) ? 1 : 0)); }
  const r = (k << 10) | (m >>> 13), rest = m & 0x1fff; return sign | (r + (rest > 0x1000 || (rest === 0x1000 && r & 1) ? 1 : 0));
}
let table = null;
function whole(h) {
  if (!table) {
    table = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) { const e = (i >> 10) & 31, m = i & 1023, v = e === 31 ? (m ? NaN : Infinity) : e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * (m / 1024); table[i] = i & 0x8000 ? -v : v; }
  }
  return table[h];
}

/* ---- one array: a line that says what it is, then its numbers */
function npy(descr, shape, body) {
  let head = `{'descr': '${descr}', 'fortran_order': False, 'shape': (${shape.join(", ")}${shape.length === 1 ? "," : ""}), }`;
  head += " ".repeat((64 - (10 + head.length + 1) % 64) % 64) + "\n";
  const out = new Uint8Array(10 + head.length + body.byteLength);
  out.set([0x93, 78, 85, 77, 80, 89, 1, 0, head.length & 255, head.length >> 8]); out.set(text(head), 10); out.set(new Uint8Array(body.buffer, body.byteOffset, body.byteLength), 10 + head.length);
  return out;
}
function array(b) {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength), long = b[6] > 1, n = long ? v.getUint32(8, true) : v.getUint16(8, true), at = (long ? 12 : 10) + n;
  const head = said(b.subarray(long ? 12 : 10, at)), descr = head.match(/'descr': '([^']+)'/)[1], shape = head.match(/'shape': \(([^)]*)\)/)[1].split(",").filter((s) => s.trim()).map(Number);
  return { descr, shape, bytes: b.slice(at) };          // a copy, so its numbers begin on a whole one
}

/* ---- the zip around them, nothing compressed */
let sums = null;
function crc(b) {
  if (!sums) { sums = new Uint32Array(256); for (let i = 0; i < 256; i++) { let c = i; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; sums[i] = c; } }
  let c = 0xffffffff; for (let i = 0; i < b.length; i++) c = sums[(c ^ b[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0;
}
function zip(files) {
  const parts = [], list = []; let at = 0;
  for (const [name, body] of Object.entries(files)) {
    const n = text(name), h = new DataView(new ArrayBuffer(30)), c = new DataView(new ArrayBuffer(46)), sum = crc(body);
    h.setUint32(0, 0x04034b50, true); h.setUint16(4, 20, true); h.setUint16(12, 0x21, true); h.setUint32(14, sum, true); h.setUint32(18, body.length, true); h.setUint32(22, body.length, true); h.setUint16(26, n.length, true);
    c.setUint32(0, 0x02014b50, true); c.setUint16(4, 20, true); c.setUint16(6, 20, true); c.setUint16(14, 0x21, true); c.setUint32(16, sum, true); c.setUint32(20, body.length, true); c.setUint32(24, body.length, true); c.setUint16(28, n.length, true); c.setUint32(42, at, true);
    parts.push(h, n, body); list.push(c, n); at += 30 + n.length + body.length;
  }
  const size = list.reduce((s, x) => s + x.byteLength, 0), e = new DataView(new ArrayBuffer(22)), k = list.length / 2;
  e.setUint32(0, 0x06054b50, true); e.setUint16(8, k, true); e.setUint16(10, k, true); e.setUint32(12, size, true); e.setUint32(16, at, true);
  return new Blob([...parts, ...list, e], { type: "application/octet-stream" });
}
async function unzip(b) {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength), out = {}; let e = b.length - 22;
  while (e >= 0 && v.getUint32(e, true) !== 0x06054b50) e--;
  if (e < 0) throw new Error("not a .npz");
  let at = v.getUint32(e + 16, true);
  for (let i = v.getUint16(e + 10, true); i > 0; i--) {
    const how = v.getUint16(at + 10, true), size = v.getUint32(at + 20, true), n = v.getUint16(at + 28, true), from = v.getUint32(at + 42, true), name = said(b.subarray(at + 46, at + 46 + n));
    const body = from + 30 + v.getUint16(from + 26, true) + v.getUint16(from + 28, true); let data = b.subarray(body, body + size);
    if (how === 8) data = new Uint8Array(await new Response(new Blob([data]).stream().pipeThrough(new DecompressionStream("deflate-raw"))).arrayBuffer());
    out[name] = data; at += 46 + n + v.getUint16(at + 30, true) + v.getUint16(at + 32, true);
  }
  return out;
}

/** The file of ``{info, what, texture}``: a plain object and two (k x 384) Float32Arrays. */
export function write({ info, what, texture }) {
  const s = JSON.stringify(info), rows = (a) => npy("<f2", [a.length / 384, 384], Uint16Array.from(a, half));
  return zip({ "info.npy": npy(`<U${s.length}`, [], Uint32Array.from(s, (c) => c.charCodeAt(0))), "what.npy": rows(what), "texture.npy": rows(texture) });
}
/** The same of a file, whoever wrote it. */
export async function read(file) {
  const f = await unzip(new Uint8Array(await file.arrayBuffer())), names = ["info.npy", "what.npy", "texture.npy"];
  if (names.some((n) => !f[n])) throw new Error("not an inspector's .npz");
  const [info, ...banks] = names.map((n) => array(f[n]));
  const numbers = ({ descr, shape, bytes }) => { if (shape[1] !== 384) throw new Error("not an inspector's .npz"); return descr === "<f4" ? new Float32Array(bytes.buffer) : Float32Array.from(new Uint16Array(bytes.buffer), whole); };
  return { info: JSON.parse(Array.from(new Uint32Array(info.bytes.buffer), (c) => String.fromCodePoint(c)).join("")), what: numbers(banks[0]), texture: numbers(banks[1]) };
}
