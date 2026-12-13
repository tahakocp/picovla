// The PicoVLA forward pass in plain JavaScript, no ML library.
// Mirrors picovla/model.py; tests/test_parity.py compares the outputs.
// Matmuls run in a small WASM SIMD kernel (web/matmul.wat) when the runtime has
// SIMD; otherwise, or after setBackend("js"), the plain-JS loops below are used.
import { matmulWasm } from "./matmul_wasm.js";

// One wasm memory for all loaded models: weights are copied in once at load time
// (rows zero-padded to a multiple of 4 floats), activations go above them per call.
const wasm = (() => {
  try {
    const bytes = Uint8Array.from(atob(matmulWasm), (c) => c.charCodeAt(0));
    if (!WebAssembly.validate(bytes)) return null;
    const { exports } = new WebAssembly.Instance(new WebAssembly.Module(bytes));
    return { ...exports, top: 16, at: new WeakMap() };
  } catch {
    return null;
  }
})();
let useWasm = !!wasm;

// "wasm" or "js"; returns the backend actually in use.
export function setBackend(name) {
  useWasm = name === "wasm" && !!wasm;
  return backend();
}
export const backend = () => (useWasm ? "wasm" : "js");

function wasmAlloc(bytes) {
  const p = wasm.top, need = p + bytes - wasm.mem.buffer.byteLength;
  if (need > 0) wasm.mem.grow(Math.ceil(need / 65536));
  return p;
}

function wasmAddTensors(meta, W) {
  if (!wasm) return;
  for (const [k, t] of Object.entries(meta.tensors)) {
    const rows = t.shape.length > 1 ? t.shape[0] : 1, n = W[k].length / rows, n4 = (n + 3) & ~3;
    const p = wasmAlloc(rows * n4 * 4);
    wasm.top = p + rows * n4 * 4;
    const F = new Float32Array(wasm.mem.buffer);
    for (let r = 0; r < rows; r++) F.set(W[k].subarray(r * n, (r + 1) * n), p / 4 + r * n4);
    wasm.at.set(W[k], p);
  }
}

async function loadTensors(base, fetchFn) {
  const meta = await (await fetchFn(base + ".json")).json();
  const buf = await (await fetchFn(base + ".bin")).arrayBuffer();
  const all = new Float32Array(buf);
  const W = {};
  for (const [k, t] of Object.entries(meta.tensors)) {
    const n = t.shape.reduce((a, b) => a * b, 1);
    W[k] = all.subarray(t.offset, t.offset + n);
  }
  wasmAddTensors(meta, W);
  return { meta, W };
}

export async function loadModel(base, fetchFn = fetch) {
  const { meta, W } = await loadTensors(base, fetchFn);
  return { meta, W, d: meta.tensors["img_pos"].shape[1], layers: Object.keys(meta.tensors).filter((k) => /^blocks\.\d+\.ln1\.weight$/.test(k)).length };
}

// Adds the flow head (flow.* tensors only) to a loaded model; the backbone is shared.
export async function loadFlow(model, base, fetchFn = fetch) {
  const { W } = await loadTensors(base, fetchFn);
  Object.assign(model.W, W);
  model.hasFlow = true;
  return model;
}

export function tokenize(meta, text) {
  const words = (text.toLowerCase().match(/[a-z]+/g) || []).slice(0, meta.max_len);
  const ids = words.map((w) => { const i = meta.vocab.indexOf(w); return i < 0 ? 1 : i; });
  while (ids.length < meta.max_len) ids.push(0);
  return ids;
}

// tanh-approximate GELU, written as x / (1 + exp(-2u)) because Math.tanh is slow in V8
const gelu = (x) => x / (1 + Math.exp(-1.5957691216057308 * (x + 0.044715 * x * x * x)));

// Convolution as im2col + the blocked matmul below. Padding cells stay 0 in cols.
// x and the result are pixel-major (S*S rows of C channels), so the matmul output
// is already the next layer's input and no transpose is needed.
function conv(x, C, S, w, b, O, k, stride, pad) {
  const So = Math.floor((S + 2 * pad - k) / stride) + 1, P = So * So, n = C * k * k;
  const cols = new Float32Array(P * n);
  for (let i = 0; i < So; i++) {
    for (let j = 0; j < So; j++) {
      const row = (i * So + j) * n;
      for (let c = 0; c < C; c++) {
        for (let ki = 0; ki < k; ki++) {
          const r = i * stride + ki - pad;
          if (r < 0 || r >= S) continue;
          const xo = r * S * C + c, co = row + (c * k + ki) * k;
          for (let kj = 0; kj < k; kj++) {
            const q = j * stride + kj - pad;
            if (q >= 0 && q < S) cols[co + kj] = x[xo + q * C];
          }
        }
      }
    }
  }
  return [linear(cols, P, n, w, b, O, true), So]; // (P, O), GELU applied
}

// The whole conv stack inside wasm memory: the image goes in once, im2col, matmul
// and GELU run there, and only the last feature map comes back out.
function convsWasm(W, x, S, convs) {
  let C = 3, need = x.length;
  const plan = convs.map(([O, k, pad], i) => {
    const So = Math.floor((S + 2 * pad - k) / 2) + 1, n4 = (C * k * k + 3) & ~3, l = { C, S, O, k, pad, So, n4, i };
    need += So * So * n4 + So * So * O;
    C = O; S = So;
    return l;
  });
  let xp = wasmAlloc(need * 4);
  new Float32Array(wasm.mem.buffer).set(x, xp / 4);
  let top = xp + x.length * 4;
  for (const l of plan) {
    const cols = top, yp = cols + l.So * l.So * l.n4 * 4;
    wasm.im2col(xp, l.C, l.S, l.k, 2, l.pad, l.So, cols, l.n4 * 4);
    wasm.mm(cols, l.So * l.So, l.n4, wasm.at.get(W[`conv.${l.i}.weight`]), wasm.at.get(W[`conv.${l.i}.bias`]), l.O, yp);
    wasm.gelu(yp, l.So * l.So * l.O);
    xp = yp; top = yp + l.So * l.So * l.O * 4;
  }
  const last = plan[plan.length - 1];
  return [new Float32Array(wasm.mem.buffer).slice(xp / 4, xp / 4 + last.So * last.So * last.O), last.So];
}

// x: T rows of n -> T rows of m, w is (m, n) like torch.nn.Linear; act: apply GELU.
function linear(x, T, n, w, b, m, act = false) {
  const wp = useWasm && wasm.at.get(w), bp = useWasm && b && wasm.at.get(b);
  if (wp && bp) return linearWasm(x, T, n, wp, bp, m, act);
  const y = linearJs(x, T, n, w, b, m);
  if (act) for (let i = 0; i < y.length; i++) y[i] = gelu(y[i]);
  return y;
}

function linearWasm(x, T, n, wp, bp, m, act) {
  const n4 = (n + 3) & ~3, xp = wasmAlloc(T * n4 * 4 + T * m * 4), yp = xp + T * n4 * 4;
  const F = new Float32Array(wasm.mem.buffer);
  if (n === n4) F.set(x.subarray(0, T * n), xp / 4);
  else {
    F.fill(0, xp / 4, yp / 4);
    for (let t = 0; t < T; t++) F.set(x.subarray(t * n, (t + 1) * n), xp / 4 + t * n4);
  }
  wasm.mm(xp, T, n4, wp, bp, m, yp);
  if (act) wasm.gelu(yp, T * m);
  return F.slice(yp / 4, yp / 4 + T * m);
}

// Blocked 2 rows x 4 outputs: each loaded x and w value is used several times.
function linearJs(x, T, n, w, b, m) {
  const y = new Float32Array(T * m);
  const m4 = m & ~3;
  let t = 0;
  for (; t + 1 < T; t += 2) {
    const x0 = t * n, x1 = x0 + n;
    let o = 0;
    for (; o < m4; o += 4) {
      const w0 = o * n, w1 = w0 + n, w2 = w1 + n, w3 = w2 + n;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
      for (let i = 0; i < n; i++) {
        const u = x[x0 + i], v = x[x1 + i];
        const p0 = w[w0 + i], p1 = w[w1 + i], p2 = w[w2 + i], p3 = w[w3 + i];
        a0 += p0 * u; a1 += p1 * u; a2 += p2 * u; a3 += p3 * u;
        c0 += p0 * v; c1 += p1 * v; c2 += p2 * v; c3 += p3 * v;
      }
      const b0 = b ? b[o] : 0, b1 = b ? b[o + 1] : 0, b2 = b ? b[o + 2] : 0, b3 = b ? b[o + 3] : 0;
      const y0 = t * m + o, y1 = y0 + m;
      y[y0] = a0 + b0; y[y0 + 1] = a1 + b1; y[y0 + 2] = a2 + b2; y[y0 + 3] = a3 + b3;
      y[y1] = c0 + b0; y[y1 + 1] = c1 + b1; y[y1 + 2] = c2 + b2; y[y1 + 3] = c3 + b3;
    }
    for (; o < m; o++) {
      let a = b ? b[o] : 0, c = a;
      const wo = o * n;
      for (let i = 0; i < n; i++) { a += w[wo + i] * x[x0 + i]; c += w[wo + i] * x[x1 + i]; }
      y[t * m + o] = a; y[(t + 1) * m + o] = c;
    }
  }
  for (; t < T; t++) {
    for (let o = 0; o < m; o++) {
      let s = b ? b[o] : 0;
      const wo = o * n, xo = t * n;
      for (let i = 0; i < n; i++) s += w[wo + i] * x[xo + i];
      y[t * m + o] = s;
    }
  }
  return y;
}

function layerNorm(x, T, d, g, b) {
  const y = new Float32Array(T * d);
  for (let t = 0; t < T; t++) {
    let mu = 0, v = 0;
    for (let i = 0; i < d; i++) mu += x[t * d + i];
    mu /= d;
    for (let i = 0; i < d; i++) v += (x[t * d + i] - mu) ** 2;
    const inv = 1 / Math.sqrt(v / d + 1e-5);
    for (let i = 0; i < d; i++) y[t * d + i] = (x[t * d + i] - mu) * inv * g[i] + b[i];
  }
  return y;
}

function block(W, p, x, T, d, heads, pad) {
  const qkv = linear(layerNorm(x, T, d, W[p + "ln1.weight"], W[p + "ln1.bias"]), T, d, W[p + "qkv.weight"], W[p + "qkv.bias"], 3 * d);
  const out = attentionJs(qkv, T, d, heads, pad);
  const a = linear(out, T, d, W[p + "proj.weight"], W[p + "proj.bias"], d);
  for (let i = 0; i < T * d; i++) x[i] += a[i];
  const h1 = linear(layerNorm(x, T, d, W[p + "ln2.weight"], W[p + "ln2.bias"]), T, d, W[p + "fc1.weight"], W[p + "fc1.bias"], 4 * d, true);
  const h2 = linear(h1, T, 4 * d, W[p + "fc2.weight"], W[p + "fc2.bias"], d);
  for (let i = 0; i < T * d; i++) x[i] += h2[i];
}

// All transformer blocks inside wasm memory: seq is copied in once and out once,
// layer norm, residual adds and per-head reads happen there too. Q K^T reads the
// head's columns straight out of qkv (strided kernel), P V writes into its columns.
function blocksWasm(W, layers, seq, T, d, heads, pad) {
  const hd = d / heads, T4 = (T + 3) & ~3, scale = 1 / Math.sqrt(hd), at = (k) => wasm.at.get(W[k]);
  const sizes = { x: T * d, h: T * d, qkv: 3 * T * d, att: T * d, tmp: T * d, f1: 4 * T * d, S: T * T4, Vt: hd * T4, zero: Math.max(T4, hd), mask: T4 };
  const base = wasmAlloc(Object.values(sizes).reduce((a, n) => a + n, 0) * 4), p = {};
  let off = base;
  for (const [k, n] of Object.entries(sizes)) { p[k] = off; off += n * 4; }
  const F = new Float32Array(wasm.mem.buffer);
  F.fill(0, base / 4, off / 4); // zero bias and the T..T4 padding of S and Vt
  F.set(seq, p.x / 4);
  for (let j = 0; j < T; j++) F[p.mask / 4 + j] = pad[j] ? -1e9 : 0;
  const qs = 3 * d * 4;
  for (let l = 0; l < layers; l++) {
    const k = `blocks.${l}.`;
    wasm.ln(p.x, T, d, at(k + "ln1.weight"), at(k + "ln1.bias"), p.h);
    wasm.mm(p.h, T, d, at(k + "qkv.weight"), at(k + "qkv.bias"), 3 * d, p.qkv);
    for (let h = 0; h < heads; h++) {
      const q = p.qkv + h * hd * 4;
      wasm.mms(q, qs, T, hd, q + d * 4, qs, p.zero, T, p.S, T4 * 4);
      wasm.softmax(p.S, T, T, scale, p.mask, T4 * 4);
      wasm.tr(q + 2 * d * 4, qs, T, hd, p.Vt, T4 * 4);
      wasm.mms(p.S, T4 * 4, T, T4, p.Vt, T4 * 4, p.zero, hd, p.att + h * hd * 4, d * 4);
    }
    wasm.mm(p.att, T, d, at(k + "proj.weight"), at(k + "proj.bias"), d, p.tmp);
    wasm.add(p.x, p.tmp, T * d);
    wasm.ln(p.x, T, d, at(k + "ln2.weight"), at(k + "ln2.bias"), p.h);
    wasm.mm(p.h, T, d, at(k + "fc1.weight"), at(k + "fc1.bias"), 4 * d, p.f1);
    wasm.gelu(p.f1, 4 * T * d);
    wasm.mm(p.f1, T, 4 * d, at(k + "fc2.weight"), at(k + "fc2.bias"), d, p.tmp);
    wasm.add(p.x, p.tmp, T * d);
  }
  seq.set(F.subarray(p.x / 4, p.x / 4 + T * d));
}

function attentionJs(qkv, T, d, heads, pad) {
  const hd = d / heads;
  const out = new Float32Array(T * d);
  const sc = new Float32Array(T), K = new Float32Array(T * hd), V = new Float32Array(T * hd);
  const scale = 1 / Math.sqrt(hd);
  for (let h = 0; h < heads; h++) {
    // copy this head's keys and values into contiguous (T, hd) blocks
    for (let j = 0; j < T; j++) {
      const r = j * 3 * d + h * hd;
      for (let e = 0; e < hd; e++) { K[j * hd + e] = qkv[r + d + e]; V[j * hd + e] = qkv[r + 2 * d + e]; }
    }
    for (let i = 0; i < T; i++) {
      const qo = i * 3 * d + h * hd;
      let mx = -Infinity;
      for (let j = 0; j < T; j++) {
        let s = -1e9;
        if (!pad[j]) {
          s = 0;
          const ko = j * hd;
          for (let e = 0; e < hd; e++) s += qkv[qo + e] * K[ko + e];
          s *= scale;
        }
        sc[j] = s;
        if (s > mx) mx = s;
      }
      let z = 0;
      for (let j = 0; j < T; j++) { sc[j] = Math.exp(sc[j] - mx); z += sc[j]; }
      const oo = i * d + h * hd;
      for (let j = 0; j < T; j++) {
        const p = sc[j] / z, vo = j * hd;
        if (p === 0) continue;
        for (let e = 0; e < hd; e++) out[oo + e] += p * V[vo + e];
      }
    }
  }
  return out;
}

// img: Uint8Array 64*64*3 (HWC), tok: int[max_len], state: [x, y] -> H actions [[ax, ay], ...]
// opts: { head: "l1" | "flow", steps, noise: Float32Array(H*2) or seed for gaussian() }; flow needs loadFlow() first.
export function predict(model, img, tok, state, opts = {}, heads = 4) {
  const { W, d, meta } = model;
  const H = meta.chunk, L = meta.max_len;
  let S = 64, x = new Float32Array(3 * S * S);
  for (let i = 0; i < S * S * 3; i++) x[i] = img[i] / 255 - 0.5;
  const convs = [[32, 5, 2], [64, 3, 1], [d, 3, 1]];
  let C = 3;
  if (useWasm && convs.every((_, i) => wasm.at.get(W[`conv.${i}.weight`]))) [x, S] = convsWasm(W, x, S, convs);
  else convs.forEach(([O, k, pad], i) => {
    [x, S] = conv(x, C, S, W[`conv.${i}.weight`], W[`conv.${i}.bias`], O, k, 2, pad);
    C = O;
  });
  const P = S * S, T = P + L + 1 + H;
  const seq = new Float32Array(T * d);
  for (let p = 0; p < P; p++) for (let e = 0; e < d; e++) seq[p * d + e] = x[p * d + e] + W.img_pos[p * d + e];
  for (let t = 0; t < L; t++) for (let e = 0; e < d; e++) seq[(P + t) * d + e] = W["word.weight"][tok[t] * d + e] + W.word_pos[t * d + e];
  const st = linear(Float32Array.from(state), 1, 2, W["state.weight"], W["state.bias"], d);
  seq.set(st, (P + L) * d);
  for (let h = 0; h < H; h++) for (let e = 0; e < d; e++) seq[(P + L + 1 + h) * d + e] = W.query[h * d + e];
  const pad = new Uint8Array(T);
  for (let t = 0; t < L; t++) pad[P + t] = tok[t] === 0 ? 1 : 0;
  if (useWasm && d % 4 === 0 && (d / heads) % 4 === 0) blocksWasm(W, model.layers, seq, T, d, heads, pad);
  else for (let l = 0; l < model.layers; l++) block(W, `blocks.${l}.`, seq, T, d, heads, pad);
  const q = layerNorm(seq.subarray((T - H) * d), H, d, W["ln.weight"], W["ln.bias"]);
  const y = opts.head === "flow" ? flowSample(W, q, H, d, opts.steps ?? 10, opts.noise ?? (opts.seed != null ? gaussian(H * 2, opts.seed) : null)) : linear(q, H, d, W["head.weight"], W["head.bias"], 2);
  const out = [];
  for (let h = 0; h < H; h++) out.push([y[2 * h], y[2 * h + 1]]);
  return out;
}

// Box-Muller with a seeded LCG, so a run can be replayed; torch.randn is used in Python.
export function gaussian(n, seed = Date.now()) {
  let s = seed >>> 0;
  const u = () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) + 1) / 4294967297;
  const z = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const r = Math.sqrt(-2 * Math.log(u())), a = 2 * Math.PI * u();
    z[i] = r * Math.cos(a);
    if (i + 1 < n) z[i + 1] = r * Math.sin(a);
  }
  return z;
}

// FlowHead.sample: Euler steps from noise (t=0) to actions (t=1). Only this MLP runs per step.
function flowSample(W, q, H, d, steps, noise) {
  const x = Float32Array.from(noise ?? gaussian(H * 2));
  const hid = W["flow.mid.bias"].length, n = d + 2 + 16;
  const inp = new Float32Array(H * n);
  for (let h = 0; h < H; h++) inp.set(q.subarray(h * d, (h + 1) * d), h * n);
  for (let i = 0; i < steps; i++) {
    const t = i / steps;
    for (let h = 0; h < H; h++) {
      const o = h * n + d;
      inp[o] = x[2 * h]; inp[o + 1] = x[2 * h + 1];
      for (let k = 0; k < 8; k++) {
        // same float32 rounding as torch: t * k first, then * pi
        const f = Math.fround(Math.fround(Math.fround(t) * (k + 1)) * Math.fround(Math.PI));
        inp[o + 2 + k] = Math.sin(f);
        inp[o + 10 + k] = Math.cos(f);
      }
    }
    const z = linear(inp, H, n, W["flow.inp.weight"], W["flow.inp.bias"], hid, true);
    const z2 = linear(z, H, hid, W["flow.mid.weight"], W["flow.mid.bias"], hid, true);
    const v = linear(z2, H, hid, W["flow.out.weight"], W["flow.out.bias"], 2);
    for (let j = 0; j < 2 * H; j++) x[j] += v[j] / steps;
  }
  return x;
}
