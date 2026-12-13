// Time per chunk for web/model.js in node: L1 head vs flow head at 1/5/10 steps.
// node scripts/bench_web.mjs [reps]   (BACKEND=js for the plain-JS matmul)
import { readFileSync } from "node:fs";
import { Env, render } from "../web/sim.js";
import { loadModel, loadFlow, predict, tokenize, gaussian, setBackend } from "../web/model.js";

const fileFetch = async (p) => ({ json: async () => JSON.parse(readFileSync(p, "utf8")), arrayBuffer: async () => { const b = readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); } });
const m = await loadFlow(await loadModel("web/model", fileFetch), "web/flow", fileFetch);
const backend = setBackend(process.env.BACKEND || "wasm");
const reps = Number(process.argv[2] || 40);
const env = Env.random();
const img = render(env), tok = tokenize(m.meta, "push the red block left");
const runs = [["l1", {}], ["flow 1", { head: "flow", steps: 1 }], ["flow 5", { head: "flow", steps: 5 }], ["flow 10", { head: "flow", steps: 10 }]];
for (const [, o] of runs) for (let i = 0; i < 5; i++) predict(m, img, tok, env.tip, { ...o, noise: gaussian(16, i) });
const res = {};
for (const [name, o] of runs) {
  const ms = [];
  for (let i = 0; i < reps; i++) {
    const noise = gaussian(16, i);
    const t0 = performance.now();
    predict(m, img, tok, env.tip, { ...o, noise });
    ms.push(performance.now() - t0);
  }
  ms.sort((a, b) => a - b);
  res[name] = +ms[ms.length >> 1].toFixed(2);
}
console.log(JSON.stringify({ node: process.version, backend, reps, median_ms: res }));
