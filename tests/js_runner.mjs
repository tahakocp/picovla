// Reads cases from stdin, replays them with web/sim.js (and web/model.js), prints JSON.
import { readFileSync } from "node:fs";
import { Env, render } from "../web/sim.js";
import { loadModel, loadFlow, predict, tokenize, setBackend } from "../web/model.js";

const input = JSON.parse(readFileSync(0, "utf8"));
const backend = setBackend(input.backend || "wasm");
const out = { sim: [], model: [], backend };
for (const c of input.sim) {
  const env = new Env(c.blocks, c.tip, c.task);
  const succ = c.actions.map((a) => env.step(a));
  out.sim.push({ blocks: env.blocks, tip: env.tip, succ, img: Array.from(render(env)) });
}
if (input.model) {
  const fileFetch = async (p) => ({ json: async () => JSON.parse(readFileSync(p, "utf8")), arrayBuffer: async () => { const b = readFileSync(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); } });
  const m = await loadModel(input.model.path, fileFetch);
  if (input.model.flow) await loadFlow(m, input.model.flow, fileFetch);
  for (const c of input.model.cases) {
    const opts = c.head === "flow" ? { head: "flow", steps: c.steps, noise: Float32Array.from(c.noise) } : {};
    out.model.push({ tok: tokenize(m.meta, c.text), act: predict(m, Uint8Array.from(c.img), tokenize(m.meta, c.text), c.state, opts) });
  }
}
process.stdout.write(JSON.stringify(out));
