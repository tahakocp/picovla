# Changelog

## 0.6.3 (2026-12-13)

- The matmul kernel works on 3 rows x 4 outputs per tile (2 x 4 for the last rows), so each weight vector it loads is used three times instead of two. Same summation order per output, so results do not change.
- im2col runs in wasm and the whole conv stack stays in wasm memory: the image is copied in once and only the last feature map comes out. Before, the JS im2col plus copying each cols matrix into wasm was about 11% of a chunk.
- Median ms per chunk, same VM, back to back with 0.6.2: node 24 (120 reps, 3 alternating runs) L1 8.6 to 8.0, flow 10 steps 9.4 to 8.5; headless Chrome e2e (2 runs) L1 10-11 to 9, flow 10 steps 11 to 10-11, done counts unchanged (8/12, 9/12).
- Outputs are bit-identical to 0.6.2 for both backends (400 chunks wasm, 100 chunks JS fallback).

## 0.6.2 (2026-12-13)

- Transformer blocks run inside wasm memory: the sequence is copied in once and out once, layer norm and residual adds are SIMD functions in the module, and the kernel takes row strides so attention reads each head straight from qkv and writes straight into its output columns (only V is transposed, in wasm). Convs keep activations pixel-major, which drops the transpose after each conv.
- Median ms per chunk, same VM, back to back with 0.6.1: node 24 (120 reps, 3 alternating runs) L1 9.7 to 8.6, flow 10 steps 10.5 to 9.3; headless Chrome e2e L1 12 to 10, flow 10 steps 13.5 to 11, done counts unchanged (8/12, 9/12). `docs/web_speed.json` also has the 0.6.1 and 0.6.2 profiles.
- Largest output difference vs 0.6.1 over 400 chunks: 4.5e-6 (wasm), 0 (JS fallback). Torch parity over 20 scenes: 1.1e-6 / 1.2e-6 (wasm), 5.4e-7 / 6.0e-7 (JS).

## 0.6.1 (2026-12-13)

- Attention softmax and all GELUs run in the wasm module, with a float32 SIMD exp (range reduction + degree-6 polynomial). Median ms per chunk, same VM, back to back with 0.6: node 24 (60 reps) L1 12.7 to 9.7, flow 10 steps 14.0 to 10.3; headless Chrome e2e L1 15 to 11, flow 10 steps 17 to 12. `docs/web_speed.json`.
- Largest output difference vs 0.6 over 400 chunks: 6.6e-6 (float32 exp instead of `Math.exp`). Torch parity within 4.8e-7 for both backends. The JS fallback is unchanged and bit-identical to 0.6.
- The e2e test replays fixed scenes (`SEED`, default 1) and seeds the flow noise, so its N/2 pass bar no longer depends on luck; with N=8 both heads and both backends get 6/8 on every run. `newScene(seed)` in the page and `opts.seed` in `predict` do the same for bug reports.

## 0.6.0 (2026-12-13)

- Browser forward pass about 4.5x faster: matmuls run in a hand-written WASM SIMD kernel (`web/matmul.wat`, 2x4 tile, f32x4), built by `npm run wasm` into `web/matmul_wasm.js`. Weights go into wasm memory once at load with rows padded to 4 floats. Linear layers, im2col convs and attention (Q K^T, P V) use it. GELU via exp instead of `Math.tanh`.
- Median ms per chunk, same VM, back to back with the 0.5 code: node 24 (60 reps) L1 63.1 to 12.7, flow 10 steps 68.7 to 14.0; headless Chrome e2e L1 67 to 15, flow 10 steps 73 to 17. `docs/web_speed.json`.
- Plain-JS fallback when WebAssembly SIMD is missing; `?js` in the demo URL, `BACKEND=js` for the bench and e2e. The fallback reproduces the 0.5 outputs bit for bit over 400 chunks; wasm vs 0.5: 5.7e-7. Parity tests vs torch now run both backends.

## 0.5.0 (2026-12-13)

- Browser forward pass 2.7x faster: `web/model.js` runs the convolutions as im2col + matmul, the matmul in 2x4 tiles, and attention over contiguous per-head K/V. Median ms per chunk, node 24, 60 reps, same VM, back to back: L1 171.8 to 63.8, flow 10 steps 182.6 to 68.5. Headless Chrome e2e: L1 171 to 67, flow 10 steps 186 to 72. Weights unchanged.
- Largest output difference vs the 0.4 code over 400 chunks: 3.5e-6. Parity vs torch: 3.0e-7 (L1), 4.8e-7 (flow). `docs/web_speed.json`.
- `--text glove`: frozen GloVe 50d word vectors plus one learned map instead of a per-word table, `wild` evaluation split with colour synonyms and unseen verbs, alias augmentation (`--alias-p`), `scripts/make_glove.py`. Wild success 28.3% to 39.3% (100 scenes per task), held-out phrasing 74.3% to 68.3%. Experimental, not in the browser demo. `docs/glove.json`.

## 0.4.0 (2026-12-12)

- Detour task (`picovla/detour.py`): the expert goes round an obstacle on a random side, so every scene has two right answers. Collects data, evaluates success / hit / stall and which side was taken, and measures how spread the sampled first chunks are.
- On 300 unseen scenes: L1 (2,000 steps) 98.3% success, goes left 31%; flow (5,000 steps, 5 Euler steps) 99.3%, goes left 53%, expert 51%. Flow at 2,000 steps: 14.0%. L1 at 5,000 steps: 96.0%, goes left 48%, so its 2,000-step side bias was mostly undertraining; it still picks the side per image instead of sampling it. L1 did not average the modes. Numbers in `docs/detour.json`.
- Flow head trained from scratch for the full 12,000 steps (`docs/heads.json`): 1 Euler step 79.8% / 80.3%, "next to" 64.5%, vs L1 78.8% / 75.5% / 50.0%. 5 and 10 steps are worse (72.3% and 71.2% on unseen phrasing). Not better than the shipped frozen-backbone flow head, so the browser weights are unchanged.
- `--hold-noise`: one flow noise draw per episode instead of per chunk.
- CI smoke-trains a flow head on the detour task.

## 0.3.0 (2026-12-07)

- Flow head in the browser: `web/model.js` samples the 8x2 chunk with the same 3-layer MLP and Euler steps as `FlowHead`; the backbone runs once. Demo has an L1 / flow 1, 5, 10 steps selector.
- `export.py --only flow.` writes just the head (`web/flow.bin`, 0.4 MB); the backbone is shared with `web/model.bin`. `load_web(..., flow=)` loads the pair back into PyTorch.
- Parity test for the flow head vs torch with fixed noise at 1, 5 and 10 steps. Largest difference over 40 scenes: 1.0e-6.
- `scripts/bench_web.mjs`: median ms per chunk in node 24, L1 151.9, flow 1/5/10 steps 150.9/158.8/163.0. Headless Chrome: 157 / 153 / 162 / 161.
- CI runs the browser e2e with both heads.

## 0.2.0 (2026-11-25)

- Flow-matching action head (`--head flow`, `--flow-steps`): a 3-layer MLP that integrates a rectified flow over the 8x2 chunk; the transformer runs once per chunk. 1,005,890 parameters with the flow head.
- `train.py --init web/model --freeze` trains only the head on top of existing weights.
- Head comparison on the 600 evaluation scenes (`docs/heads.json`): flow on the frozen L1 backbone 81.0% / 80.2% (1 step) vs L1 78.8% / 75.5%; from scratch at 2,400 steps L1 20.3% vs flow 9.2%.
- `scripts/bench_heads.py`: CPU time per chunk, L1 2.29 ms, flow 2.41 ms (1 step) to 3.05 ms (10 steps).
- Tests for the flow head; CI smoke-trains both heads. Pages workflow split into build and deploy jobs with timeouts.
- The browser demo is unchanged and still runs the L1 head.

## 0.1.0 (2026-11-21)

- First release: 2D tabletop sim, scripted expert with DART data, 0.9M-parameter policy with an L1 chunk head, closed-loop evaluation, browser demo with a JS port of the sim and the forward pass.
