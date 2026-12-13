# picovla

A vision-language-action robot policy written from scratch in about 530 lines of PyTorch. It looks at a 64x64 picture, reads an English instruction and moves a two-link arm, with either an L1 or a flow-matching action head. It trains in 40 minutes on a CPU, and the same weights, both heads, run in your browser in JavaScript, with the matmuls in a 1 KB hand-written WASM SIMD kernel (plain-JS fallback).

**[Try it in the browser](https://tahakocp.github.io/picovla/)** (4.0 MB, no install, nothing leaves the page; switch between the L1 and flow heads)

![four unseen scenes, one instruction each](docs/demo.gif)

None of these scenes were in the training data, and "shove the green block up" is a phrasing it never saw. The bottom-right one fails, which is close to the real rate: the table below has the numbers.

```bash
git clone https://github.com/tahakocp/picovla && cd picovla
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu   # CPU torch is enough
python -m picovla.evaluate --ablate      # score the shipped weights, ~30 s
```

## What it does, measured

200 fixed random scenes per task, none of them in the training data. Success means the task check in `sim.py` passed within 120 steps.

| task | example | trained phrasing | unseen phrasing | scripted expert |
|---|---|---|---|---|
| touch | "touch the red block" | 100% | 97.5% | 100% |
| push | "push the blue block left" | 78.0% | 79.0% | 100% |
| toward | "move green next to yellow" | 58.5% | 50.0% | 100% |
| all | | 78.8% | 75.5% | 100% |

Does it actually read the words? Same 200 scenes per task, but the instruction names a different block:

| task | still does the original task | does what the new words say |
|---|---|---|
| touch | 30.5% | 100% |
| push | 0.0% | 79.5% |
| toward | 4.0% | 61.0% |

So the instruction changes the behaviour, and the policy follows the new one about as well as the original. Touch counts as soon as the fingertip comes close, so brushing past the original block on the way to the new one also scores; that is where the 30.5% comes from.

![same scene, three instructions](docs/same-scene.gif)

Numbers come from `docs/eval.json`, produced by `python -m picovla.evaluate --ablate --expert --out docs/eval.json`. Every scene, task and phrase comes from a fixed seed, so you should get the same table.

| | |
|---|---|
| parameters | 902,210 (L1 head), 1,005,890 (flow head) |
| demonstrations | 3,000 episodes, 96,552 frames, collected in 27 s |
| training | 12,000 steps, batch 128, 2,388 s on an 8-vCPU Xeon cloud VM, no GPU |
| browser | 9 ms median per chunk in headless Chrome on the same VM (L1), 10-11 ms with 10 flow steps; one chunk per 4 steps (0.6.3; 10 / 11 ms in 0.6.2, 12 / 13.5 ms in 0.6.1, 15 / 17 ms in 0.6, 67 / 72 ms in 0.5, 157 / 161 ms in 0.3) |
| Python core | 532 non-blank, non-comment lines in `picovla/` (466 before the flow head) |
| JS forward pass | 334 lines in `web/model.js` with both heads, plus a 274-line WASM text module (`web/matmul.wat`), no ML library |

## Two action heads, same backbone

New in 0.2: a flow-matching head (as in pi0) next to the original L1 head (as in ACT). Pick one with `--head flow`. It is a 3-layer MLP that turns noise into the 8x2 action chunk in a few Euler steps; the transformer still runs once per chunk, so only the MLP repeats.

Success on the same 200 unseen scenes per task as above:

| head | training | trained phrasing | unseen phrasing | "next to", unseen | CPU per chunk |
|---|---|---|---|---|---|
| L1 (shipped) | 12,000 steps | 78.8% | 75.5% | 50.0% | 2.29 ms |
| flow, 10 steps | L1 backbone frozen, 1,500 head-only steps (102 s) | 79.2% | 76.7% | 55.5% | 3.05 ms |
| flow, 5 steps | same weights | 80.8% | 75.8% | 50.5% | 2.67 ms |
| flow, 1 step | same weights | 81.0% | 80.2% | 62.0% | 2.41 ms |
| flow, 1 step | from scratch, 12,000 steps (2,750 s) | 79.8% | 80.3% | 64.5% | 2.41 ms |
| flow, 5 steps | same weights | 75.5% | 72.3% | 49.5% | 2.67 ms |
| flow, 10 steps | same weights | 72.8% | 71.2% | 49.0% | 3.05 ms |
| L1 | from scratch, 2,400 steps | 20.3% | 30.0% | 13.0% | |
| flow, 10 steps | from scratch, 2,400 steps | 9.2% | 11.8% | 1.0% | |

What I take from it:

- On a trained backbone the flow head is at least as good as L1. The 1-step row is the best, but with 200 scenes per task one standard error is about 3 points per task, so only the "next to" gain (50% to 62%) is clearly more than noise.
- Trained from scratch on a short budget, flow is behind: it learns slower than L1 here (2,400 steps: 9.2% vs 20.3%).
- With the full 12,000 steps from scratch (new in 0.4), flow with 1 Euler step matches L1 on trained phrasing (79.8% vs 78.8%) and is ahead on unseen phrasing (80.3% vs 75.5%) and "next to" (64.5% vs 50.0%). More Euler steps make it worse: 5 steps 72.3%, 10 steps 71.2% on unseen phrasing, below L1. At time 0 the noise says nothing about the target, so one Euler step returns roughly the mean action for the scene, which is what an MSE head would predict and is the right answer when the expert is deterministic. My guess is that the extra steps only add sampling spread the task cannot use. One seed per row.
- The from-scratch flow head is not better than the shipped one (frozen L1 backbone, 1 step: 81.0% / 80.2% / 62.0%), so the browser keeps the 0.3 weights.
- The expert is deterministic, so there is no multimodal action distribution for flow matching to model. The benefit pi0 reports comes from data with several valid ways to do a task, which this toy does not have.

CPU per chunk is batch 1, one thread, median of 50 (`python scripts/bench_heads.py`). All rows are in `docs/heads.json`.

### In the browser (0.3, faster in 0.5, 0.6, 0.6.1, 0.6.2 and 0.6.3)

The demo has a head selector: L1, or flow with 1, 5 or 10 steps. The flow head ships as a separate 0.4 MB file (`web/flow.bin`, only the `flow.*` tensors) because its backbone is the L1 one, bit for bit. Each chunk draws fresh noise.

Median ms per chunk for `web/model.js`, same 8-vCPU VM. The 0.3 rows were measured on 2026-12-07; the 0.4 and 0.5 rows back to back on 2026-12-13, the 0.6 rows back to back with a second 0.5 run later that day, the 0.6.1 rows back to back with 0.6 in the evening, the 0.6.2 rows back to back with 0.6.1 later, and the 0.6.3 rows back to back with 0.6.2 (node: 120 reps, versions alternated 3 times, median of the 3 runs):

| | L1 | flow 1 | flow 5 | flow 10 |
|---|---|---|---|---|
| node 24, `node scripts/bench_web.mjs 60`, 0.3 | 151.9 | 150.9 | 158.8 | 163.0 |
| node 24, same command, 0.4 code | 171.8 | 172.3 | 176.1 | 182.6 |
| node 24, same command, 0.5 code | **63.8** | **63.4** | **65.8** | **68.5** |
| headless Chrome, `HEAD=... N=12 npm run e2e`, 0.4 code | 171 | | | 186 |
| headless Chrome, same, 0.5 code | **67** | | | **72** |
| node 24, same command, 0.5 code (second run) | 63.1 | 63.5 | 65.8 | 68.7 |
| node 24, same command, 0.6 code (wasm) | **12.7** | **12.9** | **13.4** | **14.0** |
| node 24, `BACKEND=js`, 0.6 code (fallback) | 61.7 | 62.0 | 63.9 | 66.9 |
| headless Chrome, 0.5 code (second run) | 67 | | | 73 |
| headless Chrome, 0.6 code (wasm) | **15** | | | **17** |
| headless Chrome, `BACKEND=js`, 0.6 code | 65 | | | 71 |
| node 24, same command, 0.6 code (third run) | 12.7 | 13.7 | 13.5 | 14.0 |
| node 24, same command, 0.6.1 code (wasm) | **9.7** | **9.7** | **10.0** | **10.3** |
| node 24, `BACKEND=js`, 0.6.1 code (fallback) | 61.4 | 61.9 | 64.1 | 66.8 |
| headless Chrome, 0.6 code (second run) | 15 | | | 17 |
| headless Chrome, 0.6.1 code (wasm) | **11** | | | **12** |
| node 24, 120 reps, 0.6.1 code (wasm, later run) | 9.7 | 9.8 | 10.1 | 10.5 |
| node 24, 120 reps, 0.6.2 code (wasm) | **8.6** | **8.7** | **8.9** | **9.3** |
| node 24, `BACKEND=js`, 0.6.2 code (fallback) | 62.7 | 62.5 | 64.3 | 67.2 |
| headless Chrome, 0.6.1 code (later run) | 12 | | | 13.5 |
| headless Chrome, 0.6.2 code (wasm) | **10** | | | **11** |
| node 24, 120 reps, 0.6.2 code (wasm, later run) | 8.6 | 8.7 | 9.0 | 9.4 |
| node 24, 120 reps, 0.6.3 code (wasm) | **8.0** | **7.8** | **8.1** | **8.5** |
| headless Chrome, 0.6.2 code (later run, 2 runs) | 10-11 | | | 11 |
| headless Chrome, 0.6.3 code (wasm, 2 runs) | **9** | | | **10-11** |

0.5 makes the plain-JS forward pass 2.7x faster without changing the weights or the maths:

- the convolutions build an im2col matrix once and go through the same matmul as the linear layers, instead of a 7-deep loop with bounds checks on every tap;
- the matmul computes a 2 rows x 4 outputs tile per pass, so each loaded input and weight is used 4 or 2 times;
- attention copies each head's keys and values into contiguous blocks before the score loop.

Outputs stay the same up to float rounding: over 200 seeded scenes x both heads (400 chunks) the largest difference between the 0.4 and 0.5 code is 3.5e-6, and the parity test against torch gives 3.0e-7 (L1) and 4.8e-7 (flow), tolerance 2e-4. The e2e success counts (9/12 and 8/12 vs 10/12 and 12/12) are not comparable: the e2e picks random scenes each run. Measured on one VM only; I have not timed it on a phone or another browser. Numbers in `docs/web_speed.json`.

0.6 moves the matmuls into WebAssembly, another 4.5x in Chrome and 5x in node:

- `web/matmul.wat` is one hand-written function, `y = x W^T + b` with 128-bit SIMD and the same 2x4 tile. `npm run wasm` compiles it (wabt) into `web/matmul_wasm.js` as base64, so the module loads synchronously and there is no extra fetch;
- the weights are copied into wasm memory once at load, each row zero-padded to a multiple of 4 floats, so the inner loop has no scalar tail (conv 1 has 75 inputs per output, the flow head 146);
- the linear layers, the im2col convs and, per head, the attention scores (Q K^T) and P V all go through it;
- GELU uses `x / (1 + exp(-2u))`, the same tanh approximation, because `Math.tanh` was 15% of the time.

If the runtime has no WebAssembly SIMD, `model.js` falls back to the 0.5 JS loops; `?js` in the demo URL forces them. The parity tests run against torch with both backends. Over the same 400 chunks the largest difference between the 0.5 code and 0.6 is 5.7e-7, and the JS fallback gives the 0.5 outputs bit for bit. Torch parity for the wasm path over 20 scenes: 3.9e-7 (L1), 4.8e-7 (flow). Again one VM only, plus the GitHub runner in CI; I have not timed a phone, Firefox or Safari.

In 0.6 the wasm kernel was about 43% of the 12.7 ms in node, softmax, head copies and residual adds about 26%, GELU 12%, im2col 8%. 0.6.1 moves the attention softmax and every GELU (conv, MLP, flow head) into the same wasm module. Wasm has no `exp`, so the module has its own on 4 lanes: `x = n ln2 + r`, a degree-6 polynomial for `e^r`, `2^n` written straight into the exponent bits, 0 below -87. That takes node from 12.7 to 9.7 ms (L1) and 14.0 to 10.3 (flow 10), Chrome from 15 to 11 and 17 to 12. The exp is float32 where `Math.exp` is float64, so outputs move a little more than in 0.6: largest difference vs 0.6 over 400 chunks 6.6e-6, torch parity still within 4.8e-7 for both backends on the test scenes. The JS fallback is untouched and gives the 0.6 (and 0.5) outputs bit for bit. WebGPU would more likely pay off for many scenes at once than for one chunk; I have not tried it.

0.6.2 keeps the transformer blocks inside wasm memory. A fresh profile of 0.6.1 had the kernel at 57%, exp 10%, and then a tail of JS glue: im2col plus a transpose after every conv 9%, residual adds 5%, copying activations in and out of wasm 5%, per-head Q/K/V copies 3%. Now the token sequence is copied in once before the first block and out once after the last; layer norm and the residual adds are small SIMD functions in the module; the kernel takes row strides, so Q K^T reads each head's columns straight out of the packed qkv buffer and P V writes into that head's output columns, and only V is transposed (in wasm). The convs keep activations pixel-major, so the matmul output is already the next conv's input and the transpose is gone. Node goes from 9.7 to 8.6 ms (L1) and 10.5 to 9.3 (flow 10), about 11%, Chrome from 12 to 10 and 13.5 to 11. Largest difference vs 0.6.1 over 400 chunks 4.5e-6 (float32 sums in layer norm); torch parity over 20 scenes 1.1e-6 (L1) and 1.2e-6 (flow) for wasm, tolerance 2e-4. The JS fallback gives the 0.6.1 outputs bit for bit. The matmul kernel is now 63% of the time, so the next real gain has to come from the kernel itself or from batching scenes.

0.6.3 takes two smaller bites. The kernel tile grows from 2 to 3 rows (12 accumulators, 3 input vectors, 1 weight vector: 16 SIMD registers), so each weight vector is loaded once per three rows; the sums are formed in the same order, so the outputs are bit-identical. And im2col moved into wasm with the rest of the conv stack, which removes the JS patch loop and the copy of every cols matrix into wasm memory. Node goes from 8.6 to 8.0 ms (L1) and 9.4 to 8.5 (flow 10); in Chrome the change is about 1 ms, near the 1 ms resolution of the e2e timer.

### Two right answers: the detour task

The main tasks have one right action per scene, so they cannot show what flow matching is for. `picovla/detour.py` adds a task that has two. A goal block and an obstacle sit on one line with the fingertip; the instruction is "touch the <goal> block", and touching the obstacle counts as a failure. Each demonstration goes round the obstacle on a side picked by a coin flip. The textbook expectation: an L1 or MSE head averages "left" and "right" into "straight on" and hits the obstacle; flow matching samples one side.

800 demonstrations (19,111 frames), one seed, 300 unseen scenes, CPU only. "Straight on" is the share of 16 sampled first chunks per scene (100 scenes) whose sideways motion is under 0.2; the expert's is about 0.46.

| | training | success | hit obstacle | went left | straight on at start |
|---|---|---|---|---|---|
| expert | | 100% | 0% | 51% | |
| L1 | 2,000 steps | 98.3% | 1.3% | 31% | 3% |
| L1 | 5,000 steps | 96.0% | 4.0% | 48% | 7% |
| flow, 10 steps | 2,000 steps | 14.0% | 84.7% | 36% | 56% |
| flow, 1 step | 5,000 steps | 98.7% | 1.3% | 53% | 17% |
| flow, 5 steps | 5,000 steps | 99.3% | 0.3% | 53% | 11% |
| flow, 10 steps | 5,000 steps | 98.7% | 1.0% | 52% | 11% |

What I take from it:

- L1 did not average the two modes. It picks a side for each scene, as a fixed function of the image, and goes round. That fits the loss: for a 50/50 split the L1 minimum is any point between the two answers, so nothing pulls the head to the middle. An MSE head would be a different story; I have not trained one.
- Flow needs more steps. At 2,000 steps most of its samples still point at the obstacle; at 5,000 it is at 98.7-99.3%, against 98.3% (2,000 steps) and 96.0% (5,000 steps) for L1. One seed per row, and one standard error is 0.5 to 1.1 points at 300 scenes, so the success gap is small.
- The side split at 2,000 steps (L1 31% left, flow 52-53%, expert 51%) was mostly undertraining: with the same 5,000 steps L1 goes left 48%. What does not change is how the side is chosen. L1 picks it as a fixed function of the image (the head is deterministic); flow samples it. At 5,000 steps L1 also hit the obstacle more often, 12 of 300 episodes against 1 to 4 for flow.
- Fresh noise for every chunk was not a problem here: at 5,000 steps 1% of episodes hit the obstacle, and in 93% of scenes none of the 16 sampled first chunks went clearly (more than 0.2) the other way. Holding one noise draw for the whole episode (`--hold-noise`) did not rescue the 2,000-step model (14.0%).

Both heads have a 2,000-step and a 5,000-step row (new in 0.4: L1 at 5,000). All rows are in `docs/detour.json`; `python -m picovla.detour --ckpt <.pt> --head flow` reproduces a row.

## How it works

Read the files in this order.

1. [`picovla/sim.py`](picovla/sim.py). A top-down table with three coloured discs and a two-link arm. Only the fingertip collides. The physics uses `+ - * /` and `sqrt` and nothing else, so `web/sim.js` reproduces it bit for bit.
2. [`picovla/expert.py`](picovla/expert.py). A scripted policy that solves every task: go behind the block, line up, push through. It only looks at the current state, so the cloned policy never sees two answers for one picture.
3. [`picovla/lang.py`](picovla/lang.py). 11 phrasing templates for training, 6 held out for testing, a 23-word vocabulary. No pretrained text model in the shipped weights; the GloVe path is an experiment, see below.
4. [`picovla/data.py`](picovla/data.py). Runs the expert and records (image, words, fingertip, next 8 actions). Half the episodes add noise to the executed action but keep the clean label (DART). Without this the policy never learns to recover from its own small mistakes.
5. [`picovla/model.py`](picovla/model.py). Three strided convolutions turn the image into 64 patch tokens. Add 10 word tokens, one fingertip token and 8 learned action queries, run a 4-layer transformer over all 83 tokens, read 8 (dx, dy) actions off the query tokens with a linear layer, or sample them with the flow-matching head. The attention is written out by hand so the JS port can follow it line by line.
6. [`picovla/train.py`](picovla/train.py). L1 loss on the action chunk as in ACT, or the rectified-flow velocity loss with `--head flow`. AdamW, one-cycle schedule.
7. [`picovla/evaluate.py`](picovla/evaluate.py). Closed loop: predict 8 actions, execute 4, look again.
8. [`picovla/export.py`](picovla/export.py) and [`web/model.js`](web/model.js). Weights to one float32 file, then the same forward pass in JavaScript.

This is the shape of real VLAs (OpenVLA, pi0, SmolVLA) with every part made as small as it can be: a vision encoder, a language encoder, a state input, one transformer, an action-chunk head. Real ones start from pretrained vision and language models, train on hours of robot data and predict 7-DoF actions. The toy keeps the plumbing and drops the scale.

## Train your own

```bash
python -m picovla.data --episodes 3000        # 1.2 GB in data/demos.npz
python -m picovla.train --steps 12000         # checkpoints/picovla.pt, ~40 min on 8 CPU cores
python -m picovla.evaluate --ckpt checkpoints/picovla.pt --ablate
python -m picovla.export                      # writes web/model.bin + web/model.json

# flow head on top of the shipped backbone, ~2 min on 8 cores
python -m picovla.train --head flow --init web/model --freeze --steps 1500 --out checkpoints/flow.pt
python -m picovla.evaluate --head flow --flow-steps 1 --ckpt checkpoints/flow.pt
npm run serve                                 # http://127.0.0.1:8000
```

The trained L1 checkpoint is attached to the [v0.1.0 release](https://github.com/tahakocp/picovla/releases/tag/v0.1.0), the flow checkpoint to [v0.2.0](https://github.com/tahakocp/picovla/releases/tag/v0.2.0).

## Tests

```bash
python -m unittest discover -s tests -v     # 13 tests
N=24 npm run e2e                            # needs Chrome; drives the real page
```

- The scripted expert solves at least 99% of 500 random scenes (100% of the 600 evaluation scenes).
- `web/sim.js` matches `sim.py` exactly (block and tip positions compared with `==`) over 40 episodes of 60 steps, half random actions, half expert. The drawn elbow may differ by one pixel because `atan2` and `acos` can differ by one ulp between libm and V8; the test allows 4 pixels in 40 frames.
- `web/model.js` matches the PyTorch forward pass within 2e-4 on four scenes, including an instruction with an unknown word. The flow head is checked the same way at 1, 5 and 10 steps with the same noise fed to both; over 40 scenes the largest difference was 3.0e-6 (L1) and 1.0e-6 (flow).
- The e2e test loads the page in headless Chrome and runs instructions through the UI on fixed scenes (`SEED`, default 1) with seeded flow noise, so a run is repeatable. Last local run (seed 1): 17/24 done.

## Pretrained word vectors (experiment)

The shipped model learns one vector per training word, so a word it never saw is `<unk>`. `--text glove` swaps that table for frozen GloVe 6B 50d vectors (1,800 words, 0.2 MB as float16) and one learned 50 to 128 map. Starting from the shipped 12k-step backbone it trains for 1,500 more steps. Half the colour words in each batch are replaced by aliases (maroon, mint, cobalt, ...) so the map sees more than four colour points, and the GloVe input gets a little Gaussian noise.

The new `wild` split uses colour words that appear in neither set (crimson, scarlet, emerald, lime, azure, navy, gold, amber) and verbs the model has not met ("press", "nudge", "drive"). 100 unseen scenes per task, same scenes for both rows:

| text path | train phrasing | held-out phrasing | wild: touch | wild: push | wild: toward | wild: all |
|---|---|---|---|---|---|---|
| word table (shipped) | 77.7% | 74.3% | 59% | 17% | 9% | 28.3% |
| GloVe + aliases | 78.7% | 68.3% | 72% | 24% | 22% | 39.3% |

So it reads some colour synonyms it was never trained on (wild +11 points), but push and toward stay low because they also need the direction or the second colour right, and the held-out phrasing got worse (touch 98% to 74%): the noisy GloVe input hurts words the table model could simply ignore. One seed, one run per setting. Other settings I tried: no aliases 28% to 32% on wild, 2 aliases per colour 36% to 39%, 10 aliases per colour 37% to 39%. I did not ship this to the browser demo. Numbers are in `docs/glove.json`; `scripts/make_glove.py` rebuilds the vector file from the gensim copy of GloVe (PDDL licence).

## Limits

- It is a 2D toy. Discs, a fingertip, no grasping, no friction model, no camera noise. Nothing here was run on a real robot.
- "toward" (push one block next to another) works about half the time. The expert needs to go round the block and the cloned policy often stops short or drifts past. More data did not fix it: a second run on 6,000 episodes for 20,000 steps scored 39% overall, so I kept the first one.
- Language understanding is word-level. It knows 21 words. Unknown words become `<unk>` and are ignored (the GloVe experiment below tries to fix that), which is why "shove" and "poke" still work: the colour and direction carry the meaning.
- Only one seed was trained for the shipped weights and for each head in the comparison.
- All timings are CPU only. Nothing was trained or timed on a GPU.

## Next to the real ones

| | picovla | [SmolVLA](https://huggingface.co/blog/smolvla) | [pi0](https://github.com/Physical-Intelligence/openpi) | [OpenVLA](https://github.com/openvla/openvla) |
|---|---|---|---|---|
| parameters | 0.9M (1.0M with the flow head) | ~450M | ~3.3B | 7B |
| action head | L1 chunk or flow matching | flow matching | flow matching | discrete tokens |
| pretrained parts | none | VLM | VLM | VLM |
| world | 2D toy sim | real arms (SO-100) | real arms | real arms |
| runs on | a laptop CPU, a browser tab | one GPU | GPU | GPU |

picovla is for reading the whole loop in an afternoon, not for controlling a robot. If you want a real one, [LeRobot](https://github.com/huggingface/lerobot) has SmolVLA, pi0 and ACT with training and hardware support. Their numbers come from their papers; picovla's are from this repo.

## Ideas for contributions

- A faster matmul kernel (still most of the time: relaxed-SIMD FMA with a fallback, or a transposed-weight layout that skips the horizontal sums), or a WebGPU path for many scenes at once; 0.6.3 is at ~8 ms per chunk in node and 9 ms in Chrome on one VM.
- An MSE head on the detour task, to see the mode averaging that L1 avoids.
- A wrist-camera view or a second camera.
- Swap the word embeddings for a small frozen text encoder and test phrasing it has never seen.
- A 3D version on MuJoCo with the same file layout.

See [CONTRIBUTING.md](CONTRIBUTING.md). If you add a feature, add its row to the results table.

## Credits

The policy follows ACT ([tonyzhaozh/act](https://github.com/tonyzhaozh/act)): action chunks, L1 loss, sim / scripted expert / record / train / evaluate split. DART noise injection is from Laskey et al., 2017. The flat, readable layout is inspired by [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT). [keivalya/mini-vla](https://github.com/keivalya/mini-vla) is another small VLA worth reading, with a diffusion head on a MuJoCo task.

Every number above was measured on the machine described in the table.

MIT license.
