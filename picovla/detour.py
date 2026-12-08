"""A task where the expert's action is bimodal on purpose.

Two blocks: a goal and an obstacle sitting exactly on the straight line from the
fingertip to the goal. The instruction is the usual "touch the <goal> block", but
touching the obstacle ends the episode as a failure. Each demonstration goes round
the obstacle on a side picked by a coin flip, so at the start of an episode the
right action is "left" or "right" with equal weight and never "straight on".

A head trained with L1 (or MSE) regresses towards the middle of those two answers
and drives into the obstacle. A head that samples from the action distribution
(flow matching) can commit to one side. `python -m picovla.detour --ckpt ...`
measures which of the two actually happens.
"""
import argparse
import json
import math
import numpy as np
import torch
from .sim import Env, Task, RB, RT, COLORS, render
from .expert import _goto, _unit
from .lang import phrase, tokenize
from .data import H

STEPS = 80
CLEAR = RB + RT + 0.10        # lateral offset of the detour waypoint from the obstacle centre


class DetourEnv(Env):
    """Ends on touching the goal (success) or the obstacle (hit)."""

    def __init__(self, goal, obstacle, tip, colors):
        g, o = colors
        super().__init__({g: goal, o: obstacle}, tip, Task("touch", g))
        self.obstacle = o
        self.hit = False
        self.lat_max = 0.0     # signed lateral offset with the largest magnitude: which way it went

    @staticmethod
    def random(rng):
        g, o = rng.permutation(list(COLORS))[:2]
        goal = (rng.uniform(-0.4, 0.4), rng.uniform(0.2, 0.45))
        tip = (goal[0] + rng.uniform(-0.15, 0.15), rng.uniform(-0.75, -0.5))
        obstacle = ((goal[0] + tip[0]) / 2, (goal[1] + tip[1]) / 2)
        return DetourEnv(goal, obstacle, tip, (str(g), str(o)))

    def frame(self):
        """Unit vectors along the tip->goal line and across it, and the obstacle start position."""
        ox, oy = self.start[self.obstacle]
        gx, gy = self.start[self.task.color]
        ux, uy = _unit(gx - ox, gy - oy)
        return (ox, oy), (ux, uy), (-uy, ux)

    def step(self, action):
        touched = super().step(action)
        (ox, oy), _, (px, py) = self.frame()
        lat = (self.tip[0] - ox) * px + (self.tip[1] - oy) * py
        if abs(lat) > abs(self.lat_max):
            self.lat_max = lat
        b = self.blocks[self.obstacle]
        if (b[0] - ox) ** 2 + (b[1] - oy) ** 2 > 1e-6:
            self.hit = True
        return touched or self.hit

    def outcome(self):
        if self.hit:
            return "hit"
        return "success" if self.success() else "stall"


def expert(env, side):
    """Go to a waypoint beside the obstacle on `side` (+1 or -1), then to the goal."""
    (ox, oy), (ux, uy), (px, py) = env.frame()
    along = (env.tip[0] - ox) * ux + (env.tip[1] - oy) * uy
    if along < -0.02:
        return _goto(env.tip, (ox + px * side * CLEAR, oy + py * side * CLEAR), gain=1e9)
    return _goto(env.tip, env.blocks[env.task.color])


def collect(n_episodes, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    imgs, toks, states, chunks, masks = [], [], [], [], []
    for ep in range(n_episodes):
        env = DetourEnv.random(rng)
        side = 1.0 if rng.random() < 0.5 else -1.0
        tok = tokenize(phrase(env.task, rng))
        sigma = noise if ep % 2 else 0.0
        acts = []
        for _ in range(STEPS):
            a = expert(env, side)
            imgs.append(render(env))
            states.append(env.state())
            acts.append(a)
            if env.step(np.asarray(a) + rng.normal(0, sigma, 2) if sigma else a):
                break
        acts = np.asarray(acts, np.float32)
        T = len(acts)
        for t in range(T):
            c, m = np.zeros((H, 2), np.float32), np.zeros(H, np.float32)
            k = min(H, T - t)
            c[:k], m[:k] = acts[t:t + k], 1.0
            chunks.append(c)
            masks.append(m)
        toks += [tok] * T
    return dict(img=np.stack(imgs), tok=np.asarray(toks, np.int64), state=np.stack(states),
                act=np.stack(chunks), mask=np.stack(masks))


@torch.no_grad()
def rollout(model, envs, texts, execute=4, seed=0, hold_noise=False):
    """hold_noise: draw the flow noise once per episode instead of once per chunk,
    so consecutive chunks come from the same draw and stay on one side."""
    tok = torch.tensor([tokenize(s) for s in texts])
    done = np.zeros(len(envs), bool)
    rng = np.random.default_rng(seed)
    held = rng.standard_normal((len(envs), H, 2)).astype(np.float32)
    for t in range(STEPS):
        if t % execute == 0:
            live = np.flatnonzero(~done)
            if len(live) == 0:
                break
            img = torch.from_numpy(np.stack([render(envs[i]) for i in live]))
            st = torch.from_numpy(np.stack([envs[i].state() for i in live]))
            z = held[live] if hold_noise else rng.standard_normal((len(live), H, 2)).astype(np.float32)
            noise = torch.from_numpy(z)
            plan = dict(zip(live, model(img, tok[live], st, noise).numpy()))
        for i in np.flatnonzero(~done):
            done[i] = envs[i].step(plan[i][t % execute])
    return summarize(envs)


def summarize(envs):
    out = [e.outcome() for e in envs]
    ok = [e for e, o in zip(envs, out) if o == "success"]
    return {"success": out.count("success") / len(envs), "hit": out.count("hit") / len(envs),
            "stall": out.count("stall") / len(envs),
            "left_of_successes": float(np.mean([e.lat_max > 0 for e in ok])) if ok else float("nan")}


@torch.no_grad()
def spread(model, envs, texts, k=16, seed=0):
    """Sample k chunks at the start of each episode and measure the sideways part of the
    first 4 actions. The expert's is about 0.46 either way; 0 means straight at the obstacle."""
    g = torch.Generator().manual_seed(seed)
    img = torch.from_numpy(np.stack([render(e) for e in envs])).repeat_interleave(k, 0)
    tok = torch.tensor([tokenize(s) for s in texts]).repeat_interleave(k, 0)
    st = torch.from_numpy(np.stack([e.state() for e in envs])).repeat_interleave(k, 0)
    a = model(img, tok, st, torch.randn(len(img), H, 2, generator=g)).numpy().reshape(len(envs), k, H, 2)
    lat = np.stack([a[i, :, :4].mean(1) @ np.asarray(e.frame()[2]) for i, e in enumerate(envs)])
    return {"mean_abs_lateral": float(np.abs(lat).mean()), "straight_on": float(np.mean(np.abs(lat) < 0.2)),
            "both_sides": float(np.mean([(r > 0.2).any() and (r < -0.2).any() for r in lat]))}


def scenes(n, seed=20_000):
    rng = np.random.default_rng(seed)
    return [DetourEnv.random(rng) for _ in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", type=int, default=0, help="write this many demonstration episodes to --out")
    ap.add_argument("--out", default="data/detour.npz")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--head", choices=["l1", "flow"], default="l1")
    ap.add_argument("--flow-steps", type=int, default=10)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--hold-noise", action="store_true", help="one noise draw per episode (flow head)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.collect:
        d = collect(a.collect)
        np.savez(a.out, **d)
        print(f"{a.collect} episodes, {len(d['img'])} frames -> {a.out}")
        return
    rng = np.random.default_rng(1)
    texts = lambda envs: [phrase(e.task, rng) for e in envs]
    res = {}
    envs = scenes(a.n)
    for e in envs:   # expert with its coin flip, same scenes
        side = 1.0 if rng.random() < 0.5 else -1.0
        any(e.step(expert(e, side)) for _ in range(STEPS))
    res["expert"] = summarize(envs)
    if a.ckpt:
        model = PicoVLA(head=a.head, flow_steps=a.flow_steps)
        model.load_state_dict(torch.load(a.ckpt))
        model.eval()
        envs = scenes(a.n)
        name = "l1" if a.head == "l1" else f"flow{a.flow_steps}" + ("-held" if a.hold_noise else "")
        res[name] = rollout(model, envs, texts(envs), hold_noise=a.hold_noise)
        envs = scenes(100)
        res[name + "/start"] = spread(model, envs, texts(envs))
    print(json.dumps(res, indent=1))


from .model import PicoVLA  # noqa: E402  (after the constants, model imports data)

if __name__ == "__main__":
    main()
