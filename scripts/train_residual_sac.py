import argparse
import os
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--bc", default="runs/bc/bc_25.pt")
p.add_argument("--demos", default="data/demos_25.npz", help="demos to put into the replay buffer ('' = none)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threshold", type=float, default=0.05)
p.add_argument("--total-steps", type=int, default=300_000)
p.add_argument("--num-envs", type=int, default=4)
p.add_argument("--alpha-res", type=float, default=0.2, help="scale of the residual action")
p.add_argument("--learning-starts", type=int, default=5_000)
p.add_argument("--buffer-size", type=int, default=1_000_000)
p.add_argument("--batch-size", type=int, default=256)
p.add_argument("--utd", type=int, default=1, help="gradient updates per env step (update-to-data ratio)")
p.add_argument("--gamma", type=float, default=0.98)
p.add_argument("--tau", type=float, default=0.005)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--eval-every", type=int, default=10_000, help="test the success rate every N env steps")
p.add_argument("--ckpt-every", type=int, default=50_000, help="save a checkpoint every N env steps")
p.add_argument("--run-dir", default=None)
p.add_argument("--threads", type=int, default=4, help="CPU threads")
args = p.parse_args()

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = str(args.threads)

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from residual_rl.bc import BCPolicy
from residual_rl.envs import make_env
from residual_rl.evaluate import success_rate

run_dir = Path(args.run_dir or f"runs/residual_sac/seed{args.seed}")
run_dir.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

bc = BCPolicy()
bc.load_state_dict(torch.load(args.bc))
bc.eval()
for prm in bc.parameters():
    prm.requires_grad_(False)
OBS, ACT = 28, 4


def bc_inputs(obs):
    with torch.no_grad():
        a_bc = bc(obs)
        return torch.cat([(obs - bc.obs_mean) / bc.obs_std, a_bc], -1), a_bc


def mlp(inp, out, hidden=256):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(OBS + ACT, 2 * ACT)
        nn.init.uniform_(self.net[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        mean, log_std = self.net(x).chunk(2, -1)
        log_std = torch.clamp(log_std, -5, 2)
        d = torch.distributions.Normal(mean, log_std.exp())
        u = d.rsample()
        r = torch.tanh(u)
        logp = (d.log_prob(u) - torch.log(1 - r.pow(2) + 1e-6)).sum(-1)
        return r, logp, torch.tanh(mean)


actor = Actor()
q1, q2 = mlp(OBS + ACT + ACT, 1), mlp(OBS + ACT + ACT, 1)
q1_t, q2_t = mlp(OBS + ACT + ACT, 1), mlp(OBS + ACT + ACT, 1)
q1_t.load_state_dict(q1.state_dict()); q2_t.load_state_dict(q2.state_dict())
q_opt = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=args.lr)
a_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
log_ent = torch.zeros(1, requires_grad=True)
e_opt = torch.optim.Adam([log_ent], lr=args.lr)
target_ent = -float(ACT) # target entropy: how random the policy should stay (SAC default: -action_dim)


B = args.buffer_size
buf = {"obs": np.zeros((B, OBS), np.float32), "res": np.zeros((B, ACT), np.float32),
       "rew": np.zeros(B, np.float32), "next": np.zeros((B, OBS), np.float32), "done": np.zeros(B, np.float32)}
size = ptr = 0


def add(o, res, r, o2, d):
    global size, ptr
    n = len(o)
    idx = (ptr + np.arange(n)) % B
    buf["obs"][idx], buf["res"][idx], buf["rew"][idx], buf["next"][idx], buf["done"][idx] = o, res, r, o2, d
    ptr = (ptr + n) % B
    size = min(size + n, B)


global_step = 0
ckpt_path = run_dir / "checkpoint.pt"
if ckpt_path.exists():
    ck = torch.load(ckpt_path, weights_only=False)
    for m, k in [(actor, "actor"), (q1, "q1"), (q2, "q2"), (q1_t, "q1_t"), (q2_t, "q2_t"),
                 (q_opt, "q_opt"), (a_opt, "a_opt"), (e_opt, "e_opt")]:
        m.load_state_dict(ck[k])
    log_ent.data[:] = ck["log_ent"]
    global_step, size, ptr = ck["global_step"], ck["size"], ck["ptr"]
    for k in buf:
        buf[k][:size] = ck["buf"][k]
    print(f"resumed from {ckpt_path} at step {global_step}")
elif args.demos:
    d = np.load(args.demos)
    o, nxt = d["obs"], d["next_obs"]
    with torch.no_grad():
        a_bc = bc(torch.tensor(o)).numpy()
    res = np.clip((d["act_exec"] - a_bc) / args.alpha_res, -0.999, 0.999)
    dist = np.linalg.norm(nxt[:, 3:6] - nxt[:, 25:28], axis=1)
    rew = -(dist > args.threshold).astype(np.float32)
    add(o, res, rew, nxt, np.zeros(len(o), np.float32))
    print(f"seeded replay buffer with {size} demo transitions")

writer = SummaryWriter(run_dir / "tb")
envs = gym.vector.SyncVectorEnv(
    [lambda: make_env(distance_threshold=args.threshold) for _ in range(args.num_envs)],
    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP, 
)
flat = lambda od: np.concatenate([od["observation"], od["desired_goal"]], 1).astype(np.float32)
obs_dict, _ = envs.reset(seed=args.seed * 1000 + global_step)
obs = flat(obs_dict)


def policy_fn(o):
    x, a_bc = bc_inputs(torch.tensor(o).unsqueeze(0))
    return (a_bc + args.alpha_res * actor(x)[2]).clamp(-1, 1).squeeze(0).numpy()


t0 = time.time()
next_eval = (global_step // args.eval_every + 1) * args.eval_every
next_ckpt = (global_step // args.ckpt_every + 1) * args.ckpt_every
while global_step < args.total_steps:
    # ---- 1. act in the env ----
    x, a_bc = bc_inputs(torch.tensor(obs))
    if global_step < args.learning_starts and size == 0:
        res = rng.uniform(-1, 1, (args.num_envs, ACT)).astype(np.float32)
    else:
        with torch.no_grad():
            res = actor(x)[0].numpy()
    action = (a_bc.numpy() + args.alpha_res * res).clip(-1, 1)
    obs_dict, r, term, trunc, info = envs.step(action)
    nxt = flat(obs_dict)
    real_next = nxt.copy()
    for i in np.where(term | trunc)[0]:
        fo = info["final_obs"][i]
        real_next[i] = np.concatenate([fo["observation"], fo["desired_goal"]])
    add(obs, res, r.astype(np.float32), real_next, term.astype(np.float32))
    obs = nxt
    global_step += args.num_envs

    # ---- 2. learn ----
    if global_step >= args.learning_starts:
        for _ in range(args.utd * args.num_envs):
            idx = rng.integers(0, size, args.batch_size)
            o = torch.tensor(buf["obs"][idx]); u = torch.tensor(buf["res"][idx])
            rw = torch.tensor(buf["rew"][idx]); o2 = torch.tensor(buf["next"][idx]); dn = torch.tensor(buf["done"][idx])
            xo, _ = bc_inputs(o); xo2, _ = bc_inputs(o2)
            ent = log_ent.exp().detach()
            with torch.no_grad():
                u2, logp2, _ = actor(xo2)
                q_next = torch.min(q1_t(torch.cat([xo2, u2], -1)), q2_t(torch.cat([xo2, u2], -1))).squeeze(-1)
                target = rw + args.gamma * (1 - dn) * (q_next - ent * logp2)
            q_loss = F.mse_loss(q1(torch.cat([xo, u], -1)).squeeze(-1), target) + \
                     F.mse_loss(q2(torch.cat([xo, u], -1)).squeeze(-1), target)
            q_opt.zero_grad(); q_loss.backward(); q_opt.step()

            un, logp, _ = actor(xo)
            qn = torch.min(q1(torch.cat([xo, un], -1)), q2(torch.cat([xo, un], -1))).squeeze(-1)
            a_loss = (ent * logp - qn).mean()
            a_opt.zero_grad(); a_loss.backward(); a_opt.step()

            e_loss = -(log_ent * (logp.detach() + target_ent)).mean()
            e_opt.zero_grad(); e_loss.backward(); e_opt.step()

            with torch.no_grad():
                for net, tgt in [(q1, q1_t), (q2, q2_t)]:
                    for a, b in zip(net.parameters(), tgt.parameters()):
                        b.mul_(1 - args.tau).add_(args.tau * a)

    # ---- 3. evaluate + checkpoint ----
    if global_step >= next_eval:
        next_eval += args.eval_every
        sr = success_rate(policy_fn, episodes=50, threshold=args.threshold)
        writer.add_scalar("eval/success_rate", sr, global_step)
        with open(run_dir / "eval.csv", "a") as f:
            f.write(f"{global_step},{sr}\n")
        print(f"step {global_step:8d}  success {sr:.0%}  ({time.time() - t0:.0f}s)")
    if global_step >= next_ckpt or global_step >= args.total_steps:
        next_ckpt += args.ckpt_every
        torch.save({"actor": actor.state_dict(), "q1": q1.state_dict(), "q2": q2.state_dict(),
                    "q1_t": q1_t.state_dict(), "q2_t": q2_t.state_dict(), "q_opt": q_opt.state_dict(),
                    "a_opt": a_opt.state_dict(), "e_opt": e_opt.state_dict(), "log_ent": log_ent.data,
                    "global_step": global_step, "size": size, "ptr": ptr,
                    "buf": {k: v[:size] for k, v in buf.items()}}, ckpt_path)
print("done")
