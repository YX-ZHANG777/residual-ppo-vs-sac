import argparse
import os
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--bc", default="runs/bc/bc_25.pt")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threshold", type=float, default=0.05)
p.add_argument("--total-steps", type=int, default=1_000_000)
p.add_argument("--num-envs", type=int, default=16)
p.add_argument("--rollout-len", type=int, default=100, help="steps per env per update")
p.add_argument("--alpha", type=float, default=0.2, help="scale of the residual action")
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--gamma", type=float, default=0.98)
p.add_argument("--gae-lambda", type=float, default=0.95)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--minibatches", type=int, default=8)
p.add_argument("--clip", type=float, default=0.2)
p.add_argument("--ent-coef", type=float, default=0.0, help="how much to encourage random exploration")
p.add_argument("--eval-every", type=int, default=10, help="test the success rate every N updates")
p.add_argument("--ckpt-every", type=int, default=10, help="save a checkpoint every N updates")
p.add_argument("--run-dir", default=None)
p.add_argument("--threads", type=int, default=4, help="CPU threads")
args = p.parse_args()

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = str(args.threads)

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from residual_rl.bc import ChunkedBase, load_bc
from residual_rl.envs import make_env
from residual_rl.evaluate import success_rate

run_dir = Path(args.run_dir or f"runs/residual_ppo/seed{args.seed}")
run_dir.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
np.random.seed(args.seed)

# ---------- frozen BC base policy ----------
bc, K = load_bc(args.bc)
base, eval_base = ChunkedBase(bc, K, args.num_envs), ChunkedBase(bc, K, 1)


# ---------- residual actor + critic ----------
def mlp(inp, out, hidden=256):
    return nn.Sequential(nn.Linear(inp, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))


class ResidualAgent(nn.Module):
    def __init__(self, obs_dim=28, act_dim=4):
        super().__init__()
        self.actor = mlp(obs_dim + act_dim, act_dim)
        self.critic = mlp(obs_dim + act_dim, 1)
        # start with residual = 0
        nn.init.zeros_(self.actor[-1].weight) 
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))

    def inputs(self, obs, base):
        a_bc = base.peek(obs)
        return torch.cat([(obs - bc.obs_mean) / bc.obs_std, a_bc], -1), a_bc

    def dist(self, x):
        return torch.distributions.Normal(self.actor(x), self.log_std.exp())


agent = ResidualAgent()
opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)


ckpt_path = run_dir / "checkpoint.pt"
update, global_step = 0, 0
if ckpt_path.exists():
    ck = torch.load(ckpt_path, weights_only=False)
    agent.load_state_dict(ck["agent"])
    opt.load_state_dict(ck["opt"])
    update, global_step = ck["update"], ck["global_step"]
    torch.set_rng_state(ck["torch_rng"])
    print(f"resumed from {ckpt_path} at step {global_step}")

writer = SummaryWriter(run_dir / "tb")
envs = gym.vector.SyncVectorEnv(
    [lambda: make_env(distance_threshold=args.threshold) for _ in range(args.num_envs)],
    autoreset_mode=gym.vector.AutoresetMode.SAME_STEP, 
)
obs_dict, _ = envs.reset(seed=args.seed * 1000 + update)
obs = torch.tensor(np.concatenate([obs_dict["observation"], obs_dict["desired_goal"]], 1), dtype=torch.float32)

N, T = args.num_envs, args.rollout_len
num_updates = args.total_steps // (N * T)
buf_x = torch.zeros(T, N, 32); buf_u = torch.zeros(T, N, 4); buf_logp = torch.zeros(T, N)
buf_r = torch.zeros(T, N); buf_done = torch.zeros(T, N); buf_v = torch.zeros(T, N)


def policy_fn(o):
    x, a_bc = agent.inputs(torch.tensor(o).unsqueeze(0), eval_base)
    eval_base.advance()
    return (a_bc + args.alpha * agent.actor(x)).clamp(-1, 1).squeeze(0).numpy()


policy_fn.reset = eval_base.reset

t0 = time.time()
while update < num_updates:
    # ---- 1. collect a rollout with the current policy ----
    for t in range(T):
        with torch.no_grad():
            x, a_bc = agent.inputs(obs, base)
            d = agent.dist(x)
            u = d.sample() 
            buf_x[t], buf_u[t], buf_logp[t] = x, u, d.log_prob(u).sum(-1)
            buf_v[t] = agent.critic(x).squeeze(-1)
        action = (a_bc + args.alpha * u).clamp(-1, 1).numpy()
        obs_dict, r, term, trunc, info = envs.step(action)
        r = torch.tensor(r, dtype=torch.float32)
        base.advance()
        obs = torch.tensor(np.concatenate([obs_dict["observation"], obs_dict["desired_goal"]], 1), dtype=torch.float32)
        
        if trunc.any():
            fo = info["final_obs"]
            o_last = obs.clone()
            idx = np.where(trunc & ~term)[0]
            for i in idx:
                o_last[i] = torch.tensor(np.concatenate([fo[i]["observation"], fo[i]["desired_goal"]]))
            with torch.no_grad():
                v_last = agent.critic(agent.inputs(o_last, base)[0]).squeeze(-1)
            r[idx] += args.gamma * v_last[idx]
        base.reset(torch.tensor(term | trunc))  # new episode -> new plan
        buf_r[t] = r
        buf_done[t] = torch.tensor(term | trunc, dtype=torch.float32)
    global_step += N * T

    # ---- 2. advantages with GAE ----
    with torch.no_grad():
        next_v = agent.critic(agent.inputs(obs, base)[0]).squeeze(-1)
        adv = torch.zeros(T, N); last = torch.zeros(N)
        for t in reversed(range(T)):
            nv = next_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_done[t]
            delta = buf_r[t] + args.gamma * nv * nonterm - buf_v[t]
            last = delta + args.gamma * args.gae_lambda * nonterm * last
            adv[t] = last
        ret = adv + buf_v

    # ---- 3. PPO update ----
    bx, bu, blogp = buf_x.reshape(-1, 32), buf_u.reshape(-1, 4), buf_logp.reshape(-1)
    badv, bret = adv.reshape(-1), ret.reshape(-1)
    mb = len(bx) // args.minibatches
    for _ in range(args.epochs):
        perm = torch.randperm(len(bx))
        for i in range(0, len(bx), mb):
            idx = perm[i : i + mb]
            d = agent.dist(bx[idx])
            ratio = (d.log_prob(bu[idx]).sum(-1) - blogp[idx]).exp()
            a = (badv[idx] - badv[idx].mean()) / (badv[idx].std() + 1e-8)
            pg_loss = torch.max(-a * ratio, -a * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
            v_loss = 0.5 * ((agent.critic(bx[idx]).squeeze(-1) - bret[idx]) ** 2).mean()
            loss = pg_loss + 0.5 * v_loss - args.ent_coef * d.entropy().sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            opt.step()
    update += 1
    writer.add_scalar("train/value_loss", v_loss.item(), global_step)

    # ---- 4. evaluate + checkpoint ----
    if update % args.eval_every == 0 or update == num_updates:
        sr = success_rate(policy_fn, episodes=50, threshold=args.threshold)
        writer.add_scalar("eval/success_rate", sr, global_step)
        with open(run_dir / "eval.csv", "a") as f:
            f.write(f"{global_step},{sr}\n")
        print(f"step {global_step:8d}  success {sr:.0%}  ({time.time() - t0:.0f}s)")
    if update % args.ckpt_every == 0 or update == num_updates:
        torch.save({"agent": agent.state_dict(), "opt": opt.state_dict(), "update": update,
                    "global_step": global_step, "torch_rng": torch.get_rng_state()}, ckpt_path)
print("done")
