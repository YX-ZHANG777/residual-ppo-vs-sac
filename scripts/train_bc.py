import argparse
from pathlib import Path

import numpy as np
import torch

from residual_rl.bc import BCPolicy, ChunkedBase
from residual_rl.evaluate import success_rate

p = argparse.ArgumentParser()
p.add_argument("--demos", default="data/demos_25.npz")
p.add_argument("--out", default="runs/bc/bc_25.pt")
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--batch-size", type=int, default=256)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--chunk", type=int, default=1)
p.add_argument("--episodes", type=int, default=50, help="evaluation episodes")
p.add_argument("--csv", default=None, help="append 'chunk,seed,open-loop success,replan-every-step success'")
args = p.parse_args()

torch.manual_seed(args.seed)
data = np.load(args.demos)
obs = torch.tensor(data["obs"])
act = torch.tensor(data["act"])
print(f"loaded {len(obs)} (obs, action) pairs from {args.demos}")

# Targets: the next K expert actions. Steps after the end of a demo are masked out of the loss.
K, ACT = args.chunk, act.shape[1]
starts = list(data["ep_starts"]) + [len(obs)]
target, mask = torch.zeros(len(obs), K, ACT), torch.zeros(len(obs), K, 1)
for s, e in zip(starts[:-1], starts[1:]):
    for k in range(min(K, e - s)):
        target[s : e - k, k] = act[s + k : e]
        mask[s : e - k, k] = 1.0

policy = BCPolicy(obs_dim=obs.shape[1], act_dim=K * ACT)
policy.obs_mean[:] = obs.mean(0)
policy.obs_std[:] = obs.std(0) + 1e-6  # +1e-6 avoids dividing by zero
opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

for epoch in range(1, args.epochs + 1):
    perm = torch.randperm(len(obs))
    total = 0.0
    for i in range(0, len(obs), args.batch_size):
        idx = perm[i : i + args.batch_size]
        err = (policy(obs[idx]).view(-1, K, ACT) - target[idx]) ** 2
        loss = (err * mask[idx]).sum() / (mask[idx].sum() * ACT) 
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(idx)
    if epoch % 20 == 0:
        print(f"epoch {epoch:4d}  loss {total / len(obs):.5f}")

policy.eval()
base = ChunkedBase(policy, K, 1)


def act_fn(o): 
    a = base.peek(torch.tensor(o).unsqueeze(0)).squeeze(0).numpy()
    base.advance()
    return a


act_fn.reset = base.reset
sr = {th: success_rate(act_fn, args.episodes, th) for th in (0.05, 0.02)}
for th in sr:
    print(f"BC success rate (threshold {th} m): {sr[th]:.0%}")
if K > 1 or args.csv:  # same network, but only the first action of each plan is executed
    replan = success_rate(lambda o: policy(torch.tensor(o).unsqueeze(0))[0, :ACT].numpy(), args.episodes, 0.05)
    print(f"BC success rate when replanning every step (threshold 0.05 m): {replan:.0%}")
if args.csv:
    with open(args.csv, "a") as f:
        f.write(f"{K},{args.seed},{sr[0.05]},{replan}\n")

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
torch.save(policy.state_dict(), args.out)
print(f"saved -> {args.out}")
