import argparse
from pathlib import Path

import numpy as np

from residual_rl.envs import flatten_obs, make_env
from residual_rl.expert import expert_action

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=25, help="the number of successful trajectories to collect")
p.add_argument("--noise", type=float, default=0.1)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", type=str, default="data/demos_25.npz")
args = p.parse_args()

env = make_env()
rng = np.random.default_rng(args.seed)
all_obs, all_act, all_exec, all_next, ep_starts = [], [], [], [], []
kept, tried = 0, 0
while kept < args.episodes:
    obs, _ = env.reset(seed=args.seed * 100_000 + tried)
    tried += 1
    ep_obs, ep_act, ep_exec, ep_next = [], [], [], []
    for t in range(env.spec.max_episode_steps):
        a = expert_action(obs)
        ep_obs.append(flatten_obs(obs))
        ep_act.append(a)
        noisy = np.clip(a + rng.normal(0, args.noise, 4), -1, 1)
        obs, r, term, trunc, info = env.step(noisy)
        ep_exec.append(noisy.astype(np.float32)) 
        ep_next.append(flatten_obs(obs))
        if term or trunc:
            break
    if info["is_success"]:
        ep_starts.append(len(all_obs))
        all_obs += ep_obs
        all_act += ep_act
        all_exec += ep_exec
        all_next += ep_next
        kept += 1

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out, obs=np.array(all_obs), act=np.array(all_act), ep_starts=np.array(ep_starts),
                    act_exec=np.array(all_exec), next_obs=np.array(all_next))
print(f"kept {kept}/{tried} episodes, {len(all_obs)} transitions -> {args.out}")
