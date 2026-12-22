import argparse

import numpy as np

from residual_rl.envs import make_env
from residual_rl.expert import expert_action

p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--noise", type=float, default=0.0, help="std of Gaussian noise added to actions")
p.add_argument("--threshold", type=float, default=0.05)
args = p.parse_args()

env = make_env(distance_threshold=args.threshold)
rng = np.random.default_rng(0)
successes = 0
for ep in range(args.episodes):
    obs, _ = env.reset(seed=ep)
    for t in range(env.spec.max_episode_steps):
        a = expert_action(obs) + rng.normal(0, args.noise, 4)
        obs, r, term, trunc, info = env.step(np.clip(a, -1, 1))
        if term or trunc:
            break
    successes += info["is_success"]
print(f"success rate: {successes / args.episodes:.2%}  (noise={args.noise}, threshold={args.threshold})")
