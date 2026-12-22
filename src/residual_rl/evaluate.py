import numpy as np
import torch

from residual_rl.envs import flatten_obs, make_env


@torch.no_grad()
def success_rate(policy_fn, episodes: int = 50, threshold: float = 0.05, seed_offset: int = 10_000) -> float:
    env = make_env(distance_threshold=threshold)
    wins = 0
    for ep in range(episodes):
        if hasattr(policy_fn, "reset"):
            policy_fn.reset()
        obs, _ = env.reset(seed=seed_offset + ep) 
        for t in range(env.spec.max_episode_steps):
            obs, r, term, trunc, info = env.step(policy_fn(flatten_obs(obs)))
            if term or trunc:
                break
        wins += info["is_success"]
    return wins / episodes
