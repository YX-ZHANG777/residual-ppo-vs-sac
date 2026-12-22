import gymnasium as gym
import gymnasium_robotics
import numpy as np

gym.register_envs(gymnasium_robotics)

ENV_ID = "FetchPickAndPlace-v4"


def make_env(distance_threshold: float = 0.05, seed: int | None = None):
    env = gym.make(ENV_ID)
    env.unwrapped.distance_threshold = distance_threshold
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


def flatten_obs(obs: dict) -> np.ndarray:
    return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)
