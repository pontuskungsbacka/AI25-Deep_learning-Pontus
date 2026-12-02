"""Hjälpfunktioner för Gymnasium-miljön."""

import gymnasium as gym
import numpy as np


def make_env(env_id: str, render_mode: str | None = None) -> gym.Env:
    return gym.make(env_id, render_mode=render_mode)


def env_dimensions(env: gym.Env) -> tuple[int, int]:
    """Antal tillståndsvärden och antal diskreta handlingar."""
    if not isinstance(env.action_space, gym.spaces.Discrete):
        raise ValueError("DQN kräver diskreta handlingar, t.ex. LunarLander-v3 utan continuous")
    return int(np.prod(env.observation_space.shape)), int(env.action_space.n)
