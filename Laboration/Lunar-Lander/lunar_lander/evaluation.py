"""Utvärdering av en agent utan utforskning och utan inlärning."""

from dataclasses import dataclass
from typing import Any, Protocol, Self

import gymnasium as gym
import numpy as np

from .environment import env_dimensions, make_env
from .replay_buffer import Batch, ReplayBuffer

# Gymnasiums gräns för en lyckad landning och för att uppgiften räknas som löst.
SUCCESS_SCORE = 200.0

# Olika frö för löpande utvärdering och slututvärdering, så att de aldrig spelar exakt samma
# landningsplatser. Frön läggs till körningens eget frö.
EVAL_SEED_OFFSET = 10_000
FINAL_EVAL_SEED_OFFSET = 20_000


class GreedyPolicy(Protocol):
    """Allt en utvärdering behöver av en agent, så att DQN och PPO mäts med samma kod."""

    def greedy_action(self, state: np.ndarray) -> int: ...


@dataclass(frozen=True)
class EvaluationResult:
    scores: tuple[float, ...]

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores))

    @property
    def std(self) -> float:
        return float(np.std(self.scores))

    @property
    def lowest(self) -> float:
        return min(self.scores)

    @property
    def highest(self) -> float:
        return max(self.scores)

    @property
    def success_rate(self) -> float:
        return float(np.mean([score >= SUCCESS_SCORE for score in self.scores]))

    @property
    def is_solved(self) -> bool:
        return self.mean >= SUCCESS_SCORE

    def summary(self) -> str:
        return (
            f"medel {self.mean:7.1f} ± {self.std:5.1f} | "
            f"min {self.lowest:7.1f} | max {self.highest:7.1f} | "
            f"lyckade {self.success_rate:.0%}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "episodes": len(self.scores),
            "mean": self.mean,
            "std": self.std,
            "min": self.lowest,
            "max": self.highest,
            "success_rate": self.success_rate,
        }


class Evaluator:
    """Spelar ett fast antal landningar med ren greedy-policy. Varje landning får ett
    eget fast frö, så två utvärderingar av samma agent ger samma resultat."""

    def __init__(
        self, env_id: str, episodes: int, seed: int, render_mode: str | None = None
    ) -> None:
        self.env_id = env_id
        self.episodes = episodes
        self.seed = seed
        self.render_mode = render_mode

    def evaluate(self, agent: GreedyPolicy) -> EvaluationResult:
        with make_env(self.env_id, self.render_mode) as env:
            scores = [
                self._play_episode(agent, env, self.seed + i, None) for i in range(self.episodes)
            ]
        return EvaluationResult(tuple(scores))

    def evaluate_with_transitions(self, agent: GreedyPolicy) -> tuple[EvaluationResult, Batch]:
        """Som `evaluate`, men returnerar också alla övergångar som spelades. De är data agenten
        aldrig lärt sig av (andra landningar än träningens), så förlusten på dem är en
        valideringsförlust."""
        with make_env(self.env_id, self.render_mode) as env:
            state_size, _ = env_dimensions(env)
            memory = ReplayBuffer(
                self.episodes * env.spec.max_episode_steps, state_size, np.random.default_rng(0)
            )
            scores = [
                self._play_episode(agent, env, self.seed + i, memory) for i in range(self.episodes)
            ]
        return EvaluationResult(tuple(scores)), memory.everything()

    @staticmethod
    def _play_episode(
        agent: GreedyPolicy, env: gym.Env, seed: int, memory: ReplayBuffer | None
    ) -> float:
        state, _ = env.reset(seed=seed)
        total_reward = 0.0
        done = False
        while not done:
            action = agent.greedy_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            if memory is not None:
                memory.add(state, action, float(reward), next_state, terminated)
            state = next_state
            total_reward += float(reward)
            done = terminated or truncated
        return total_reward


@dataclass(frozen=True)
class EvaluationProtocol:
    """Hur en körning mäts: en snabb löpande utvärdering (för att välja bästa modellen) och en
    slututvärdering på andra landningar (för att rapportera resultatet). DQN och PPO använder
    samma protokoll, så deras siffror går att jämföra."""

    running: Evaluator
    final: Evaluator

    @classmethod
    def for_run(cls, env_id: str, seed: int, running_episodes: int, final_episodes: int) -> Self:
        return cls(
            running=Evaluator(env_id, running_episodes, seed + EVAL_SEED_OFFSET),
            final=Evaluator(env_id, final_episodes, seed + FINAL_EVAL_SEED_OFFSET),
        )
