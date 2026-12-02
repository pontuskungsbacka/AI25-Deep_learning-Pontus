"""Träningsloopen: spelar episoder, utvärderar, sparar checkpoints och loggar."""

import time
from collections import deque
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from .agent import DQNAgent
from .checkpoint import Checkpoint, TrainingProgress
from .config import TrainingConfig
from .environment import make_env
from .evaluation import EvaluationProtocol, EvaluationResult
from .exploration import EpsilonSchedule
from .run_directory import ROLLING_WINDOW, RunDirectory
from .video import TrainingVideo

# Antal övergångar ur erfarenhetsminnet som förlusten mäts på vid varje utvärdering.
REPLAY_SAMPLE = 2_048


@dataclass(frozen=True)
class EpisodeResult:
    reward: float
    steps: int
    mean_loss: float
    epsilon: float  # värdet när episoden började


@dataclass(frozen=True)
class TrainingSummary:
    """Vad en körning gav. `training_seconds` är väggklocktid för själva träningsloopen
    (inklusive löpande utvärdering och filmning, exklusive slututvärderingen)."""

    episodes_trained: int
    episodes_done: int
    env_steps: int
    training_seconds: float
    video_seconds: float
    solved: bool
    best_eval_score: float | None
    final_evaluation: EvaluationResult

    def to_dict(self) -> dict[str, Any]:
        content = {field.name: getattr(self, field.name) for field in fields(self)}
        content["final_evaluation"] = self.final_evaluation.to_dict()
        return content


class Trainer:
    def __init__(
        self,
        agent: DQNAgent,
        config: TrainingConfig,
        run_directory: RunDirectory,
        progress: TrainingProgress | None = None,
    ) -> None:
        self.agent = agent
        self.config = config
        self.run_directory = run_directory
        self.progress = progress or TrainingProgress(epsilon=config.epsilon_start)
        self._epsilon_schedule = EpsilonSchedule.from_config(config)
        self._protocol = EvaluationProtocol.for_run(
            config.env_id, config.seed, config.eval_episodes, config.final_eval_episodes
        )
        self._recent_rewards: deque[float] = deque(maxlen=ROLLING_WINDOW)
        self._episodes_trained = 0
        self._env_steps = 0
        self._started_at = 0.0
        # Bästa utvärderingen gäller per körning, eftersom best.pt skrivs i körningens egen mapp.
        self._best_eval_score: float | None = None

    def run(self) -> TrainingSummary:
        """Tränar `config.episodes` nya episoder. Ctrl+C avbryter snyggt och sparar."""
        torch.set_num_threads(self.config.torch_threads)
        self._started_at = time.monotonic()
        first_episode = self.progress.episodes_done + 1
        last_episode = self.progress.episodes_done + self.config.episodes
        with make_env(self.config.env_id) as env:
            video = TrainingVideo(
                self.config.env_id,
                self.run_directory.video,
                self.config.video_every,
                env.metadata["render_fps"],
                first_episode,
                last_episode,
            )
            with video:
                try:
                    self._train_episodes(env, video, first_episode, last_episode)
                except KeyboardInterrupt:
                    print("\nAvbrutet av användaren, sparar läget.")
        training_seconds = time.monotonic() - self._started_at
        self._save_checkpoint(self.run_directory.last_checkpoint, include_replay_buffer=True)
        return self._summarize(training_seconds, video.seconds_spent)

    def _train_episodes(
        self, env: gym.Env, video: TrainingVideo, first_episode: int, last_episode: int
    ) -> None:
        for episode in range(first_episode, last_episode + 1):
            record = video.wants(episode)
            reset_seed = self.config.seed + episode if record or episode == first_episode else None
            result = self._play_episode(
                video.env if record else env, episode, reset_seed, video if record else None
            )
            self._finish_episode(episode, result)
            budget_spent = self._is_step_budget_spent()
            if budget_spent or self._is_evaluation_due(episode, last_episode):
                solved = self._evaluate_and_checkpoint(episode)
                if solved and self.config.stop_when_solved:
                    return
            if budget_spent:
                return

    def _play_episode(
        self, env: gym.Env, episode: int, reset_seed: int | None, video: TrainingVideo | None
    ) -> EpisodeResult:
        """Spelar och tränar på en episod. Anges `video` filmas den."""
        state, _ = env.reset(seed=reset_seed)
        epsilon_at_start = self.progress.epsilon
        total_reward, steps, losses = 0.0, 0, []
        done = False
        while not done:
            action = self.agent.act(state, self.progress.epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            loss = self.agent.observe(state, action, float(reward), next_state, terminated)
            if loss is not None:
                losses.append(loss)
            self.progress.epsilon = self._epsilon_schedule.after_step(self.progress.epsilon)
            state = next_state
            total_reward += float(reward)
            steps += 1
            done = terminated or truncated
            if video is not None:
                video.capture(
                    f"Träning, episod {episode} | steg {steps} | belöning {total_reward:.0f} "
                    f"| epsilon {self.progress.epsilon:.2f}",
                )
        self._env_steps += steps
        mean_loss = float(np.mean(losses)) if losses else np.nan
        return EpisodeResult(total_reward, steps, mean_loss, epsilon_at_start)

    def _finish_episode(self, episode: int, result: EpisodeResult) -> None:
        self._recent_rewards.append(result.reward)
        mean_reward = float(np.mean(self._recent_rewards))
        self.run_directory.log_episode(
            episode=episode,
            reward=result.reward,
            steps=result.steps,
            epsilon=result.epsilon,
            mean_loss=result.mean_loss,
            mean_reward_100=mean_reward,
        )
        if episode % self.config.log_every == 0:
            print(
                f"Episod {episode:5d} | belöning {result.reward:8.1f} | "
                f"medel{ROLLING_WINDOW} {mean_reward:8.1f} | epsilon {result.epsilon:.3f} | "
                f"{time.monotonic() - self._started_at:6.0f} s"
            )
        self._episodes_trained += 1
        self.progress.episodes_done = episode
        self.progress.epsilon = self._epsilon_schedule.after_episode(self.progress.epsilon)

    def _is_evaluation_due(self, episode: int, last_episode: int) -> bool:
        return episode % self.config.eval_every == 0 or episode == last_episode

    def _is_step_budget_spent(self) -> bool:
        budget = self.config.max_env_steps
        return budget > 0 and self._env_steps >= budget

    def _evaluate_and_checkpoint(self, episode: int) -> bool:
        """Utvärderar, sparar bästa agenten och returnerar om uppgiften är löst."""
        result, held_out = self._protocol.running.evaluate_with_transitions(self.agent)
        val_loss = self.agent.measure_loss(held_out)
        replay_loss = self.agent.measure_loss(self.agent.replay_buffer.evenly_spaced(REPLAY_SAMPLE))
        print(
            f"  Utvärdering efter episod {episode}: {result.summary()} | "
            f"förlust val {val_loss:.3f}, minne {replay_loss:.3f}"
        )
        self.run_directory.log_evaluation(
            episode=episode,
            mean=result.mean,
            std=result.std,
            min=result.lowest,
            max=result.highest,
            success_rate=result.success_rate,
            val_loss=val_loss,
            replay_loss=replay_loss,
        )
        if self._best_eval_score is None or result.mean > self._best_eval_score:
            self._best_eval_score = result.mean
            self._save_checkpoint(self.run_directory.best_checkpoint, include_replay_buffer=False)
        self._save_checkpoint(self.run_directory.last_checkpoint, include_replay_buffer=True)
        return result.is_solved

    def _save_checkpoint(self, path: Path, include_replay_buffer: bool) -> None:
        Checkpoint.from_agent(self.agent, self.progress, include_replay_buffer).save(path)

    def _summarize(self, training_seconds: float, video_seconds: float) -> TrainingSummary:
        """Slututvärderar den bästa agenten på fler landningar och skriver summary.json."""
        final_evaluation = self._protocol.final.evaluate(self._best_agent_or_current())
        summary = TrainingSummary(
            episodes_trained=self._episodes_trained,
            episodes_done=self.progress.episodes_done,
            env_steps=self._env_steps,
            training_seconds=training_seconds,
            video_seconds=video_seconds,
            solved=final_evaluation.is_solved,
            best_eval_score=self._best_eval_score,
            final_evaluation=final_evaluation,
        )
        self.run_directory.write_summary(summary.to_dict())
        return summary

    def _best_agent_or_current(self) -> DQNAgent:
        best_path = self.run_directory.best_checkpoint
        if not best_path.exists():
            return self.agent
        return Checkpoint.load(best_path).restore_agent(self.config.seed)
