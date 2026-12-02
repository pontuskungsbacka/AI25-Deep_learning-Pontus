"""PPO som jämförelse med DQN: samma miljö, samma utvärdering, samma körningsmapp.

PPO-algoritmen kommer från Stable-Baselines3. Den här modulen lägger bara till det som gör
jämförelsen rättvis: Zoos inställningar, samma utvärderingslandningar som DQN och samma
urvalsregel (bästa modellen på en löpande utvärdering, slututvärderad på nya landningar).
"""

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from .config import PpoConfig
from .evaluation import EvaluationProtocol, EvaluationResult, Evaluator
from .run_directory import CsvLog, RunDirectory

EVALUATION_COLUMNS = ["env_steps", "mean", "std", "min", "max", "success_rate"]


class PpoPolicy:
    """Gör en tränad PPO-modell till en `GreedyPolicy`: den mest sannolika handlingen."""

    def __init__(self, model: PPO) -> None:
        self._model = model

    def greedy_action(self, state: np.ndarray) -> int:
        action, _ = self._model.predict(state, deterministic=True)
        return int(action)


class BestModelKeeper(BaseCallback):
    """Utvärderar efter varje insamling (rollout), loggar och sparar den bästa modellen."""

    def __init__(self, evaluator: Evaluator, log: CsvLog, best_path: Path) -> None:
        super().__init__()
        self._evaluator = evaluator
        self._log = log
        self._best_path = best_path
        self.best_score: float | None = None

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        result = self._evaluator.evaluate(PpoPolicy(self.model))
        self._log.append(
            env_steps=self.num_timesteps,
            mean=result.mean,
            std=result.std,
            min=result.lowest,
            max=result.highest,
            success_rate=result.success_rate,
        )
        print(f"Steg {self.num_timesteps:8d} | utvärdering: {result.summary()}", flush=True)
        if self.best_score is None or result.mean > self.best_score:
            self.best_score = result.mean
            self.model.save(self._best_path)


class PpoTrainer:
    def __init__(self, config: PpoConfig) -> None:
        self.config = config
        self._protocol = EvaluationProtocol.for_run(
            config.env_id, config.seed, config.eval_episodes, config.final_eval_episodes
        )

    def run(self) -> dict[str, Any]:
        """Tränar, slututvärderar och skriver `summary.json` i samma form som DQN-körningarna."""
        config = self.config
        torch.set_num_threads(config.torch_threads)
        run = RunDirectory.create_at(
            config.output_dir, config.run_name, {"algorithm": "ppo", "ppo": config.to_dict()}
        )
        best_path = run.path / "best.zip"
        keeper = BestModelKeeper(
            self._protocol.running, CsvLog(run.evaluations_csv, EVALUATION_COLUMNS), best_path
        )
        model = self._build_model()

        started_at = time.monotonic()
        model.learn(total_timesteps=config.total_steps, callback=keeper)
        training_seconds = time.monotonic() - started_at
        model.save(run.path / "last.zip")

        summary = {
            "algorithm": "ppo",
            "env_steps": model.num_timesteps,
            "training_seconds": training_seconds,
            "best_eval_score": keeper.best_score,
            "final_evaluation": self._final(PPO.load(best_path, device="cpu")).to_dict(),
            "last_model_evaluation": self._final(model).to_dict(),
        }
        run.write_summary(summary)
        return summary

    def _build_model(self) -> PPO:
        config = self.config
        env = make_vec_env(config.env_id, n_envs=config.n_envs, seed=config.seed)
        return PPO(
            "MlpPolicy",
            env,
            n_steps=config.n_steps,
            batch_size=config.batch_size,
            n_epochs=config.n_epochs,
            gamma=config.gamma,
            gae_lambda=config.gae_lambda,
            ent_coef=config.ent_coef,
            seed=config.seed,
            device="cpu",
            verbose=0,
        )

    def _final(self, model: PPO) -> EvaluationResult:
        return self._protocol.final.evaluate(PpoPolicy(model))
