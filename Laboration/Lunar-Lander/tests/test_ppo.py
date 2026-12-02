import json

import numpy as np
import pytest

from lunar_lander.cli import main
from lunar_lander.config import PpoConfig
from lunar_lander.evaluation import Evaluator
from lunar_lander.ppo import PpoPolicy


class StubModel:
    """Efterliknar Stable-Baselines3: `predict` ger (handling, tillstånd)."""

    def predict(self, state, deterministic):
        assert deterministic
        return np.array(2), None


def test_default_settings_are_valid():
    PpoConfig()


@pytest.mark.parametrize(
    "overrides",
    [{"batch_size": 100}, {"total_steps": 0}, {"gamma": 0.0}, {"ent_coef": -0.1}],
)
def test_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        PpoConfig(**overrides)


def test_ppo_policy_gives_a_plain_int_and_works_with_the_evaluator():
    policy = PpoPolicy(StubModel())
    assert policy.greedy_action(np.zeros(8, dtype=np.float32)) == 2
    assert len(Evaluator("LunarLander-v3", 1, 7).evaluate(policy).scores) == 1


def test_ppo_run_writes_the_same_files_as_a_dqn_run(tmp_path):
    runs = tmp_path / "runs"
    main(
        [
            "ppo",
            "--run-name", "ppo-smoke",
            "--output-dir", str(runs),
            "--total-steps", "256",
            "--n-envs", "2",
            "--n-steps", "64",
            "--batch-size", "32",
            "--eval-episodes", "1",
            "--final-eval-episodes", "2",
        ]
    )  # fmt: skip
    run = runs / "ppo-smoke"
    summary = json.loads((run / "summary.json").read_text())
    assert summary["env_steps"] >= 256
    assert summary["final_evaluation"]["episodes"] == 2
    assert {"mean", "success_rate"} <= summary["final_evaluation"].keys()
    assert (run / "best.zip").exists() and (run / "last.zip").exists()
    header = (run / "evaluations.csv").read_text().splitlines()[0]
    assert header == "env_steps,mean,std,min,max,success_rate"
