"""Hela kedjan med riktiga men mycket små körningar (några episoder)."""

import json

import pytest

from lunar_lander.cli import main
from lunar_lander.config import AgentConfig, TrainingConfig

TINY_AGENT = ["--hidden-size", "8", "--batch-size", "4", "--warmup-steps", "4"]
TINY_AGENT += ["--buffer-capacity", "500"]
TINY_EVALUATION = ["--eval-every", "1", "--eval-episodes", "1", "--final-eval-episodes", "1"]


def train(runs, name, *extra):
    main(["train", "--run-name", name, "--output-dir", str(runs), *TINY_EVALUATION, *extra])


@pytest.fixture(scope="module")
def first_run(tmp_path_factory):
    """En körning på två filmade episoder. Delas av testerna nedan, eftersom den kostar tid."""
    runs = tmp_path_factory.mktemp("runs")
    train(runs, "first", *TINY_AGENT, "--episodes", "2", "--video-every", "1")
    return runs, runs / "first"


def test_a_run_writes_all_its_files(first_run):
    _, run = first_run
    expected = ["config.json", "episodes.csv", "evaluations.csv", "best.pt", "last.pt"]
    expected += ["summary.json", "learning_curve.png", "training.mp4"]
    for name in expected:
        assert (run / name).exists(), name


def test_each_evaluation_logs_validation_and_replay_loss_and_the_chosen_optimizer(first_run):
    _, run = first_run
    header, row = (run / "evaluations.csv").read_text().splitlines()[:2]
    values = dict(zip(header.split(","), row.split(","), strict=True))
    assert float(values["val_loss"]) >= 0.0 and float(values["replay_loss"]) >= 0.0
    assert json.loads((run / "config.json").read_text())["agent"]["optimizer"] == "adam"


def test_training_runs_with_a_non_default_optimizer(tmp_path):
    train(tmp_path, "rms", *TINY_AGENT, "--optimizer", "rmsprop", "--episodes", "2",
          "--video-every", "0")  # fmt: skip
    config = json.loads((tmp_path / "rms" / "config.json").read_text())
    assert config["agent"]["optimizer"] == "rmsprop"
    assert (tmp_path / "rms" / "summary.json").exists()


def test_resume_continues_the_episode_numbering_and_the_epsilon_schedule(first_run):
    runs, run = first_run
    train(runs, "second", "--resume", str(run / "last.pt"), "--episodes", "2", "--video-every", "0")
    rows = (runs / "second" / "episodes.csv").read_text().splitlines()
    first, second = (row.split(",") for row in rows[1:3])
    assert first[0] == "3"  # numreringen fortsätter från förra körningens sista episod
    assert float(second[3]) == pytest.approx(float(first[3]) * TrainingConfig().epsilon_decay)
    assert (runs / "second" / "best.pt").exists()  # skrivs även efter en återupptagning


def test_plot_and_evaluate_work_on_a_finished_run(first_run, capsys):
    _, run = first_run
    (run / "learning_curve.png").unlink()
    main(["plot", str(run)])
    assert (run / "learning_curve.png").exists()
    main(["evaluate", str(run / "best.pt"), "--episodes", "1"])
    assert "medel" in capsys.readouterr().out


def test_plot_refuses_a_folder_that_is_not_a_run(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(["plot", str(tmp_path)])
    assert list(tmp_path.iterdir()) == []


def test_step_budget_stops_training_after_the_episode_that_reaches_it(tmp_path):
    train(
        tmp_path, "budget", *TINY_AGENT, "--video-every", "0", "--episodes", "1000",
        "--max-env-steps", "300", "--no-stop-when-solved",
    )  # fmt: skip
    run = tmp_path / "budget"
    summary = json.loads((run / "summary.json").read_text())
    steps = [int(row.split(",")[2]) for row in (run / "episodes.csv").read_text().splitlines()[1:]]
    assert sum(steps) >= 300 > sum(steps[:-1])  # den sista episoden är den som passerar budgeten
    assert summary["env_steps"] == sum(steps)
    last_evaluation = (run / "evaluations.csv").read_text().splitlines()[-1]
    assert last_evaluation.startswith(f"{summary['episodes_done']},")  # slututvärdering vid stoppet


@pytest.mark.parametrize(
    "build",
    [
        lambda: AgentConfig(gamma=1.5),
        lambda: AgentConfig(batch_size=0),
        lambda: AgentConfig(learning_rate=0.0),
        lambda: TrainingConfig(epsilon_start=0.1, epsilon_end=0.5),
        lambda: TrainingConfig(final_eval_episodes=0),
        lambda: TrainingConfig(max_env_steps=-1),
    ],
    ids=["gamma", "batch", "learning-rate", "epsilon-order", "final-eval", "step-budget"],
)
def test_invalid_config_values_are_rejected(build):
    with pytest.raises(ValueError):
        build()
