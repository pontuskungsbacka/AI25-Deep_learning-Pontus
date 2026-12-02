import pytest

from lunar_lander.cli import main
from lunar_lander.config import DecayUnit, TrainingConfig
from lunar_lander.exploration import EpsilonSchedule


def test_per_episode_schedule_only_decays_after_an_episode():
    schedule = EpsilonSchedule(end=0.1, decay=0.5, per=DecayUnit.EPISODE)
    assert schedule.after_step(1.0) == 1.0
    assert schedule.after_episode(1.0) == 0.5


def test_per_step_schedule_only_decays_after_a_step():
    schedule = EpsilonSchedule(end=0.1, decay=0.5, per=DecayUnit.STEP)
    assert schedule.after_step(1.0) == 0.5
    assert schedule.after_episode(1.0) == 1.0


@pytest.mark.parametrize("per", [DecayUnit.EPISODE, DecayUnit.STEP])
def test_schedule_never_goes_below_the_floor(per):
    schedule = EpsilonSchedule(end=0.1, decay=0.5, per=per)
    assert schedule.after_step(0.15) >= 0.1
    assert schedule.after_episode(0.15) >= 0.1


def test_schedule_is_built_from_the_training_config():
    config = TrainingConfig(epsilon_end=0.2, epsilon_decay=0.9, epsilon_decay_per=DecayUnit.STEP)
    assert EpsilonSchedule.from_config(config) == EpsilonSchedule(0.2, 0.9, DecayUnit.STEP)


def test_config_turns_a_plain_string_into_a_decay_unit():
    assert TrainingConfig(epsilon_decay_per="step").epsilon_decay_per is DecayUnit.STEP


def test_config_rejects_an_unknown_decay_unit():
    with pytest.raises(ValueError):
        TrainingConfig(epsilon_decay_per="minute")


def test_training_decays_epsilon_after_every_step(tmp_path):
    """Efter episod 1 ska epsilon ha multiplicerats med decay en gång per steg."""
    runs = tmp_path / "runs"
    main(
        [
            "train",
            "--run-name", "per-step",
            "--output-dir", str(runs),
            "--episodes", "2",
            "--epsilon-decay-per", "step",
            "--epsilon-decay", "0.99",
            "--epsilon-end", "0.0",
            "--hidden-size", "8",
            "--batch-size", "4",
            "--warmup-steps", "4",
            "--buffer-capacity", "500",
            "--video-every", "0",
            "--eval-every", "2",
            "--eval-episodes", "1",
            "--final-eval-episodes", "1",
        ]
    )  # fmt: skip
    rows = [
        line.split(",") for line in (runs / "per-step" / "episodes.csv").read_text().splitlines()
    ]
    steps_in_first_episode = int(rows[1][2])
    assert float(rows[1][3]) == pytest.approx(1.0)
    assert float(rows[2][3]) == pytest.approx(0.99**steps_in_first_episode)
