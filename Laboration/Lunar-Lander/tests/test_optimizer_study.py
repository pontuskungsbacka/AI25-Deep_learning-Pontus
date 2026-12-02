import matplotlib.pyplot as plt
import pandas as pd
import pytest
import torch

from lunar_lander.comparison import Category, Group, Overview
from lunar_lander.config import OptimizerKind
from lunar_lander.experiment_catalog import (
    ADAM_KEY,
    CONFIRMATION,
    CONFIRMATION_CANDIDATES,
    FRESH_REFERENCE_KEY,
    OPTIMIZER_GRID,
    SELECTION,
    default_categories,
    default_groups,
)
from lunar_lander.optimizer_demo import Landscape, best_trace, plot_demo, trace
from lunar_lander.optimizer_study import (
    GroupEvaluations,
    OptimizerStudy,
    _figure_file,
    confirmation_threshold,
    loss_table,
    plot_learning_rate_sweep,
    plot_loss_against_score,
    plot_loss_curves,
    plot_summary_scores,
    plot_train_val_comparison,
    stage_two_candidates,
    train_val_table,
)
from lunar_lander.run_directory import RunDirectory


def write_run(runs, name, seed, optimizer, learning_rate, final, losses):
    """En körning med fyra episoder och två utvärderingar. `losses` = [(val, replay)] per
    utvärdering; poängen följer slutpoängen."""
    run = RunDirectory.create_at(
        str(runs),
        name,
        {
            "agent": {"optimizer": optimizer, "learning_rate": learning_rate},
            "training": {"seed": seed},
        },
    )
    for episode in range(1, 5):
        run.log_episode(episode=episode, reward=episode * 10, steps=100, epsilon=0,
                        mean_loss=float(episode), mean_reward_100=0)  # fmt: skip
    for episode, (val, replay) in zip((2, 4), losses, strict=True):
        run.log_evaluation(episode=episode, mean=final, std=0, min=0, max=0, success_rate=0,
                           val_loss=val, replay_loss=replay)  # fmt: skip
    run.write_summary(
        {
            "env_steps": 400,
            "training_seconds": 1.0,
            "final_evaluation": {"mean": final, "success_rate": 0.5},
        }
    )


@pytest.fixture
def overview(tmp_path):
    write_run(tmp_path, "adam-s1", 1, "adam", 6.3e-4, 250.0, [(2.0, 1.0), (1.0, 1.0)])
    write_run(tmp_path, "adam-s2", 2, "adam", 6.3e-4, 260.0, [(2.0, 1.0), (1.0, 1.0)])
    write_run(tmp_path, "sgd-a-s1", 1, "sgd", 0.01, 100.0, [(8.0, 2.0), (6.0, 2.0)])
    write_run(tmp_path, "sgd-a-s2", 2, "sgd", 0.01, 120.0, [(8.0, 2.0), (6.0, 2.0)])
    write_run(tmp_path, "sgd-b-s1", 1, "sgd", 0.1, 200.0, [(4.0, 2.0), (3.0, 2.0)])
    write_run(tmp_path, "sgd-b-s2", 2, "sgd", 0.1, 210.0, [(4.0, 2.0), (3.0, 2.0)])
    groups = {
        "adam": Group("adam", "Adam", ("adam-s1", "adam-s2")),
        "sgd-a": Group("sgd-a", "SGD 0,01", ("sgd-a-s1", "sgd-a-s2")),
        "sgd-b": Group("sgd-b", "SGD 0,1", ("sgd-b-s1", "sgd-b-s2")),
    }
    categories = (Category("Fråga", "?", ("sgd-a", "sgd-b"), reference_key="adam"),)
    return Overview.from_runs(tmp_path, groups, categories)


def test_group_result_exposes_the_optimizer_and_learning_rate(overview):
    assert (overview.results["sgd-b"].optimizer, overview.results["sgd-b"].learning_rate) == (
        "sgd",
        0.1,
    )


def test_loss_table_summarises_the_late_evaluations_and_the_validation_gap(overview):
    table = loss_table([overview.results["adam"], overview.results["sgd-b"]]).set_index("optimizer")

    assert table.loc["Adam", "val_loss"] == pytest.approx(
        1.0
    )  # senare hälften = sista utvärderingen
    assert table.loc["Adam", "gap"] == pytest.approx(1.0)  # val = minne: ingen skillnad
    assert table.loc["SGD", "gap"] == pytest.approx(1.5)  # 3 mot 2: sämre på ny data
    assert table.loc["SGD", "train_loss"] == pytest.approx(3.5)  # medel av episod 3–4: 3 och 4


def test_train_val_table_puts_the_reward_measures_next_to_the_losses(overview):
    table = train_val_table([overview.results["adam"], overview.results["sgd-b"]])

    assert list(table.columns) == [
        "optimizer", "learning_rate", "n", "train_loss", "replay_loss", "val_loss",
        "train_reward", "score", "gap",
    ]  # fmt: skip
    sgd = table.set_index("optimizer").loc["SGD"]
    assert sgd["score"] == pytest.approx(205.0)  # medel av slutpoängen 200 och 210
    assert sgd["train_reward"] == pytest.approx(35.0)  # episod 3–4 ger belöning 30 och 40
    assert sgd["gap"] == pytest.approx(1.5)  # samma gap som i `loss_table`


def test_group_evaluations_mark_the_second_half_of_each_run_as_late(overview):
    points = GroupEvaluations.of(overview.results["adam"]).points

    assert points.groupby("run")["late"].apply(list).tolist() == [[False, True]] * 2


def test_all_study_figures_are_written(overview, tmp_path):
    groups = [overview.results[key] for key in ("adam", "sgd-a", "sgd-b")]
    sweep, curves, scatter = (tmp_path / f"{name}.png" for name in ("sweep", "curves", "scatter"))

    plot_learning_rate_sweep(groups[1:], groups[0], sweep)
    plot_loss_curves(groups, curves)
    plot_loss_against_score(groups, scatter)

    assert all(path.stat().st_size > 0 for path in (sweep, curves, scatter))


def test_summary_and_train_val_figures_are_written(overview, tmp_path):
    adam, slow, fast = (overview.results[key] for key in ("adam", "sgd-a", "sgd-b"))
    summary, train_val = tmp_path / "summary.png", tmp_path / "train_val.png"

    plot_summary_scores([(adam, "urval"), (slow, "urval"), (fast, "bekräftelse")], adam, summary)
    plot_train_val_comparison([adam, slow, fast], train_val)

    assert summary.stat().st_size > 0 and train_val.stat().st_size > 0


def test_a_failing_drawing_still_closes_the_figure(tmp_path):
    open_before = len(plt.get_fignums())

    with pytest.raises(RuntimeError), _figure_file(tmp_path / "x.png"):
        raise RuntimeError("ritningen misslyckades")

    assert len(plt.get_fignums()) == open_before
    assert not (tmp_path / "x.png").exists()


def square_valley() -> Landscape:
    return Landscape(
        "Dal",
        "test",
        lambda p: p[0] ** 2 + 4 * p[1] ** 2,
        start=(2.0, 1.0),
        x_range=(-3.0, 3.0),
        y_range=(-2.0, 2.0),
        steps=30,
    )


def test_trace_lowers_the_loss_for_a_sensible_learning_rate():
    path, losses = trace(square_valley(), OptimizerKind.SGD, 0.05)
    assert len(path) == 31 and path[0].tolist() == [2.0, 1.0]
    assert losses[-1] < losses[0] / 5


def test_best_trace_skips_diverging_rates_and_demo_figure_is_written(tmp_path):
    learning_rate, _, losses = best_trace(square_valley(), OptimizerKind.SGD)
    assert learning_rate < 0.25  # över 0,25 spricker SGD på den brantaste riktningen (8·lr > 2)
    assert torch.isfinite(torch.tensor(losses)).all()

    plot_demo(tmp_path / "demo.png", (square_valley(),))
    assert (tmp_path / "demo.png").stat().st_size > 0


def test_stage_two_takes_the_best_rate_of_each_competitive_optimizer(tmp_path):
    plan = {  # namn: (optimerare, lr, slutpoäng)
        "adam": ("adam", 6.3e-4, 260.0),
        "rms-lo": ("rmsprop", 1e-4, 200.0),
        "rms-hi": ("rmsprop", 3e-4, 255.0),  # bäst av RMSProp, inom 10 poäng
        "mom": ("momentum", 3e-3, 251.0),  # precis över gränsen 250
        "nes": ("nesterov", 1e-2, 249.0),  # precis under gränsen
        "sgd": ("sgd", 3e-2, 100.0),
    }
    groups = {}
    for name, (optimizer, learning_rate, final) in plan.items():
        for seed in (1, 2):
            write_run(tmp_path, f"{name}-s{seed}", seed, optimizer, learning_rate, final,
                      [(1.0, 1.0), (1.0, 1.0)])  # fmt: skip
        groups[name] = Group(name, name, (f"{name}-s1", f"{name}-s2"))
    categories = (Category("Fråga", "?", tuple(k for k in plan if k != "adam"), "adam"),)
    overview = Overview.from_runs(tmp_path, groups, categories)

    chosen = stage_two_candidates(
        [overview.results[key] for key in plan if key != "adam"], overview.results["adam"]
    )

    assert [(r.optimizer, r.learning_rate) for r in chosen] == [
        ("rmsprop", 3e-4),
        ("momentum", 3e-3),
    ]
    assert confirmation_threshold(len(chosen)) == pytest.approx(0.025)


@pytest.fixture
def study(tmp_path):
    """Hela studien i miniatyr: katalogens riktiga gruppnamn, små körningar. Momentum 1e-3 får
    +20 poäng mot Adam på de nya frön, resten −10."""
    catalog = default_groups()
    plan = [(ADAM_KEY, "adam", 6.3e-4, 250.0), (FRESH_REFERENCE_KEY, "adam", 6.3e-4, 250.0)]
    plan += [
        (SELECTION.group_key(kind, rate), kind.value, float(rate), 240.0)
        for kind, rates in OPTIMIZER_GRID.items()
        for rate in rates
    ]
    plan += [
        (CONFIRMATION.group_key(kind, rate), kind.value, float(rate),
         270.0 if kind is OptimizerKind.MOMENTUM else 240.0)
        for kind, rate in CONFIRMATION_CANDIDATES
    ]  # fmt: skip
    for key, optimizer, rate, final in plan:
        for name in catalog[key].run_names:
            seed = int(name.rsplit("-s", 1)[1])
            write_run(tmp_path, name, seed, optimizer, rate, final + seed % 3,
                      [(2.0, 1.0), (1.0, 1.0)])  # fmt: skip
    overview = Overview.from_runs(tmp_path, catalog, default_categories())
    return OptimizerStudy(overview)


def test_the_confirmation_rule_needs_a_positive_difference_and_a_small_p(study):
    table = study.confirmation_table().set_index("optimizer")

    assert study.confirmation_limit == pytest.approx(0.05 / 3)
    assert table.loc["momentum", "delta"] == pytest.approx(20.0)
    assert bool(table.loc["momentum", "confirmed"])
    assert not table.loc[["adagrad", "nesterov"], "confirmed"].any()  # −10: fel tecken


def test_summary_entries_follow_adam_with_selection_and_confirmation_for_each_optimizer(study):
    entries = study.summary_entries()

    assert [(r.optimizer, stage) for r, stage in entries[:2]] == [
        ("adam", "urval\nfrö 1–3"),
        ("adam", "bekräftelse\nfrö 9–16"),
    ]
    assert [r.optimizer for r, stage in entries[2:] if stage.startswith("urval")] == [
        "adagrad", "momentum", "nesterov", "rmsprop", "sgd",
    ]  # fmt: skip
    assert sum(stage.startswith("bekräftelse") for _, stage in entries) == 4  # Adam + tre


def test_write_all_writes_every_figure_and_table(study, tmp_path):
    out = tmp_path / "ut"
    out.mkdir()

    written = study.write_all(out)

    assert len(written) == 9 and all(path.stat().st_size > 0 for path in written)
    assert set(pd.read_csv(out / "optimerare-urval.csv")["optimizer"]) == {
        "adagrad", "momentum", "nesterov", "rmsprop", "sgd",
    }  # fmt: skip


def test_a_study_without_all_its_runs_says_which_group_is_missing(tmp_path):
    for name in default_groups()[ADAM_KEY].run_names:  # bara Adam är färdig
        write_run(tmp_path, name, 1, "adam", 6.3e-4, 250.0, [(2.0, 1.0), (1.0, 1.0)])
    overview = Overview.from_runs(tmp_path, default_groups(), default_categories())

    with pytest.raises(ValueError, match=FRESH_REFERENCE_KEY):
        OptimizerStudy(overview)
