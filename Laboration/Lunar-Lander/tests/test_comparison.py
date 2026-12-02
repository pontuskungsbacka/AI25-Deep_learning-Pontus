import numpy as np
import pytest

from lunar_lander.cli import main
from lunar_lander.comparison import Category, Group, Overview, exact_permutation_p
from lunar_lander.run_data import RunLoader
from lunar_lander.run_directory import CsvLog, RunDirectory

REFERENCE = "ref"


def write_dqn_run(
    runs, name, seed, final_mean, episode_steps=(100, 100, 100, 100), means=(50, 210)
):
    """Skapar en körningsmapp med samma klass som riktiga körningar använder. Utvärderingarna
    fördelas jämnt över episoderna."""
    run = RunDirectory.create_at(
        str(runs), name, {"agent": {}, "training": {"seed": seed, "output_dir": str(runs)}}
    )
    for episode, steps in enumerate(episode_steps, start=1):
        run.log_episode(episode=episode, reward=0, steps=steps, epsilon=0, mean_loss=0,
                        mean_reward_100=0)  # fmt: skip
    for index, mean in enumerate(means, start=1):
        episode = len(episode_steps) * index // len(means)
        run.log_evaluation(episode=episode, mean=mean, std=0, min=0, max=0, success_rate=0,
                           val_loss=0, replay_loss=0)  # fmt: skip
    write_summary(run, sum(episode_steps), 10.0, final_mean, 0.9)
    return run


def write_ppo_run(runs, name, seed, final_mean):
    run = RunDirectory.create_at(str(runs), name, {"algorithm": "ppo", "ppo": {"seed": seed}})
    log = CsvLog(run.evaluations_csv, ["env_steps", "mean", "std", "min", "max", "success_rate"])
    for steps, mean in [(1000, -5), (2000, 230)]:
        log.append(env_steps=steps, mean=mean, std=0, min=0, max=0, success_rate=0)
    write_summary(run, 2000, 30.0, final_mean, 1.0)
    return run


def write_summary(run, env_steps, seconds, final_mean, success_rate):
    run.write_summary(
        {
            "env_steps": env_steps,
            "training_seconds": seconds,
            "final_evaluation": {"mean": final_mean, "success_rate": success_rate},
        }
    )


def small_groups():
    return {
        REFERENCE: Group(REFERENCE, "Referens", ("ref-s1", "ref-s2")),
        "other": Group("other", "Annan", ("other-s1", "other-s2", "other-s3")),
        "long": Group("long", "Längre", ("long-s1",), continues=REFERENCE),
        "ppo": Group("ppo", "PPO", ("ppo-s1",)),
    }


def small_categories():
    return (Category("Fråga", "Är den bättre?", ("other", "long", "ppo"), reference_key=REFERENCE),)


def overview_of(runs, groups=None, categories=None):
    return Overview.from_runs(runs, groups or small_groups(), categories or small_categories())


def test_exact_permutation_p_matches_a_hand_count():
    # Sex sätt att dela {1,2,3,4} i två par. Bara de två yttersta ger skillnaden 2.
    assert exact_permutation_p([1.0, 2.0], [3.0, 4.0]) == pytest.approx(2 / 6)


def test_exact_permutation_p_is_one_for_identical_groups():
    assert exact_permutation_p([5.0, 6.0, 7.0], [5.0, 6.0, 7.0]) == 1.0


def test_loader_reads_dqn_curve_in_env_steps_and_ppo_curve_directly(tmp_path):
    write_dqn_run(tmp_path, "dqn-s7", 7, 250.0, episode_steps=(100, 200, 300, 400))
    write_ppo_run(tmp_path, "ppo-s3", 3, 240.0)
    loader = RunLoader(tmp_path)
    dqn, ppo = loader.load("dqn-s7"), loader.load("ppo-s3")
    assert dqn.seed == 7 and ppo.seed == 3
    assert list(dqn.curve_steps) == [300, 1000]  # kumulativt vid episod 2 och 4
    assert dqn.first_solved_step == 1000
    assert list(ppo.curve_steps) == [1000, 2000] and ppo.first_solved_step == 2000


def test_continued_run_counts_steps_time_and_curve_from_the_start(tmp_path):
    write_dqn_run(tmp_path, "parent-s1", 1, 200.0, episode_steps=(100, 100))
    # En återupptagen körning numrerar sina episoder vidare från förälderns sista.
    child = RunDirectory.create_at(str(tmp_path), "child-s1", {"training": {"seed": 1}})
    child.log_episode(episode=3, reward=0, steps=50, epsilon=0, mean_loss=0, mean_reward_100=0)
    child.log_episode(episode=4, reward=0, steps=50, epsilon=0, mean_loss=0, mean_reward_100=0)
    child.log_evaluation(episode=4, mean=260, std=0, min=0, max=0, success_rate=0, val_loss=0,
                         replay_loss=0)  # fmt: skip
    write_summary(child, 100, 10.0, 260.0, 0.9)

    loader = RunLoader(tmp_path)
    full = loader.load("child-s1", parent=loader.load("parent-s1"))
    assert full.env_steps == 300 and full.seconds == 20.0
    assert list(full.curve_steps) == [100, 200, 300]  # förälderns kurva, sedan den egna
    assert full.final_mean == 260.0  # slutpoängen är den fortsatta körningens egen


def test_overview_compares_groups_with_the_reference_and_skips_unfinished_runs(tmp_path):
    write_dqn_run(tmp_path, "ref-s1", 1, 250.0)
    write_dqn_run(tmp_path, "ref-s2", 2, 260.0)
    write_dqn_run(tmp_path, "other-s1", 1, 230.0)
    write_dqn_run(tmp_path, "other-s2", 2, 240.0)
    RunDirectory.create_at(str(tmp_path), "other-s3", {"training": {"seed": 3}})  # pågår
    write_dqn_run(tmp_path, "long-s1", 1, 270.0)
    write_ppo_run(tmp_path, "ppo-s1", 1, 250.0)

    overview = overview_of(tmp_path)
    table = overview.table().set_index("group")

    assert overview.skipped == ("other-s3",)
    assert table.loc["Annan", "n"] == 2
    assert table.loc["Annan", "delta_vs_reference"] == pytest.approx(-20.0)
    assert np.isnan(table.loc["Referens", "p_vs_reference"])
    assert table.loc["Längre", "env_steps"] == 800  # referensens 400 + egna 400
    assert table.loc["PPO", "first_solved_steps"] == 2000


def test_each_category_is_compared_with_its_own_reference(tmp_path):
    write_dqn_run(tmp_path, "ref-s1", 1, 250.0)
    write_dqn_run(tmp_path, "new-ref-s9", 9, 200.0)
    write_dqn_run(tmp_path, "new-other-s9", 9, 230.0)
    groups = {
        REFERENCE: Group(REFERENCE, "Referens", ("ref-s1",)),
        "new-ref": Group("new-ref", "Ny referens", ("new-ref-s9",)),
        "new-other": Group("new-other", "Ny annan", ("new-other-s9",)),
    }
    categories = (
        Category("Gamla", "?", (REFERENCE,), reference_key=REFERENCE),
        Category("Nya", "?", ("new-other",), reference_key="new-ref"),
    )
    table = overview_of(tmp_path, groups, categories).table().set_index("group")
    assert table.loc["Ny annan", "delta_vs_reference"] == pytest.approx(30.0)  # mot 200, inte 250
    assert list(table.index) == ["Referens", "Ny referens", "Ny annan"]


def test_category_without_a_finished_reference_is_left_out(tmp_path):
    write_dqn_run(tmp_path, "ref-s1", 1, 250.0)
    groups = {REFERENCE: Group(REFERENCE, "Referens", ("ref-s1",)), "x": Group("x", "X", ("x-s1",))}
    categories = (
        Category("Möjlig", "?", ("x",), reference_key=REFERENCE),
        Category("Omöjlig", "?", ("x",), reference_key="saknas"),
    )
    overview = overview_of(tmp_path, groups, categories)
    assert [c.title for c in overview.comparable_categories()] == ["Möjlig"]


def test_overview_needs_at_least_one_reference(tmp_path):
    write_dqn_run(tmp_path, "other-s1", 1, 230.0)
    with pytest.raises(FileNotFoundError):
        overview_of(tmp_path)


def test_curve_median_leaves_gaps_where_fewer_than_half_have_data(tmp_path):
    write_dqn_run(tmp_path, "ref-s1", 1, 250.0, episode_steps=(100, 100, 100, 100))
    write_dqn_run(tmp_path, "ref-s2", 2, 260.0, episode_steps=(100, 100))
    write_dqn_run(tmp_path, "other-s1", 1, 230.0)
    curve = overview_of(tmp_path).results[REFERENCE].curve_median(np.array([200, 400, 600]))
    assert not np.isnan(curve[0])
    assert np.isnan(curve[2])


def test_compare_command_writes_table_and_both_diagrams(tmp_path):
    for name, seed, final in [("exp1-ref-s1", 1, 250.0), ("exp1-ref-s2", 2, 260.0)]:
        write_dqn_run(tmp_path, name, seed, final)
    main(["compare", "--runs-dir", str(tmp_path)])
    for name in ["oversikt.csv", "oversikt.md", "oversikt-slutpoang.png", "oversikt-kurvor.png"]:
        assert (tmp_path / name).exists(), name


def test_markdown_table_uses_swedish_decimals_and_dashes_for_the_reference_comparison(tmp_path):
    write_dqn_run(tmp_path, "ref-s1", 1, 250.0)
    write_dqn_run(tmp_path, "ref-s2", 2, 260.0)
    write_dqn_run(tmp_path, "other-s1", 1, 230.0)
    write_dqn_run(tmp_path, "other-s2", 2, 240.0)

    lines = overview_of(tmp_path).markdown_table().splitlines()
    reference_row = next(line for line in lines if "| Referens |" in line)
    other_row = next(line for line in lines if "| Annan |" in line)

    assert lines[1] == "|" + "---|" * 12
    assert "| 255,0 |" in reference_row and "| – | – |" in reference_row  # ingen skillnad, inget p
    assert "| 235,0 |" in other_row and "| −20,0 |" in other_row  # riktigt minustecken


def test_loader_reads_optimizer_losses_and_averages_training_per_evaluation_window(tmp_path):
    run = RunDirectory.create_at(
        str(tmp_path),
        "sgd-s1",
        {"agent": {"optimizer": "sgd", "learning_rate": 0.01}, "training": {"seed": 1}},
    )
    for episode, (reward, loss) in enumerate([(10, 4.0), (30, 2.0), (50, 1.0), (70, 3.0)], 1):
        run.log_episode(episode=episode, reward=reward, steps=100, epsilon=0, mean_loss=loss,
                        mean_reward_100=0)  # fmt: skip
    for episode, val_loss in [(2, 0.5), (4, 0.25)]:
        run.log_evaluation(episode=episode, mean=1, std=0, min=0, max=0, success_rate=0,
                           val_loss=val_loss, replay_loss=0.1)  # fmt: skip
    write_summary(run, 400, 1.0, 100.0, 0.5)

    data = RunLoader(tmp_path).load("sgd-s1")

    assert (data.optimizer, data.learning_rate) == ("sgd", 0.01)
    assert data.losses.train_loss.tolist() == [3.0, 2.0]  # medel av episod 1–2 och 3–4
    assert data.losses.train_reward.tolist() == [20.0, 60.0]
    assert data.losses.val_loss.tolist() == [0.5, 0.25]


def test_runs_without_logged_losses_still_load_and_count_as_adam(tmp_path):
    write_ppo_run(tmp_path, "ppo-s3", 3, 240.0)
    old = RunDirectory.create_at(str(tmp_path), "old-s1", {"agent": {}, "training": {"seed": 1}})
    old.log_episode(episode=1, reward=0, steps=10, epsilon=0, mean_loss=0, mean_reward_100=0)
    CsvLog(old.evaluations_csv, ["episode", "mean", "std", "min", "max", "success_rate"]).append(
        episode=1, mean=1, std=0, min=0, max=0, success_rate=0
    )
    write_summary(old, 10, 1.0, 100.0, 0.5)

    loader = RunLoader(tmp_path)

    assert loader.load("old-s1").losses is None and loader.load("old-s1").optimizer == "adam"
    assert loader.load("ppo-s3").losses is None and loader.load("ppo-s3").optimizer == ""
