"""Ritar inlärningskurvan för en körning."""

import matplotlib

matplotlib.use("Agg")  # ritar till fil, behöver inget fönster
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .evaluation import SUCCESS_SCORE  # noqa: E402
from .run_directory import ROLLING_WINDOW, RunDirectory  # noqa: E402


def plot_run(run: RunDirectory) -> None:
    """Sparar `learning_curve.png` i körningens mapp."""
    episodes = pd.read_csv(run.episodes_csv)
    evaluations = pd.read_csv(run.evaluations_csv) if run.evaluations_csv.exists() else None

    figure, (reward_axis, epsilon_axis) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, height_ratios=[3, 1]
    )
    reward_axis.plot(
        episodes["episode"], episodes["reward"], alpha=0.25, label="belöning per episod"
    )
    reward_axis.plot(
        episodes["episode"], episodes["mean_reward_100"], label=f"rullande medel ({ROLLING_WINDOW})"
    )
    if evaluations is not None:
        reward_axis.errorbar(
            evaluations["episode"],
            evaluations["mean"],
            yerr=evaluations["std"],
            fmt="o-",
            capsize=3,
            label="utvärdering (greedy)",
        )
    reward_axis.axhline(SUCCESS_SCORE, color="gray", linestyle="--", label="löst")
    reward_axis.set_ylabel("Belöning")
    reward_axis.legend(loc="lower right")

    epsilon_axis.plot(episodes["episode"], episodes["epsilon"], color="tab:orange")
    epsilon_axis.set_ylabel("Epsilon")
    epsilon_axis.set_xlabel("Episod")

    figure.tight_layout()
    figure.savefig(run.learning_curve, dpi=120)
    plt.close(figure)
