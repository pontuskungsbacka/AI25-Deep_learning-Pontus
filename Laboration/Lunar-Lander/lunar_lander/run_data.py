"""Det som tas från en körning, oavsett algoritm och fas.

Varje körningsmapp bidrar med samma saker:

1. **Slutpoängen**: medelpoängen på 100 nya landningar med bästa modellen (`summary.json`,
   `final_evaluation.mean`), och andelen lyckade landningar. Det är de siffror besluten bygger på.
2. **Inlärningskurvan**: den löpande utvärderingen (10 landningar, `evaluations.csv`) mot
   antal miljösteg. Kurvan är brusig och visar *hur snabbt*, inte hur bra slutresultatet blev.
3. **Kostnaden**: miljösteg och träningstid (`summary.json`).
4. **Fröet, optimeraren och inlärningstakten** (`config.json`).
5. **Förlusterna och måtten** vid varje löpande utvärdering (`LossCurves`), om körningen loggat
   dem: träningsförlust och träningsbelöning (medel över episoderna sedan förra utvärderingen),
   valideringsförlust (på utvärderingens egna landningar) och förlust på erfarenhetsminnet.
"""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd

from .evaluation import SUCCESS_SCORE


@dataclass(frozen=True)
class LossCurves:
    """Fyra mått vid varje löpande utvärdering, på samma x-värden som `RunData.curve_steps`.

    * `train_loss`: medelförlusten under de episoder som spelats sedan förra utvärderingen.
    * `val_loss`: förlusten på övergångarna från utvärderingens egna landningar (greedy, frö som
      träningen inte använder). Agenten har aldrig lärt sig av dem.
    * `replay_loss`: förlusten på ett jämnt urval ur erfarenhetsminnet, mätt i samma ögonblick.
    * `train_reward`: medelbelöningen under samma episoder som `train_loss` (med utforskning).
    """

    train_loss: np.ndarray
    val_loss: np.ndarray
    replay_loss: np.ndarray
    train_reward: np.ndarray

    def after(self, parent: Self) -> Self:
        """Kurvorna för en fortsatt körning: förälderns först, sedan de egna."""
        return type(self)(
            **{
                f.name: np.concatenate([getattr(parent, f.name), getattr(self, f.name)])
                for f in fields(self)
            }
        )


@dataclass(frozen=True)
class RunData:
    """Det som tas från en körning. `optimizer` är tom och `learning_rate` NaN för PPO."""

    name: str
    seed: int
    final_mean: float
    success_rate: float
    env_steps: int
    seconds: float
    curve_steps: np.ndarray  # kumulativa miljösteg vid varje löpande utvärdering
    curve_means: np.ndarray  # löpande utvärderingens medelpoäng
    optimizer: str
    learning_rate: float
    losses: LossCurves | None  # None om körningen inte loggade förluster

    @property
    def first_solved_step(self) -> int | None:
        """Första miljösteg där den löpande utvärderingen nådde `SUCCESS_SCORE`."""
        reached = np.flatnonzero(self.curve_means >= SUCCESS_SCORE)
        return int(self.curve_steps[reached[0]]) if len(reached) else None


class RunLoader:
    """Läser en körningsmapp. Både DQN-körningar (utvärdering per episod) och PPO-körningar
    (utvärdering per miljösteg) kommer ut på samma form."""

    def __init__(self, runs_dir: Path) -> None:
        self._runs_dir = runs_dir

    def is_finished(self, name: str) -> bool:
        return (self._runs_dir / name / "summary.json").exists()

    def load(self, name: str, parent: RunData | None = None) -> RunData:
        """Läser en körning. Fortsätter den en annan (`--resume`) anger `parent` den, så att
        steg, tid och kurva räknas från början av hela träningen. Slutpoängen är alltid den
        fortsatta körningens egen."""
        folder = self._runs_dir / name
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        configuration = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        offset = parent.env_steps if parent else 0
        evaluations = pd.read_csv(folder / "evaluations.csv")
        steps = self._curve_steps(folder, evaluations) + offset
        means = evaluations["mean"].to_numpy()
        losses = self._losses(folder, evaluations)
        env_steps, seconds = summary["env_steps"] + offset, summary["training_seconds"]
        if parent:
            steps = np.concatenate([parent.curve_steps, steps])
            means = np.concatenate([parent.curve_means, means])
            seconds += parent.seconds
            losses = losses.after(parent.losses) if losses and parent.losses else None
        final = summary["final_evaluation"]
        optimizer, learning_rate = _optimizer_of(configuration)
        return RunData(
            name=name,
            seed=_seed_of(configuration),
            final_mean=final["mean"],
            success_rate=final["success_rate"],
            env_steps=env_steps,
            seconds=seconds,
            curve_steps=steps,
            curve_means=means,
            optimizer=optimizer,
            learning_rate=learning_rate,
            losses=losses,
        )

    @staticmethod
    def _curve_steps(folder: Path, evaluations: pd.DataFrame) -> np.ndarray:
        if "env_steps" in evaluations:
            return evaluations["env_steps"].to_numpy()
        episodes = pd.read_csv(folder / "episodes.csv").set_index("episode")
        return episodes["steps"].cumsum().loc[evaluations["episode"]].to_numpy()

    @staticmethod
    def _losses(folder: Path, evaluations: pd.DataFrame) -> LossCurves | None:
        """Förlustkurvorna, eller None om körningen saknar dem (äldre DQN-körningar och PPO)."""
        if "val_loss" not in evaluations:
            return None
        episodes = pd.read_csv(folder / "episodes.csv")
        # Varje utvärdering får medlet över episoderna sedan förra utvärderingen.
        window = np.searchsorted(evaluations["episode"].to_numpy(), episodes["episode"].to_numpy())
        per_window = episodes.groupby(window)[["mean_loss", "reward"]].mean()
        per_window = per_window.reindex(range(len(evaluations)))
        return LossCurves(
            train_loss=per_window["mean_loss"].to_numpy(),
            val_loss=evaluations["val_loss"].to_numpy(),
            replay_loss=evaluations["replay_loss"].to_numpy(),
            train_reward=per_window["reward"].to_numpy(),
        )


def _seed_of(configuration: dict) -> int:
    section = configuration["training"] if "training" in configuration else configuration["ppo"]
    return int(section["seed"])


def _optimizer_of(configuration: dict) -> tuple[str, float]:
    """Optimerare och inlärningstakt. Körningar från före `optimizer` fanns använde Adam."""
    if "agent" not in configuration:
        return "", float("nan")
    agent = configuration["agent"]
    return agent.get("optimizer", "adam"), float(agent.get("learning_rate", "nan"))
