"""Tabeller och diagram för optimerarstudien, byggda på `GroupResult` från jämförelsemotorn.

* `plot_learning_rate_sweep`: slutpoäng mot inlärningstakt, en ruta per optimerare (urvalet).
* `plot_loss_curves`: förlusterna (tränings-, minnes- och valideringsförlust) och måtten
  (träningsbelöning och utvärderingspoäng) mot miljösteg, en kolumn per optimerare.
* `plot_loss_against_score`: valideringsförlust mot utvärderingspoäng, en prick per utvärdering.
* `loss_table`: förlusterna och sambandet förlust–poäng i siffror.
* `stage_two_candidates`, `confirmation_threshold`: förhandsregeln för vad som bekräftas.
* `plot_summary_scores`: bästa värde per optimerare i urval och bekräftelse, mot Adam.
* `train_val_table`, `plot_train_val_comparison`: tränings-, minnes- och valideringsvärden.

`GroupEvaluations` äger en grupps loggade utvärderingar och räknar ut medianer och samband, så
att båda tabellerna bygger sina rader på samma ställe. `OptimizerStudy` samlar studiens grupper
och skriver alla diagram och tabeller (kommandot `optimizer-study`).
"""

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # ritar till fil, behöver inget fönster
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

from .comparison import GroupResult, Overview  # noqa: E402
from .comparison_plots import STEP_GRID  # noqa: E402
from .config import OptimizerKind  # noqa: E402
from .evaluation import SUCCESS_SCORE  # noqa: E402
from .experiment_catalog import (  # noqa: E402
    ADAM_KEY,
    CONFIRMATION,
    CONFIRMATION_CANDIDATES,
    FRESH_REFERENCE_KEY,
    OPTIMIZER_GRID,
    SELECTION,
)
from .optimizers import LABELS  # noqa: E402

FIGURE_DPI = 110
LATE_FRACTION = 0.5  # "sent i träningen" = den senare hälften av utvärderingarna
SWEEP_COLUMNS = 3  # rutor per rad i inlärningstaktsdiagrammet
GRID_ALPHA = 0.3
BAR_GROUP_WIDTH = 0.8  # andel av avståndet mellan två grupper som staplarna tillsammans tar
SUCCESS_LINE_WIDTH = 1.2

# Förlusterna som loggas (kolumnnamn i `LossCurves`): linjestil och namn i diagram.
LOSS_STYLES: dict[str, tuple[str, str]] = {
    "train_loss": ("-", "träning"),
    "replay_loss": ("--", "minne"),
    "val_loss": (":", "validering"),
}
LOSS_COLUMNS = list(LOSS_STYLES)
REWARD_COLUMNS = ("train_reward", "score")  # måtten som följer med förlusterna i `train_val_table`

# Regeln för vilka optimerare som går vidare till bekräftelsen (docs/detaljer/OPTIMERARE.md,
# skriven före körningarna).
COMPETITIVE_MARGIN = 10.0  # högst så många poäng under Adams medel
MAX_CANDIDATES = 3  # högst så många optimerare bekräftas
SIGNIFICANCE = 0.05  # delas på antalet bekräftade optimerare (Bonferroni)


def best_rate_per_optimizer(
    results: list[GroupResult], excluded_optimizer: str
) -> dict[str, GroupResult]:
    """Gruppen med högst medelpoäng (alltså bästa inlärningstakten) för varje optimerare utom
    `excluded_optimizer`, i den ordning optimerarna först förekommer i `results`."""
    best: dict[str, GroupResult] = {}
    for result in results:
        if result.optimizer == excluded_optimizer:
            continue
        if result.optimizer not in best or result.mean > best[result.optimizer].mean:
            best[result.optimizer] = result
    return best


def stage_two_candidates(results: list[GroupResult], reference: GroupResult) -> list[GroupResult]:
    """Bästa inlärningstakten (högst medelpoäng) per optimerare, de som ligger inom
    `COMPETITIVE_MARGIN` poäng under referensens medel, högst `MAX_CANDIDATES` stycken, bäst
    först. Referensens egen optimerare räknas inte."""
    best = best_rate_per_optimizer(results, reference.optimizer)
    competitive = [r for r in best.values() if r.mean >= reference.mean - COMPETITIVE_MARGIN]
    return sorted(competitive, key=lambda r: r.mean, reverse=True)[:MAX_CANDIDATES]


def confirmation_threshold(candidates: int) -> float:
    """p-gränsen för varje bekräftad optimerare: 0,05 delat på hur många som bekräftas."""
    return SIGNIFICANCE / candidates


def _color(optimizer: str):
    return plt.get_cmap("tab10")(list(OptimizerKind).index(OptimizerKind(optimizer)))


def _label(optimizer: str) -> str:
    return LABELS[OptimizerKind(optimizer)]


@contextmanager
def _figure_file(
    path: Path, *subplot_args: Any, **subplot_kwargs: Any
) -> Iterator[tuple[Figure, Any]]:
    """Skapar en figur, lämnar den till koden i `with`-blocket och sparar den sedan i `path`.
    Figuren stängs alltid, även om ritningen misslyckas."""
    figure, axes = plt.subplots(*subplot_args, **subplot_kwargs)
    try:
        yield figure, axes
        figure.tight_layout()
        figure.savefig(path, dpi=FIGURE_DPI)
    finally:
        plt.close(figure)


def _draw_success_line(axis: Axes) -> None:
    axis.axhline(SUCCESS_SCORE, color="gray", ls=":", lw=SUCCESS_LINE_WIDTH)


def _draw_reference(axis: Axes, reference: GroupResult) -> None:
    """Referensens spann (grått fält), medel (streckad linje) och gränsen för löst."""
    finals = reference.finals
    axis.axhspan(min(finals), max(finals), color="0.6", alpha=0.2)
    axis.axhline(reference.mean, color="0.35", ls="--", lw=1)
    _draw_success_line(axis)


def _draw_finals(axis: Axes, result: GroupResult, centre: float, spread: float, half_width: float):
    """Ett frö per prick (spridda ±`spread` runt `centre`) och ett svart streck vid medlet."""
    jitter = np.linspace(-spread, spread, len(result.runs))
    axis.scatter(centre + jitter, result.finals, s=25, color=_color(result.optimizer), zorder=3)
    axis.plot(
        [centre - half_width, centre + half_width],
        [result.mean] * 2,
        color="black",
        lw=2,
        zorder=4,
    )


def _draw_grouped_bars(
    axis: Axes, x: np.ndarray, table: pd.DataFrame, series: Sequence[tuple[str, str]]
) -> None:
    """En stapel per (kolumn, namn) i `series`, bredvid varandra vid varje position i `x`."""
    slot = BAR_GROUP_WIDTH / len(series)
    for index, (column, name) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * slot
        axis.bar(x + offset, table[column], width=slot * 0.95, label=name)


def plot_learning_rate_sweep(
    results: list[GroupResult], reference: GroupResult, path: Path
) -> None:
    """En ruta per optimerare: slutpoäng (en prick per frö, svart streck = medel) mot
    inlärningstakt på log-axel. Det grå fältet är referensens (Adams) spann och streckad linje
    dess medel."""
    optimizers = sorted({r.optimizer for r in results}, key=list(OptimizerKind).index)
    columns = min(SWEEP_COLUMNS, len(optimizers))
    rows = math.ceil(len(optimizers) / columns)
    with _figure_file(
        path, rows, columns, figsize=(5 * columns, 3.8 * rows), sharey=True, squeeze=False
    ) as (figure, axes):
        for axis, optimizer in zip(axes.flat, optimizers, strict=False):
            _draw_sweep_panel(axis, [r for r in results if r.optimizer == optimizer], reference)
        for axis in list(axes.flat)[len(optimizers) :]:
            axis.set_visible(False)
        for axis in axes[:, 0]:
            axis.set_ylabel("Slutpoäng (100 landningar)")
        figure.suptitle(
            "Inlärningstakt mot slutpoäng. Prick = ett frö, svart streck = medel. "
            f"Grått = {reference.group.label} (spann och medel), prickad linje = löst (200)"
        )


def _draw_sweep_panel(axis: Axes, results: list[GroupResult], reference: GroupResult) -> None:
    _draw_reference(axis, reference)
    rates = sorted(r.learning_rate for r in results)
    axis.set_xscale("log")
    axis.set_xticks(rates, [f"{rate:g}" for rate in rates])  # bara rutnätets värden, inga överlapp
    axis.xaxis.set_minor_locator(NullLocator())
    for result in sorted(results, key=lambda r: r.learning_rate):
        rate = result.learning_rate
        _draw_finals(axis, result, rate, spread=0.04 * rate, half_width=0.1 * rate)
    axis.set_xlabel("Inlärningstakt")
    axis.set_title(_label(results[0].optimizer))
    axis.grid(alpha=GRID_ALPHA)


def plot_loss_curves(results: list[GroupResult], path: Path) -> None:
    """Rad 1: förlusterna (log-axel). Rad 2: träningsbelöning (med utforskning) och
    utvärderingspoäng (utan). Medianer över frö, en kolumn per grupp."""
    with _figure_file(
        path, 2, len(results), figsize=(4.4 * len(results), 7.4), sharex=True, squeeze=False
    ) as (figure, axes):
        for column, result in enumerate(results):
            _draw_loss_column(axes[0, column], axes[1, column], result)
        axes[0, 0].set_ylabel("Förlust (Huber, log-axel)")
        axes[1, 0].set_ylabel("Belöning / poäng")
        for axis in axes[1]:
            axis.set_xlabel("Miljösteg")
        figure.suptitle(
            "Förlust och mått under träningen (median över frö). Träningsförlust: under "
            "inlärningen. Minnesförlust: urval ur erfarenhetsminnet, mätt vid utvärdering.\n"
            "Valideringsförlust: på utvärderingens egna landningar, som agenten aldrig lärt sig "
            "av. Träningsbelöning har utforskning, utvärderingspoäng inte."
        )


def _draw_loss_column(loss_axis: Axes, metric_axis: Axes, result: GroupResult) -> None:
    color = _color(result.optimizer)
    for name, (style, label) in LOSS_STYLES.items():
        loss_axis.plot(
            STEP_GRID, result.loss_median(name, STEP_GRID), style, color=color, lw=2, label=label
        )
    loss_axis.set_yscale("log")
    loss_axis.set_title(f"{_label(result.optimizer)}, lr {result.learning_rate:.3g}", fontsize=11)
    loss_axis.legend(fontsize=8, loc="upper right")
    loss_axis.grid(alpha=GRID_ALPHA)
    evaluation_curve = result.curve_median(STEP_GRID)
    metric_axis.plot(
        STEP_GRID,
        result.loss_median("train_reward", STEP_GRID),
        "-",
        color=color,
        alpha=0.5,
        lw=2,
        label="träningsbelöning",
    )
    metric_axis.plot(STEP_GRID, evaluation_curve, "-", color=color, lw=2.2, label="utvärdering")
    _draw_success_line(metric_axis)
    metric_axis.set_ylim(-350, 330)
    metric_axis.legend(fontsize=8, loc="lower right")
    metric_axis.grid(alpha=GRID_ALPHA)
    evaluated = np.flatnonzero(~np.isnan(evaluation_curve))
    metric_axis.set_xlim(0, STEP_GRID[evaluated[-1]] * 1.05 if len(evaluated) else STEP_GRID[-1])


def plot_loss_against_score(results: list[GroupResult], path: Path) -> None:
    """Valideringsförlust (x, log) mot utvärderingspoäng (y), en prick per utvärdering och körning.
    Visar hur lite förlusten säger om hur bra agenten spelar."""
    points = _evaluation_points(results)
    with _figure_file(path, figsize=(8.5, 6)) as (_, axis):
        for optimizer, group_points in points.groupby("optimizer", sort=False):
            rho = _spearman(group_points["val_loss"], group_points["score"])
            axis.scatter(
                group_points["val_loss"],
                group_points["score"],
                s=10,
                alpha=0.35,
                color=_color(optimizer),
                label=f"{_label(optimizer)} (Spearman {rho:+.2f})",
            )
        _draw_success_line(axis)
        axis.set_xscale("log")
        axis.set_xlabel("Valideringsförlust (Huber, log-axel)")
        axis.set_ylabel("Utvärderingspoäng (10 landningar)")
        pooled = _spearman(points["val_loss"], points["score"])
        axis.set_title(f"Förlust mot poäng, alla utvärderingar. Spearman över allt: {pooled:+.2f}")
        axis.legend(fontsize=9)
        axis.grid(alpha=GRID_ALPHA)


def _evaluation_points(results: list[GroupResult]) -> pd.DataFrame:
    """En rad per utvärdering i varje körning som loggat förluster. `late` är sant för träningens
    senare hälft."""
    rows = [
        {
            "optimizer": run.optimizer,
            "run": run.name,
            "late": position >= len(run.curve_steps) * (1 - LATE_FRACTION),
            "step": step,
            "score": score,
            "val_loss": val,
            "replay_loss": replay,
            "train_loss": train,
            "train_reward": reward,
        }
        for result in results
        for run in result.runs
        if run.losses is not None
        for position, (step, score, val, replay, train, reward) in enumerate(
            zip(
                run.curve_steps,
                run.curve_means,
                run.losses.val_loss,
                run.losses.replay_loss,
                run.losses.train_loss,
                run.losses.train_reward,
                strict=True,
            )
        )
    ]
    return pd.DataFrame(rows)


def _spearman(first: pd.Series, second: pd.Series) -> float:
    """Spearmans rangkorrelation: Pearson-korrelationen av rangtalen (medelrang vid lika värden).
    Räknas här i stället för med `Series.corr(method="spearman")`, som kräver SciPy, ett paket
    projektet annars inte behöver."""
    return float(first.rank().corr(second.rank()))


@dataclass(frozen=True)
class GroupEvaluations:
    """De loggade utvärderingarna för en grupp (en rad per utvärdering och körning) och det som
    räknas ut ur dem: medianer över träningens senare hälft och sambandet förlust–poäng."""

    result: GroupResult
    points: pd.DataFrame

    @classmethod
    def of(cls, result: GroupResult) -> "GroupEvaluations":
        return cls(result, _evaluation_points([result]))

    def summary(self, extra_columns: Sequence[str] = ()) -> dict[str, Any]:
        """En tabellrad. Varje mått är medianen över utvärderingarna i träningens senare hälft
        (först per körning, sedan över frö). `gap` är valideringsförlust delat med minnesförlust:
        över 1 betyder att agenten är sämre på data den inte tränats på."""
        columns = [*LOSS_COLUMNS, *extra_columns]
        late = self.points[self.points["late"]]
        per_run = late.groupby("run")[columns].median()
        return {
            "optimizer": _label(self.result.optimizer),
            "learning_rate": self.result.learning_rate,
            "n": len(self.result.runs),
            **{name: per_run[name].median() for name in columns},
            "gap": (per_run["val_loss"] / per_run["replay_loss"]).median(),
        }

    def loss_score_correlation(self) -> float:
        """Rangkorrelationen mellan valideringsförlust och utvärderingspoäng över gruppens alla
        utvärderingar (minus = lägre förlust hör ihop med högre poäng)."""
        return _spearman(self.points["val_loss"], self.points["score"])


def loss_table(results: list[GroupResult]) -> pd.DataFrame:
    """En rad per grupp: förlusterna, `gap` och `spearman_loss_score` (se `GroupEvaluations`)."""
    rows = []
    for result in results:
        evaluations = GroupEvaluations.of(result)
        rows.append(
            {
                **evaluations.summary(),
                "spearman_loss_score": evaluations.loss_score_correlation(),
            }
        )
    return pd.DataFrame(rows)


def train_val_table(results: list[GroupResult]) -> pd.DataFrame:
    """Som `loss_table`, men med måtten bredvid förlusterna: träningsbelöning (med utforskning) och
    utvärderingspoäng (utan)."""
    return pd.DataFrame([GroupEvaluations.of(result).summary(REWARD_COLUMNS) for result in results])


def plot_summary_scores(
    entries: list[tuple[GroupResult, str]], reference: GroupResult, path: Path
) -> None:
    """Slutpoäng för alla optimerare i båda stegen. Varje post är (grupp, steg-etikett). Prick = ett
    frö, svart streck = medel. Det grå fältet är referensens spann och streckad linje dess medel."""
    with _figure_file(path, figsize=(11, 5.2)) as (_, axis):
        positions, labels = [], []
        position = 0.0
        for index, (result, stage) in enumerate(entries):
            if index > 0 and result.optimizer != entries[index - 1][0].optimizer:
                position += 0.7  # luft mellan optimerarna
            positions.append(position)
            labels.append(f"{_label(result.optimizer)}\nlr {result.learning_rate:g}\n{stage}")
            _draw_finals(axis, result, position, spread=0.18, half_width=0.3)
            axis.text(position, 150, f"{result.mean:.0f}", ha="center", fontsize=9)
            position += 1.0
        _draw_reference(axis, reference)
        axis.set_xticks(positions, labels, fontsize=8.5)
        axis.set_ylim(140, 300)
        axis.set_ylabel("Slutpoäng (100 landningar)")
        axis.set_title(
            "Slutpoäng per optimerare. Prick = ett frö, svart streck = medel (siffran).\n"
            f"Grått = {reference.group.label} (spann, streckad = medel {reference.mean:.0f}), "
            "prickad = löst (200)"
        )
        axis.grid(alpha=GRID_ALPHA, axis="y")


def plot_train_val_comparison(results: list[GroupResult], path: Path) -> None:
    """Vänster: träningsförlust, minnesförlust och valideringsförlust per optimerare (senare
    hälften av träningen). Höger: träningsbelöning (med utforskning), utvärderingspoäng (utan) och
    slutpoäng. Alla grupper är de som körts med förlustloggning (frö 1–3 eller 9–16)."""
    table = train_val_table(results)
    labels = [f"{row.optimizer}\n{row.learning_rate:g}\n(n={row.n})" for row in table.itertuples()]
    x = np.arange(len(table))
    with _figure_file(path, 1, 2, figsize=(13, 4.8)) as (_, (loss_axis, metric_axis)):
        _draw_grouped_bars(
            loss_axis, x, table, [(column, name) for column, (_, name) in LOSS_STYLES.items()]
        )
        loss_axis.set_xticks(x, labels, fontsize=8)
        loss_axis.set_ylabel("Förlust (Huber), median i träningens senare hälft")
        loss_axis.set_title("Förlust: validering ligger oftast under träning och minne")
        loss_axis.legend(fontsize=9)
        loss_axis.grid(alpha=GRID_ALPHA, axis="y")

        _draw_grouped_bars(
            metric_axis,
            x,
            table,
            [
                ("train_reward", "träningsbelöning (med utforskning)"),
                ("score", "utvärdering (utan)"),
            ],
        )
        metric_axis.scatter(
            x, [r.mean for r in results], color="black", zorder=3, label="slutpoäng"
        )
        _draw_success_line(metric_axis)
        metric_axis.set_xticks(x, labels, fontsize=8)
        metric_axis.set_ylim(100, 290)
        metric_axis.set_ylabel("Belöning / poäng")
        metric_axis.set_title("Mått: utvärderingen ligger över träningsbelöningen")
        metric_axis.legend(fontsize=8, loc="lower right")
        metric_axis.grid(alpha=GRID_ALPHA, axis="y")


class OptimizerStudy:
    """Optimerarstudiens två steg samlade (plan: docs/detaljer/OPTIMERARE.md): urvalet på frö 1–3
    mot Adam och bekräftelsen av kandidaterna på frö 9–16 mot Adam på samma frö. Äger
    förhandsregeln för vad som räknas som bekräftat och skriver alla diagram och tabeller."""

    def __init__(self, overview: Overview) -> None:
        self.adam = self._result(overview, ADAM_KEY)
        self.fresh_reference = self._result(overview, FRESH_REFERENCE_KEY)
        self.selection = [
            self._result(overview, SELECTION.group_key(kind, rate))
            for kind, rates in OPTIMIZER_GRID.items()
            for rate in rates
        ]
        self.confirmations = [
            self._result(overview, CONFIRMATION.group_key(kind, rate))
            for kind, rate in CONFIRMATION_CANDIDATES
        ]

    @staticmethod
    def _result(overview: Overview, key: str) -> GroupResult:
        if key not in overview.results:
            raise ValueError(f"Gruppen {key!r} saknas: studiens körningar är inte färdiga.")
        return overview.results[key]

    @property
    def sorted_selection(self) -> list[GroupResult]:
        """Urvalsgrupperna sorterade på optimerare och inlärningstakt."""
        return sorted(self.selection, key=lambda r: (r.optimizer, r.learning_rate))

    @property
    def best_rates(self) -> list[GroupResult]:
        """Bästa inlärningstakten per optimerare i urvalet, i alfabetisk ordning."""
        best = best_rate_per_optimizer(self.selection, self.adam.optimizer)
        return [best[name] for name in sorted(best)]

    @property
    def confirmation_limit(self) -> float:
        """p-gränsen för varje bekräftad optimerare (förhandsregeln, delat på antalet)."""
        return confirmation_threshold(len(self.confirmations))

    def selection_table(self) -> pd.DataFrame:
        """Alla urvalsgrupper mot Adam på frö 1–3."""
        return self._comparison_table(self.sorted_selection, self.adam)

    def confirmation_table(self) -> pd.DataFrame:
        """Kandidaterna mot Adam på frö 9–16. `confirmed` är förhandsregeln: positiv skillnad och
        p under `confirmation_limit`."""
        table = self._comparison_table(self.confirmations, self.fresh_reference)
        table["confirmed"] = (table["delta"] > 0) & (table["p"] < self.confirmation_limit)
        return table

    @staticmethod
    def _comparison_table(groups: list[GroupResult], reference: GroupResult) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "optimizer": group.optimizer,
                    "learning_rate": group.learning_rate,
                    "n": len(group.runs),
                    "mean": round(group.mean, 1),
                    "sd": round(group.sd, 1),
                    "finals": " ".join(f"{final:.0f}" for final in group.finals),
                    "success_rate": round(group.success_rate, 2),
                    "delta": round(Overview.delta(group, reference), 1),
                    "p": round(Overview.p_value(group, reference), 4),
                    "env_steps": round(group.env_steps),
                    "first_solved_steps": group.first_solved_steps,
                }
                for group in groups
            ]
        )

    def summary_entries(self) -> list[tuple[GroupResult, str]]:
        """Posterna till `plot_summary_scores`: Adam i båda stegen, sedan för varje optimerare
        dess bästa urvalsgrupp och, om den bekräftades, bekräftelsegruppen."""
        confirmed = {group.optimizer: group for group in self.confirmations}
        entries = [
            (self.adam, SELECTION.tick_label),
            (self.fresh_reference, CONFIRMATION.tick_label),
        ]
        for group in self.best_rates:
            entries.append((group, SELECTION.tick_label))
            if group.optimizer in confirmed:
                entries.append((confirmed[group.optimizer], CONFIRMATION.tick_label))
        return entries

    def write_all(self, directory: Path) -> list[Path]:
        """Skriver alla diagram och tabeller i `directory` och returnerar sökvägarna."""
        written: list[Path] = []

        def target(name: str) -> Path:
            written.append(directory / name)
            return written[-1]

        best = [self.adam, *self.best_rates]
        train_val_groups = [*best, *self.confirmations]
        plot_learning_rate_sweep(self.selection, self.adam, target("optimerare-lr-sweep.png"))
        plot_loss_curves(best, target("optimerare-forlust.png"))
        plot_loss_against_score(best, target("optimerare-forlust-mot-poang.png"))
        plot_summary_scores(
            self.summary_entries(), self.fresh_reference, target("optimerare-sammanfattning.png")
        )
        plot_train_val_comparison(train_val_groups, target("optimerare-train-val.png"))
        loss_table([self.adam, *self.sorted_selection]).to_csv(
            target("optimerare-forlusttabell.csv"), index=False
        )
        train_val_table(train_val_groups).to_csv(target("optimerare-train-val.csv"), index=False)
        self.selection_table().to_csv(target("optimerare-urval.csv"), index=False)
        self.confirmation_table().to_csv(target("optimerare-bekraftelse.csv"), index=False)
        return written
