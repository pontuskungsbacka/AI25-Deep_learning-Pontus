"""Väljer slutmodell bland de åtta DQN-körningarna med 1 000 000 steg (`exp8-dqn1m-s1..s8`).

Körs från mappen Lunar-Lander:  python -m scripts.valj_slutmodell

Regeln skrevs ner innan något resultat var sett:

1. Kontroll: `best.pt` ska ge exakt den rapporterade slutpoängen på träningens egna
   slututvärderingsfrö (körningens frö + 20 000, 100 landningar).
2. Urvalsserie A: 200 nya landningar, frö 1 000 000..1 000 199, samma för alla modeller.
   Slutmodellen är den med högst medelpoäng på A (lika: högst andel landningar med minst 200).
3. Rapportserie B: 300 andra nya landningar, frö 2 000 000..2 000 299. Alla modeller spelar
   den, men den används bara för att rapportera. Urvalet ser aldrig B.

Skälet: `best.pt` valdes redan under träningen som den bästa av många löpande utvärderingar, och
de åtta körningarnas slutpoäng valdes bland åtta. Slutpoängen på träningens egna frö är därför
något uppblåst. Serie B är landningar som varken träning eller urval har sett.
"""

import csv
import json
from pathlib import Path

from lunar_lander.checkpoint import Checkpoint
from lunar_lander.evaluation import Evaluator

ENV_ID = "LunarLander-v3"
SEEDS = range(1, 9)
SELECTION_SEED, SELECTION_EPISODES = 1_000_000, 200
REPORT_SEED, REPORT_EPISODES = 2_000_000, 300
FINAL_EVAL_SEED_OFFSET = 20_000

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUTPUT = ROOT / "resultat" / "slutmodell-utvardering.csv"


def main() -> None:
    rows = []
    for seed in SEEDS:
        run = RUNS / f"exp8-dqn1m-s{seed}"
        agent = Checkpoint.load(run / "best.pt").restore_agent()
        reported = json.loads((run / "summary.json").read_text())["final_evaluation"]["mean"]
        recomputed = Evaluator(ENV_ID, 100, seed + FINAL_EVAL_SEED_OFFSET).evaluate(agent).mean
        selection = Evaluator(ENV_ID, SELECTION_EPISODES, SELECTION_SEED).evaluate(agent)
        report = Evaluator(ENV_ID, REPORT_EPISODES, REPORT_SEED).evaluate(agent)
        rows.append(
            {
                "seed": seed,
                "reported_final_mean": round(reported, 3),
                "recomputed_final_mean": round(recomputed, 3),
                "selection_mean": round(selection.mean, 3),
                "selection_success_rate": round(selection.success_rate, 4),
                "report_mean": round(report.mean, 3),
                "report_std": round(report.std, 3),
                "report_min": round(report.lowest, 3),
                "report_success_rate": round(report.success_rate, 4),
            }
        )
        print(rows[-1], flush=True)

    chosen = max(rows, key=lambda r: (r["selection_mean"], r["selection_success_rate"]))
    for row in rows:
        row["chosen"] = row is chosen
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Vald modell: exp8-dqn1m-s{chosen['seed']}. Tabell: {OUTPUT}")


if __name__ == "__main__":
    main()
