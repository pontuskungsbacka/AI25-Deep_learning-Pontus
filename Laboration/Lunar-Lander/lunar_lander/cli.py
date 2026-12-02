"""Kommandoraden: `python -m lunar_lander train | ppo | evaluate | plot | compare | ...`."""

import argparse
from pathlib import Path
from typing import Any

import torch

from .agent import DQNAgent
from .checkpoint import Checkpoint
from .comparison import Overview
from .comparison_plots import plot_curves, plot_final_scores
from .config import AgentConfig, PpoConfig, TrainingConfig, field_names
from .environment import env_dimensions, make_env
from .evaluation import Evaluator
from .experiment_catalog import default_categories, default_groups
from .optimizer_demo import plot_demo
from .optimizer_study import OptimizerStudy
from .plotting import plot_run
from .run_directory import RunDirectory
from .training import Trainer


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lunar_lander", description="DQN för LunarLander-v3")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="träna en agent (nytt eller från checkpoint)")
    train.add_argument("--resume", type=Path, help="checkpoint (last.pt) att fortsätta från")
    _add_config_arguments(train, AgentConfig, "agent")
    _add_config_arguments(train, TrainingConfig, "träning")
    train.set_defaults(handler=_train)

    ppo = commands.add_parser("ppo", help="träna PPO (Stable-Baselines3) som jämförelse med DQN")
    _add_config_arguments(ppo, PpoConfig, "PPO")
    ppo.set_defaults(handler=_ppo)

    evaluate = commands.add_parser("evaluate", help="utvärdera en sparad agent")
    evaluate.add_argument("checkpoint", type=Path)
    evaluate.add_argument("--episodes", type=int, default=20)
    evaluate.add_argument("--seed", type=int, default=1_000)
    evaluate.add_argument("--render", action="store_true", help="visa landningarna i ett fönster")
    evaluate.set_defaults(handler=_evaluate)

    plot = commands.add_parser("plot", help="rita inlärningskurvan för en körning")
    plot.add_argument("run_dir", type=Path)
    plot.set_defaults(handler=_plot)

    compare = commands.add_parser(
        "compare", help="jämför alla körningar i en mapp med samma diagram och tabell"
    )
    compare.add_argument("--runs-dir", type=Path, default=Path("runs"))
    compare.set_defaults(handler=_compare)

    demo = commands.add_parser(
        "optimizer-demo", help="rita optimerarna på tre testlandskap (en mekanismdemo)"
    )
    demo.add_argument("--output", type=Path, default=Path("runs/optimerare-demo.png"))
    demo.set_defaults(handler=_optimizer_demo)

    study = commands.add_parser(
        "optimizer-study",
        help="skriv optimerarstudiens diagram och tabeller (efter alla körningar)",
    )
    study.add_argument("--runs-dir", type=Path, default=Path("runs"))
    study.set_defaults(handler=_optimizer_study)
    return parser


def _add_config_arguments(
    parser: argparse.ArgumentParser, config_class: type, group_name: str
) -> None:
    """Skapar ett `--flagga` för varje fält i konfigurationen, med dess standardvärde."""
    group = parser.add_argument_group(f"inställningar: {group_name}")
    defaults = config_class()
    for name in field_names(config_class):
        default = getattr(defaults, name)
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            group.add_argument(
                flag, dest=name, default=default, action=argparse.BooleanOptionalAction
            )
        else:
            group.add_argument(flag, dest=name, default=default, type=type(default))


def _config_from_args(config_class: type, args: argparse.Namespace) -> Any:
    return config_class(**{name: getattr(args, name) for name in field_names(config_class)})


def _train(args: argparse.Namespace) -> None:
    training_config = _config_from_args(TrainingConfig, args)

    checkpoint = Checkpoint.load(args.resume) if args.resume else None
    agent = _create_agent(args, training_config, checkpoint)
    run = RunDirectory.create(agent.config, training_config)

    print(f"Körning sparas i {run.path}")
    progress = checkpoint.progress if checkpoint else None
    summary = Trainer(agent, training_config, run, progress).run()

    plot_run(run)
    print(
        f"\nKlart efter {summary.episodes_done} episoder "
        f"({summary.training_seconds:.0f} s). Löst: {'ja' if summary.solved else 'nej'}"
    )
    print(
        f"Slututvärdering ({len(summary.final_evaluation.scores)} landningar): "
        f"{summary.final_evaluation.summary()}"
    )


def _ppo(args: argparse.Namespace) -> None:
    from .ppo import PpoTrainer  # importeras här så att DQN fungerar utan Stable-Baselines3

    summary = PpoTrainer(_config_from_args(PpoConfig, args)).run()
    final = summary["final_evaluation"]
    print(
        f"\nKlart efter {summary['env_steps']} steg ({summary['training_seconds']:.0f} s). "
        f"Slututvärdering ({final['episodes']} landningar): medel {final['mean']:.1f}, "
        f"lyckade {final['success_rate']:.0%}"
    )


def _create_agent(
    args: argparse.Namespace, training_config: TrainingConfig, checkpoint: Checkpoint | None
) -> DQNAgent:
    if checkpoint is not None:
        print(f"Fortsätter från episod {checkpoint.progress.episodes_done}.")
        _warn_about_ignored_agent_flags(args)
        return checkpoint.restore_agent(training_config.seed)
    with make_env(training_config.env_id) as env:
        state_size, action_size = env_dimensions(env)
    return DQNAgent(
        state_size, action_size, _config_from_args(AgentConfig, args), training_config.seed
    )


def _warn_about_ignored_agent_flags(args: argparse.Namespace) -> None:
    """Agentens inställningar hämtas från checkpointen, så ändrade flaggor gör ingenting."""
    defaults = AgentConfig()
    ignored = [
        "--" + name.replace("_", "-")
        for name in field_names(AgentConfig)
        if getattr(args, name) != getattr(defaults, name)
    ]
    if ignored:
        print(f"Varning: {', '.join(ignored)} ignoreras vid --resume.")


def _evaluate(args: argparse.Namespace) -> None:
    torch.set_num_threads(TrainingConfig().torch_threads)
    agent = Checkpoint.load(args.checkpoint).restore_agent()
    render_mode = "human" if args.render else None
    evaluator = Evaluator(TrainingConfig().env_id, args.episodes, args.seed, render_mode)
    print(evaluator.evaluate(agent).summary())


def _plot(args: argparse.Namespace) -> None:
    run = RunDirectory.open_existing(args.run_dir)
    plot_run(run)
    print(f"Sparade {run.learning_curve}")


def _compare(args: argparse.Namespace) -> None:
    overview = Overview.from_runs(args.runs_dir, default_groups(), default_categories())
    table_path = args.runs_dir / "oversikt.csv"
    overview.table().to_csv(table_path, index=False)
    (args.runs_dir / "oversikt.md").write_text(overview.markdown_table() + "\n", encoding="utf-8")
    plot_final_scores(overview, args.runs_dir / "oversikt-slutpoang.png")
    plot_curves(overview, args.runs_dir / "oversikt-kurvor.png")
    if overview.skipped:
        print(f"Hoppade över {len(overview.skipped)} körningar utan summary.json (pågår?).")
    print(f"Sparade {table_path}, oversikt.md och två diagram i {args.runs_dir}")


def _optimizer_study(args: argparse.Namespace) -> None:
    overview = Overview.from_runs(args.runs_dir, default_groups(), default_categories())
    study = OptimizerStudy(overview)
    for path in study.write_all(args.runs_dir):
        print(f"Sparade {path}")
    print(
        f"Förhandsregel: bekräftad om skillnaden är positiv och p < {study.confirmation_limit:.4f}"
    )
    print(study.confirmation_table()[["optimizer", "learning_rate", "delta", "p", "confirmed"]])


def _optimizer_demo(args: argparse.Namespace) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_demo(args.output)
    print(f"Sparade {args.output}")
