import numpy as np
import pytest

from lunar_lander.evaluation import (
    EVAL_SEED_OFFSET,
    FINAL_EVAL_SEED_OFFSET,
    EvaluationProtocol,
    EvaluationResult,
    Evaluator,
)


class DoNothing:
    """Väljer alltid handlingen 0 (gör ingenting), vilket ger en snabb krasch."""

    def greedy_action(self, state: np.ndarray) -> int:
        return 0


def test_result_statistics_and_success_threshold():
    result = EvaluationResult((100.0, 200.0, 300.0))
    assert result.mean == pytest.approx(200.0)
    assert (result.lowest, result.highest) == (100.0, 300.0)
    assert result.success_rate == pytest.approx(2 / 3)  # 200 räknas som lyckad (gränsen är ≥)
    assert result.is_solved  # medelvärdet är exakt 200
    assert not EvaluationResult((199.0, 199.0)).is_solved


def test_result_dict_has_the_keys_the_summary_files_use():
    keys = EvaluationResult((1.0, 2.0)).to_dict().keys()
    assert {"episodes", "mean", "std", "min", "max", "success_rate"} == keys


def test_protocol_uses_different_seeds_for_running_and_final_evaluation():
    protocol = EvaluationProtocol.for_run("LunarLander-v3", 7, 10, 100)
    assert (protocol.running.seed, protocol.running.episodes) == (7 + EVAL_SEED_OFFSET, 10)
    assert (protocol.final.seed, protocol.final.episodes) == (7 + FINAL_EVAL_SEED_OFFSET, 100)
    assert protocol.running.seed != protocol.final.seed


def test_same_agent_and_seed_give_the_same_scores():
    evaluator = Evaluator("LunarLander-v3", 2, 123)
    assert evaluator.evaluate(DoNothing()).scores == evaluator.evaluate(DoNothing()).scores


def test_each_landing_has_its_own_seed():
    scores = Evaluator("LunarLander-v3", 3, 5).evaluate(DoNothing()).scores
    assert len(scores) == 3
    assert len(set(scores)) > 1  # olika landningsplatser ger olika poäng


def test_evaluate_with_transitions_gives_the_same_scores_and_one_transition_per_step():
    evaluator = Evaluator("LunarLander-v3", episodes=2, seed=5)

    plain = evaluator.evaluate(DoNothing())
    recorded, transitions = evaluator.evaluate_with_transitions(DoNothing())

    assert recorded.scores == plain.scores
    assert len(transitions.states) > 2  # varje episod har flera steg
    assert transitions.states.shape[1] == 8
    assert transitions.actions.flatten().tolist() == [0] * len(transitions.states)
    assert transitions.terminals.flatten()[-1] == 1.0  # en krasch är ett riktigt sluttillstånd
