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


def test_every_optimizer_has_three_distinct_rates_and_adam_is_the_reference():
    groups, categories = default_groups(), default_categories()
    assert all(len(set(rates)) == 3 for rates in OPTIMIZER_GRID.values())
    assert OptimizerKind.ADAM not in OPTIMIZER_GRID
    studied = [c for c in categories if c.reference_key == ADAM_KEY]
    assert len(studied) == len(OPTIMIZER_GRID)
    assert all(key in groups for c in categories for key in (*c.group_keys, c.reference_key))


def test_confirmation_compares_the_candidates_against_adam_on_the_new_seeds():
    groups, categories = default_groups(), default_categories()
    expected = tuple(CONFIRMATION.group_key(kind, rate) for kind, rate in CONFIRMATION_CANDIDATES)
    confirmation = [c for c in categories if c.group_keys == expected]
    assert len(confirmation) == 1
    assert confirmation[0].reference_key == FRESH_REFERENCE_KEY
    for kind, rate in CONFIRMATION_CANDIDATES:
        names = tuple(f"exp12-{kind.value}-lr{rate}-s{seed}" for seed in range(9, 17))
        assert groups[CONFIRMATION.group_key(kind, rate)].run_names == names


def test_study_runs_are_named_after_optimizer_rate_and_seed():
    group = default_groups()[SELECTION.group_key(OptimizerKind.RMSPROP, "3e-4")]
    assert group.run_names == tuple(f"exp11-rmsprop-lr3e-4-s{s}" for s in (1, 2, 3))
    assert SELECTION.run_prefix(OptimizerKind.ADAM, "6.3e-4") == "exp11-adam-lr6.3e-4"
    assert default_groups()[ADAM_KEY].run_names[0] == "exp11-adam-lr6.3e-4-s1"


def test_a_stage_names_its_groups_after_its_prefixes_and_seeds():
    group = CONFIRMATION.group(OptimizerKind.NESTEROV, "3e-3")
    assert group.key == "bekrafta-nesterov-3e-3"
    assert group.label == "Nesterov, lr 3e-3 (frö 9–16)"
    assert group.run_names[0] == "exp12-nesterov-lr3e-3-s9"
    assert group.run_names[-1] == "exp12-nesterov-lr3e-3-s16"
