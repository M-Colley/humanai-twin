"""Verify study balance, matched seed allocation and published CSI scoring."""

from itertools import combinations

import pytest

from aitwin.authoring_protocol import CSI_FACTORS, allocate, attempt_seed, score_csi


def test_four_crossed_sequences_in_every_cohort():
    crossed = {(brief, condition) for brief in range(2) for condition in ("baseline", "feedback")}
    for seed in (0, 3, 2984, 2**64 - 1):
        for cohort in range(4):
            orders = [allocate(cohort * 4 + slot, seed) for slot in range(4)]
            for period in range(2):
                assert {
                    (order[period]["brief"], order[period]["condition"]) for order in orders
                } == (crossed)
            for first, second in orders:
                assert first["brief"] != second["brief"]
                assert first["condition"] != second["condition"]


def test_allocation_and_renderer_seeds_are_repeatable_and_domain_separated():
    seed = 2984
    first = allocate(16, seed)
    assert first == [{"brief": 1, "condition": "feedback"}, {"brief": 0, "condition": "baseline"}]
    first[0]["condition"] = "changed"
    assert first != allocate(16, seed)
    plans = [tuple(allocate(slot, seed)[0].values()) for slot in range(4)]
    assert plans != [tuple(allocate(slot, seed + 1)[0].values()) for slot in range(4)]

    slots = range(8)
    attempts = range(4)
    sequences = [[attempt_seed(index, attempt, seed) for attempt in attempts] for index in slots]
    assert len({value for sequence in sequences for value in sequence}) == 32
    assert [attempt_seed(16, attempt, seed) for attempt in range(2)] == [
        3_167_948_994_005_862_711,
        2_725_407_301_700_689_184,
    ]
    assert all(0 <= value < 2**63 for sequence in sequences for value in sequence)
    assert 0 <= attempt_seed(2**64 - 1, 2**64 - 1, 2**64 - 1) < 2**63


@pytest.mark.parametrize("value", [-1, 2**64, False, 1.0, "1"])
def test_unsigned_input_validation(value):
    with pytest.raises(ValueError, match="Allocation index"):
        allocate(value, 0)
    with pytest.raises(ValueError, match="Protocol seed"):
        allocate(0, value)
    with pytest.raises(ValueError, match="Allocation index"):
        attempt_seed(value, 0, 0)
    with pytest.raises(ValueError, match="Attempt index"):
        attempt_seed(0, value, 0)
    with pytest.raises(ValueError, match="Protocol seed"):
        attempt_seed(0, 0, value)


def responses(value=5):
    return {factor: [value, value] for factor in CSI_FACTORS}


def comparisons():
    return [[first, second, first] for first, second in combinations(CSI_FACTORS, 2)]


def test_csi_scale_uses_paired_factor_weights_and_explicit_solo_na():
    pairs = comparisons()
    assert score_csi(pairs, responses(0)) == 0
    assert score_csi(pairs, responses(10)) == 100
    ratings = dict(
        zip(CSI_FACTORS, [[None, None], [10, 8], [2, 4], [10, 10], [1, 2], [0, 5]], strict=True)
    )
    assert score_csi(pairs, ratings) == pytest.approx(133 / 3)
    reversed_pairs = [[right, left, winner] for left, right, winner in reversed(pairs)]
    assert score_csi(reversed_pairs, ratings) == pytest.approx(133 / 3)


def test_csi_rejects_incomplete_duplicate_and_impossible_comparisons():
    pairs = comparisons()
    with pytest.raises(ValueError, match="all fifteen"):
        score_csi(pairs[:-1], responses())
    with pytest.raises(ValueError, match="appear once"):
        score_csi([*pairs[:-1], [pairs[0][1], pairs[0][0], pairs[0][2]]], responses())
    pairs[0][2] = "immersion"
    with pytest.raises(ValueError, match="choose one"):
        score_csi(pairs, responses())


@pytest.mark.parametrize(
    ("factor", "values"),
    [
        ("exploration", [None, None]),
        ("collaboration", [0, None]),
        ("collaboration", [False, True]),
        ("enjoyment", [1.5, 5]),
        ("expressiveness", [5, 11]),
        ("immersion", [5]),
    ],
)
def test_csi_rejects_invalid_item_responses(factor, values):
    with pytest.raises(ValueError, match=factor):
        score_csi(comparisons(), responses() | {factor: values})


def test_csi_rejects_absence_of_a_zero_weight_factor():
    ratings = responses()
    del ratings["results_worth_effort"]
    with pytest.raises(ValueError, match="all six factors"):
        score_csi(comparisons(), ratings)
