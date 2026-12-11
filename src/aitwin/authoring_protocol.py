"""Allocate matched authoring blocks and score completed CSI responses."""

from collections.abc import Mapping
from hashlib import blake2b
from itertools import combinations

CSI_FACTORS = (
    "collaboration",
    "enjoyment",
    "exploration",
    "expressiveness",
    "immersion",
    "results_worth_effort",
)
_CSI_PAIRS = {frozenset(pair) for pair in combinations(CSI_FACTORS, 2)}
_CONDITIONS = ("feedback", "baseline")


def _unsigned(value, name):
    if type(value) is not int or not 0 <= value < 2**64:
        raise ValueError(f"{name} must be an integer from 0 to 2^64 − 1.")
    return value


def allocate(index, seed):
    """Assign the zero-based slot to a balanced, privately shuffled pair of blocks."""
    key = _unsigned(seed, "Protocol seed").to_bytes(8, "big")
    cohort, slot = divmod(_unsigned(index, "Allocation index"), 4)
    prefix = cohort.to_bytes(8, "big")
    sequences = sorted(
        range(4),
        key=lambda sequence: blake2b(
            prefix + bytes([sequence]), key=key, person=b"twin-author-a1", digest_size=8
        ).digest(),
    )
    brief, condition = divmod(sequences[slot], 2)
    return [
        {"brief": brief, "condition": _CONDITIONS[condition]},
        {"brief": 1 - brief, "condition": _CONDITIONS[1 - condition]},
    ]


def attempt_seed(index, attempt, seed):
    """Give both blocks the same renderer seed at the same zero-based attempt."""
    owner = _unsigned(index, "Allocation index").to_bytes(8, "big")
    turn = _unsigned(attempt, "Attempt index").to_bytes(8, "big")
    key = _unsigned(seed, "Protocol seed").to_bytes(8, "big")
    encoded = blake2b(owner + turn, key=key, person=b"twin-author-r1", digest_size=8).digest()
    return int.from_bytes(encoded, "big") >> 1


def score_csi(pairs, ratings):
    """Score Cherry and Latulipe's CSI. Pairs contain left, right and chosen factor IDs.

    Ratings map every factor ID to its two integer responses from 0 to 10.
    Two explicit nulls for solo Collaboration encode the published N/A procedure.
    Method: https://doi.org/10.1145/2617588.
    """
    if not isinstance(pairs, (list, tuple)) or len(pairs) != len(_CSI_PAIRS):
        raise ValueError("Provide all fifteen CSI factor comparisons.")
    weights = dict.fromkeys(CSI_FACTORS, 0)
    seen = set()
    for entry in pairs:
        if (
            not isinstance(entry, (list, tuple))
            or len(entry) != 3
            or any(not isinstance(factor, str) for factor in entry)
        ):
            raise ValueError("Each CSI comparison needs two factor IDs and the chosen factor ID.")
        left, right, chosen = entry
        matchup = frozenset((left, right))
        if matchup not in _CSI_PAIRS or chosen not in matchup:
            raise ValueError("Each CSI comparison must choose one of its two distinct factors.")
        if matchup in seen:
            raise ValueError("Each CSI factor pair must appear once.")
        seen.add(matchup)
        weights[chosen] += 1

    if not isinstance(ratings, Mapping) or ratings.keys() != weights.keys():
        raise ValueError("Provide CSI responses for all six factors, including Collaboration.")
    total = 0
    for factor, weight in weights.items():
        responses = ratings[factor]
        if not isinstance(responses, (list, tuple)) or len(responses) != 2:
            raise ValueError(f"Provide two CSI responses for {factor}.")
        if factor == "collaboration" and all(value is None for value in responses):
            continue
        if any(type(value) is not int or not 0 <= value <= 10 for value in responses):
            raise ValueError(f"CSI responses for {factor} must be integers from 0 to 10.")
        total += sum(responses) * weight
    return total / 3
