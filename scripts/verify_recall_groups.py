"""Measure recall coverage across repeated samples from an invented owner history."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate_workflow import PASSWORD, command

from aitwin.capture import observation
from aitwin.vault import Vault

START = datetime(2026, 1, 1, tzinfo=UTC)
VENUES = {
    "bridge": ("bridge", "one brass mile marker", "lichen on the western pier"),
    "greenhouse": ("greenhouse", "the carved planting bench", "a bucket of blue labels"),
    "atrium": ("atrium", "an orange floor mosaic", "the hanging wooden sculpture"),
}


def observation_at(text, at, uses=("recall",), modality="image"):
    return observation(text, occurred_at=at.isoformat(), uses=uses, modality=modality)


def populate(path, background):
    duties = ("laundry folded", "fruit weighed", "tea measured", "linen cupboard")
    trials = {}
    with Vault.create(path, PASSWORD) as vault:
        for first in range(0, background, 256):
            vault.add_many(
                observation_at(
                    duties[n % len(duties)],
                    START - timedelta(hours=n + 24),
                    modality="note",
                )
                for n in range(first, min(background, first + 256))
            )
        for n, (cue, (repeat, concurrent, later)) in enumerate(VENUES.items()):
            day = START + timedelta(days=3 * n)
            repeated = vault.add_many(
                observation_at(repeat, day + timedelta(seconds=i)) for i in range(128)
            )
            nearby = vault.add(
                observation_at(f"{cue} with {concurrent}", day + timedelta(seconds=40))
            )
            next_day = vault.add(observation_at(f"{cue} beside {later}", day + timedelta(days=1)))
            restricted = vault.add(
                observation_at(f"{cue} from a private angle", day, uses=("create",))
            )
            trials[cue] = (
                {
                    **dict.fromkeys(repeated, "repeated capture"),
                    nearby: "distinct same-day encounter",
                    next_day: "next-day encounter",
                },
                next_day,
                restricted,
            )
    return trials


def recall(path, cue, *, grouped=False):
    args = ["journey", cue, "--context", "reconstructing visits", "--purpose", "recall"]
    if grouped:
        args += ["--group-repeats-within", "300"]
    return command(path, args)["assistance"]


def run(background):
    with TemporaryDirectory() as work:
        path = Path(work) / "owner.vault"
        trials = populate(path, background)
        cases = []
        for cue, (roles, withdrawn, restricted) in trials.items():
            ordinary = recall(path, cue)
            grouped = recall(path, cue, grouped=True)
            counts = {
                "ordinary": len({roles[uid] for uid in ordinary["evidence_ids"]}),
                "grouped": len({roles[uid] for uid in grouped["evidence_ids"]}),
            }
            if counts != {"ordinary": 1, "grouped": 3}:
                raise AssertionError(f"Unexpected encounter coverage for {cue}: {counts}")
            if grouped["nearby_repeats"]["suppressed_before_cutoff"] != 127:
                raise AssertionError("Expected the repeated capture to have one representative.")
            if restricted in repr((ordinary, grouped)):
                raise AssertionError("A creation-only observation entered recall.")
            command(path, ["edit", withdrawn, "--use", "none"])
            after = recall(path, cue, grouped=True)
            if withdrawn in repr(after) or len(after["evidence_ids"]) != 2:
                raise AssertionError("The withdrawn observation stayed in the recalled evidence.")
            cases.append(
                {
                    "cue": cue,
                    "encounters_in_top_three": counts,
                    "nearby_repeats_grouped": 127,
                    "encounters_after_withdrawal": len(after["evidence_ids"]),
                }
            )
    return {
        "data": "synthetic",
        "background_observations": background,
        "recorded_observations": background + 131 * len(VENUES),
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", type=int, default=8192)
    args = parser.parse_args()
    if args.background < 0:
        parser.error("--background must be nonnegative")
    print(json.dumps(run(args.background), indent=2))
