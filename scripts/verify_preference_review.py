"""Replay owner decisions and measure the next day's prediction and rendered stripes."""

import argparse
import io
import json
import platform
import tempfile
from datetime import timedelta
from importlib.metadata import version
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from evaluate_workflow import LAYOUTS, PASSWORD, TRAIN_TIME, StudyClock, gradient_balance
from PIL import Image
from scipy.special import expit

from aitwin import preference_review
from aitwin.capture import observation
from aitwin.preferences import comparison
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual, render_visual
from aitwin.workflow import LiveTwin, Twin, paired_creation

CONTEXT = "making a print"
ESTABLISHED_DAYS = 12
SEEDS = (773, 774, 775)
# Each bit indicates a switch from the established orientation on that day.
RECENT = {
    "stable": (0, 0, 0),
    "one_exception": (0, 1, 0),
    "gradual_switch": (0, 1, 1),
    "reversal": (1, 1, 1),
}


def pair(vault, day, query):
    """Change phase and palette daily. Both alternatives have the same caption."""
    StudyClock.current = TRAIN_TIME + timedelta(days=day)
    colors = np.array([(34 + day * 3, 51, 68), (204, 221, 170)], dtype=np.uint8)
    y, x = np.indices((128, 128))
    ids = vault.add_many(
        observation(
            query,
            modality="image",
            uses=("create",),
            occurred_at=(StudyClock.current - timedelta(minutes=1)).isoformat(),
            features={
                "visual_memory": encode_visual(Image.fromarray(colors[(axis + day) // 8 % 2]))
            },
        )
        for axis in (x, y)
    )
    return dict(zip(LAYOUTS, ids, strict=True))


def probability(brief, winner, other):
    utility = {r["id"]: r["choice_utility"] for r in brief["ranking"]}
    if utility.keys() != {winner, other}:
        raise ValueError("A held-out cue must retrieve exactly its own two images.")
    return float(expit(utility[winner] - utility[other]))


def frozen_predictions(vault, held_out):
    """Give the earlier vault only the two new stimuli for each prediction."""
    freeze = TRAIN_TIME + timedelta(days=ESTABLISHED_DAYS)
    _, earlier = vault.records_with_revision(known_before=freeze)
    predictions = []
    with patch.object(StudyClock, "current", freeze):
        for uid in held_out:
            choice = vault.get(uid)
            winner = choice["winner"]
            other = next(r["id"] for r in choice["references"] if r["id"] != winner)
            model = Twin([*earlier, vault.get(winner), vault.get(other)])
            cue = model.records[winner]["description"]
            predictions.append(probability(model.assist(cue, CONTEXT), winner, other))
    return predictions


def score(snapshot, probe, condition="personal"):
    """Measure the learned utility gap separately from the generated pixels."""
    brief = snapshot[condition]
    vertical = probability(brief, probe["vertical"], probe["horizontal"])
    pixels, balances = [], []
    for seed in SEEDS:
        image, _ = render_visual(
            snapshot["records"],
            brief["evidence_ids"],
            weights=brief["weights"],
            size=128,
            seed=seed,
        )
        pixels.append(image.tobytes())
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        balances.append(gradient_balance(buffer))
    return {
        "vertical_choice_probability": round(vertical, 6),
        "vertical_gradient_balance": [round(value, 6) for value in balances],
    }, pixels


def points_to(metrics, layout):
    sign = 1 if layout == "vertical" else -1
    return (metrics["vertical_choice_probability"] - 0.5) * sign > 0 and all(
        value * sign > 0 for value in metrics["vertical_gradient_balance"]
    )


def next_choice_loss(metrics, established):
    """Score identical evidence against both possible next decisions."""
    losses = {}
    for name, result in metrics.items():
        vertical = result["vertical_choice_probability"]
        original = vertical if established == "vertical" else 1 - vertical
        losses[name] = {
            "persistent_switch": round(original**2, 6),
            "return_to_established": round((1 - original) ** 2, 6),
        }
    return losses


def trial(vault, established, trajectory):
    opposite = next(layout for layout in LAYOUTS if layout != established)
    live = LiveTwin(vault)
    choices, sources = [], []
    schedule = (0,) * ESTABLISHED_DAYS + RECENT[trajectory]
    for day, switched in enumerate(schedule):
        cue = f"lesson{day}"
        images = pair(vault, day, cue)
        offer = live.current().assist(cue, CONTEXT, visual=True)
        winner = images[opposite if switched else established]
        choices.append(comparison(vault, offer, winner))
        sources.extend(images.values())

    StudyClock.current += timedelta(hours=1)
    revision = vault.revision()
    review = preference_review.preview(vault, CONTEXT, "create")
    reversal = trajectory == "reversal"
    expected = {"reversal": "reversal", "stable": "consistent"}.get(trajectory, "mixed")
    predictions = [row["probability"] for row in review["recent"]]
    checks = {
        "preview_preserves_vault": revision == vault.revision(),
        "last_three_pairs_excluded_from_earlier_fit": (
            review["earlier"] == ESTABLISHED_DAYS
            and review["distinct_pairs"] == 3
            and [row["id"] for row in review["recent"]] == choices[-3:]
            and np.allclose(
                predictions, frozen_predictions(vault, choices[-3:]), rtol=0, atol=1e-6
            )
            and [row["prediction"] for row in review["recent"]]
            == ["disagree" if bit else "agree" for bit in RECENT[trajectory]]
        ),
        "appearance_labels_distinguish_identically_captioned_alternatives": all(
            row["winner"]["description"] == row["other"]["description"]
            and row["winner"]["appearance"].lower().startswith(opposite if bit else established)
            and row["other"]["appearance"].lower().startswith(established if bit else opposite)
            for row, bit in zip(review["recent"], RECENT[trajectory], strict=True)
        ),
        "only_unanimous_reversals_offer_adoption": (
            review["signal"] == expected and bool(review["confirmation"]) == reversal
        ),
    }
    if reversal:
        reset = preference_review.apply(vault, CONTEXT, "create", review["confirmation"])

    # Add the held-out images only after the simulated owner completes the review.
    probe = pair(vault, len(schedule), "exhibition")
    all_ids = sources + list(probe.values())
    checks["distinct_daily_sources_and_probe"] = len(set(all_ids)) == 2 * (len(schedule) + 1)

    def evaluate():
        return paired_creation(vault, "exhibition", CONTEXT, limit=2)

    snapshot = evaluate()
    neutral, neutral_pixels = score(snapshot, probe, "baseline")
    metrics = {"neutral": neutral}
    checks["feedback_free_utility_tie"] = neutral["vertical_choice_probability"] == 0.5
    if reversal:
        adopted, adopted_pixels = score(snapshot, probe)
        metrics["adopted"] = adopted
        checks["adoption_uses_only_recent_evidence"] = {
            item["comparison_id"]
            for hit in snapshot["personal"]["ranking"]
            for item in hit["feedback"]
        } == set(choices[-3:])
        checks["adopted_prediction_and_pixels_switch"] = (
            points_to(adopted, opposite) and adopted_pixels != neutral_pixels
        )
        vault.forget(reset)
        snapshot = evaluate()

    pooled, pooled_pixels = score(snapshot, probe)
    metrics["pooled"] = pooled
    checks["pooled_prediction_and_pixels_favor_established"] = (
        points_to(pooled, established) and pooled_pixels != neutral_pixels
    )
    if reversal:
        losses = next_choice_loss(metrics, established)
        checks["adopting_helps_a_persistent_change_and_hurts_a_return"] = (
            losses["adopted"]["persistent_switch"] < losses["pooled"]["persistent_switch"]
            and losses["adopted"]["return_to_established"]
            > losses["pooled"]["return_to_established"]
        )
        # A second adoption exercises withdrawal after undo against the updated revision.
        next_review = preference_review.preview(vault, CONTEXT, "create")
        preference_review.apply(vault, CONTEXT, "create", next_review["confirmation"])
        checks["reapplying_after_undo_restores_pixels_and_prediction"] = score(
            evaluate(), probe
        ) == (adopted, adopted_pixels)
        withdrawal = vault.withdraw(sources[-6:], revision=vault.revision(), use="create")
        checks["withdrawing_recent_sources_restores_neutral_without_reactivating_old_choices"] = (
            set(withdrawal["removed_comparison_ids"]) == set(choices[-3:])
            and score(evaluate(), probe) == (neutral, neutral_pixels)
        )

    return {
        "established": established,
        "trajectory": trajectory,
        "signal": review["signal"],
        "earlier_model_probability_of_recent_choices": [round(float(p), 6) for p in predictions],
        "next_day": metrics,
        **({"counterfactual_squared_error": losses} if reversal else {}),
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write JSON to this file")
    parser.add_argument("--check", action="store_true", help="exit unsuccessfully on failures")
    args = parser.parse_args()
    trials = []
    with (
        tempfile.TemporaryDirectory(prefix="aitwin-review-") as folder,
        patch("aitwin.preferences.datetime", StudyClock),
        patch("aitwin.vault._knowledge_now", lambda: StudyClock.current),
        patch.object(StudyClock, "current", TRAIN_TIME),
    ):
        for owner, trajectory in product(LAYOUTS, RECENT):
            with Vault.create(Path(folder) / f"{owner}-{trajectory}.vault", PASSWORD) as vault:
                trials.append(trial(vault, owner, trajectory))
    failures = [
        [t["established"], t["trajectory"], name]
        for t in trials
        for name, passed in t["checks"].items()
        if not passed
    ]
    report = {
        "protocol": "synthetic-visual-preference-review-v1",
        "runtime": {
            "python": platform.python_version(),
            **{
                package: version(package)
                for package in ("numpy", "Pillow", "scikit-learn", "scipy")
            },
        },
        "established_daily_choices": ESTABLISHED_DAYS,
        "recent_switch_from_established": RECENT,
        "render_seeds": SEEDS,
        "checks_passed": sum(len(t["checks"]) for t in trials) - len(failures),
        "failures": failures,
        "trials": trials,
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return int(args.check and bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
