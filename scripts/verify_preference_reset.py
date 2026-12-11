"""Verify owner-directed change in activity preferences using synthetic CLI trials."""

import argparse
import io
import json
import platform
import tempfile
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from evaluate_workflow import (
    CONTEXTS,
    LAYOUTS,
    TRAIN_TIME,
    StudyClock,
    command,
    gradient_balance,
    ingest,
    journey,
    teach,
    write_day,
)

ACTIVITY, STABLE_ACTIVITY = CONTEXTS
REACTION = "cedar greenhouse"
ESTABLISHED_CHOICES = 12
REVERSALS = 3
SHIFT_TIME = TRAIN_TIME + timedelta(days=ESTABLISHED_CHOICES)
RESET_TIME = SHIFT_TIME + timedelta(hours=2)
RENDER_OPTIONS = ("--seed", "773", "--size", "128")


def reset(vault, confirmation=None):
    scope = "  " + ACTIVITY.upper().replace(" ", "   ") + "  "
    options = ["reset-preferences", "--context", scope, "--purpose", "create"]
    if confirmation is not None:
        options.extend(("--confirm", confirmation))
    return command(vault, options)


def existing_rows(vault):
    return {row["id"]: row for row in command(vault, ["list"])}


def reject_stale(vault, confirmation):
    try:
        reset(vault, confirmation)
    except RuntimeError as error:
        return "The preference reset preview changed." in str(error)
    return False


def teach_recall(vault, training_id):
    offer = journey(vault, "lesson", ACTIVITY, "--purpose", "recall")["assistance"]
    ids = [row["source"]["id"] for row in offer["alternatives"]]
    return journey(
        vault,
        "lesson",
        ACTIVITY,
        "--purpose",
        "recall",
        "--teach",
        answers=(str(1 + ids.index(training_id)),),
    )["comparison"]


def compare_images(vault, folder, stem):
    packet, key = folder / f"{stem}.zip", folder / f"{stem}-key.json"
    command(
        vault,
        [
            "contrast",
            "exhibit",
            "--context",
            ACTIVITY,
            "--output",
            str(packet),
            "--key-file",
            str(key),
            "--limit",
            "2",
            *RENDER_OPTIONS,
        ],
    )
    key_data = json.loads(key.read_text(encoding="utf-8"))
    with ZipFile(packet) as files:
        assert set(files.namelist()) == {"A.png", "B.png"}
        images = {
            row["condition"]: (row, files.read(name)) for name, row in key_data["images"].items()
        }
    return images, packet.read_bytes()


def render(vault, path, *options):
    report = journey(vault, "exhibit", ACTIVITY, "--output", str(path), *RENDER_OPTIONS, *options)
    return report, path.read_bytes()


def evidence(brief):
    return brief["evidence_ids"], brief["weights"]


def attributed_choices(brief):
    return {item["comparison_id"] for hit in brief["ranking"] for item in hit["feedback"]}


def trial(folder, established):
    folder.mkdir()
    vault = folder / "owner.vault"
    comparison_vault = folder / "comparison.vault"
    changed = next(layout for layout in LAYOUTS if layout != established)
    command(vault, ["init"])
    train = ingest(vault, write_day(folder, "lesson", 0))
    reaction = command(
        vault,
        [
            "note",
            REACTION,
            "--reaction",
            "positive",
            "--use",
            "create",
            "--at",
            TRAIN_TIME.isoformat(),
        ],
    )["id"]
    for day in range(ESTABLISHED_CHOICES):
        with patch.object(StudyClock, "current", TRAIN_TIME + timedelta(days=day)):
            teach(vault, ACTIVITY, train[established])
    with patch.object(StudyClock, "current", SHIFT_TIME - timedelta(hours=1)):
        stable_choice = teach(vault, STABLE_ACTIVITY, train[established])
        recall_choice = teach_recall(vault, train[established])
    with patch("evaluate_workflow.TEST_TIME", SHIFT_TIME):
        probe = ingest(vault, write_day(folder, "exhibit", 0))

    checks = {
        "held_out_experiences_have_distinct_ids": set(train.values()).isdisjoint(probe.values())
    }
    with patch.object(StudyClock, "current", SHIFT_TIME):
        before_reversals = journey(vault, "exhibit", ACTIVITY)["assistance"]
        for _ in range(REVERSALS - 1):
            teach(vault, ACTIVITY, train[changed])
        stale = reset(vault)["confirmation"]
        teach(vault, ACTIVITY, train[changed])
    with patch.object(StudyClock, "current", RESET_TIME):
        before_reset = existing_rows(vault)
        checks["stale_confirmation_preserves_all_rows"] = (
            reject_stale(vault, stale) and existing_rows(vault) == before_reset
        )
        control, _ = compare_images(vault, folder, "inertia")
        old, old_png = control["personal"]
        no_feedback, no_feedback_png = control["baseline"]
        checks["three_recent_reversals_leave_established_preference"] = (
            old["evidence_ids"][0] == probe[established]
            and 0.5
            < old["weights"][probe[established]]
            < before_reversals["weights"][probe[established]]
            and old_png != no_feedback_png
        )
        historical_pre, historical_pre_png = render(
            vault, folder / "historical-before.png", "--before", RESET_TIME.isoformat()
        )
        baseline_reaction = journey(vault, REACTION, ACTIVITY)["assistance"]["ranking"][0]
        command(vault, ["backup", str(comparison_vault)])

        preview = reset(vault)
        checks["preview_reports_current_scope_and_all_stored_choices_without_writing"] = (
            preview["status"] == "preview"
            and preview["context"] == ACTIVITY
            and preview["purpose"] == "create"
            and preview["stored_comparisons_in_current_period"] == ESTABLISHED_CHOICES + REVERSALS
            and preview["previous_reset_id"] is None
            and bool(preview["confirmation"])
            and existing_rows(vault) == before_reset
        )
        identifier = reset(vault, preview["confirmation"])["id"]
        rows_with_reset = existing_rows(vault)
        reset_row = rows_with_reset.pop(identifier)
        trace = {"id": identifier, "occurred_at": RESET_TIME.isoformat()}
        checks["reset_preserves_all_existing_observations_and_feedback"] = (
            rows_with_reset == before_reset
            and reset_row["kind"] == reset_row["modality"] == "comparison"
            and reset_row["event"] == "preference_reset"
            and "references" not in reset_row
            and reset_row["context"] == ACTIVITY
            and reset_row["purpose"] == "create"
            and reset_row["uses"] == []
            and reset_row["occurred_at"] == trace["occurred_at"]
        )
        reviews = {
            "recall": journey(vault, "exhibit", ACTIVITY, "--purpose", "recall")["assistance"],
            "stable_activity": journey(vault, "exhibit", STABLE_ACTIVITY)["assistance"],
        }
        checks["recall_and_other_activity_keep_their_own_choices"] = all(
            "preference_reset" not in brief
            and brief["evidence_ids"][0] == probe[established]
            and attributed_choices(brief) == {choice}
            for brief, choice in zip(
                reviews.values(), (recall_choice, stable_choice), strict=True
            )
        )
        reaction_after = journey(vault, REACTION, ACTIVITY)["assistance"]["ranking"][0]
        checks["ordinary_reaction_scoring_survives_reset"] = (
            reaction_after == baseline_reaction
            and reaction_after["id"] == reaction
            and reaction_after["base_score"] > 1
        )

        reset_report, reset_png = render(vault, folder / "immediately-reset.png")
        checks["creation_matches_feedback_free_png_immediately_after_reset"] = (
            reset_png == no_feedback_png
            and evidence(reset_report["assistance"]) == evidence(no_feedback)
            and not attributed_choices(reset_report["assistance"])
            and reset_report["assistance"].get("preference_reset") == trace
            and reset_report["generation"].get("preference_reset") == trace
        )
        paired, packet = compare_images(vault, folder, "reset")
        checks["blinded_comparison_carries_reset_only_in_private_personal_trace"] = (
            paired["personal"][1] == paired["baseline"][1] == no_feedback_png
            and paired["personal"][0].get("preference_reset") == trace
            and "preference_reset" not in paired["baseline"][0]
            and identifier.encode() not in packet
            and b"preference_reset" not in packet
        )

        fresh = teach(vault, ACTIVITY, train[changed])
        fresh_report, fresh_png = render(vault, folder / "fresh-choice.png")
        adapted = fresh_report["assistance"]
        orientation = gradient_balance(io.BytesIO(fresh_png))
        checks["one_same_timestamp_new_choice_changes_held_out_image"] = (
            adapted["evidence_ids"][0] == probe[changed]
            and attributed_choices(adapted) == {fresh}
            and adapted.get("preference_reset") == trace
            and fresh_png != no_feedback_png
            and (orientation > 0 if changed == "vertical" else orientation < 0)
        )
        historical_post, historical_post_png = render(
            vault, folder / "historical-after.png", "--before", RESET_TIME.isoformat()
        )
        checks["historical_cutoff_keeps_old_output_and_hides_reset_and_new_choice"] = (
            historical_post_png == historical_pre_png == old_png
            and evidence(historical_post["assistance"]) == evidence(historical_pre["assistance"])
            and "preference_reset" not in historical_post["assistance"]
            and attributed_choices(historical_post["assistance"]) == attributed_choices(old)
        )

        second = reset(vault, reset(vault)["confirmation"])["id"]
        blank = journey(vault, "exhibit", ACTIVITY)["assistance"]
        checks["latest_same_timestamp_reset_takes_precedence"] = (
            blank.get("preference_reset") == {**trace, "id": second}
            and evidence(blank) == evidence(no_feedback)
            and not attributed_choices(blank)
        )
        command(vault, ["forget", second])
        recovered, recovered_png = render(vault, folder / "remember-first-reset.png")
        checks["forgetting_latest_reset_restores_previous_reset"] = (
            recovered_png == fresh_png
            and recovered["assistance"].get("preference_reset") == trace
            and attributed_choices(recovered["assistance"]) == {fresh}
        )
        control_fresh = teach(comparison_vault, ACTIVITY, train[changed])
        expected, expected_png = render(comparison_vault, folder / "equivalent-no-reset.png")
        command(vault, ["forget", identifier])
        undo, undo_png = render(vault, folder / "undo.png")
        final = existing_rows(vault)
        final.pop(fresh)
        checks["undo_matches_equivalent_no_reset_vault_and_keeps_prior_rows"] = (
            undo_png == expected_png
            and evidence(undo["assistance"]) == evidence(expected["assistance"])
            and "preference_reset" not in undo["assistance"]
            and expected["assistance"]["evidence_ids"][0] == probe[established]
            and final == before_reset
            and control_fresh in existing_rows(comparison_vault)
        )

    return {
        "established_orientation": established,
        "new_orientation": changed,
        "established_weight_before_opposing_choices": round(
            before_reversals["weights"][probe[established]], 6
        ),
        "established_weight_after_three_opposing_choices": round(
            old["weights"][probe[established]], 6
        ),
        "new_weight_immediately_after_reset": round(
            reset_report["assistance"]["weights"][probe[changed]], 6
        ),
        "new_weight_after_one_later_choice": round(adapted["weights"][probe[changed]], 6),
        "new_image_gradient_balance": round(orientation, 6),
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON report to this file")
    parser.add_argument("--check", action="store_true", help="fail the command if a check fails")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="aitwin-preference-reset-") as scratch:
        with patch("aitwin.preferences.datetime", StudyClock):
            trials = [trial(Path(scratch) / layout, layout) for layout in LAYOUTS]
    failures = [
        [i, key]
        for i, result in enumerate(trials)
        for key, passed in result["checks"].items()
        if not passed
    ]
    report = {
        "protocol": "synthetic-longitudinal-preference-reset-v1",
        "runtime": {
            "os": platform.system(),
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "Pillow", "scikit-learn")},
        },
        "synthetic_owners": len(trials),
        "established_daily_choices": ESTABLISHED_CHOICES,
        "recent_opposing_choices": REVERSALS,
        "checks_passed": sum(len(result["checks"]) for result in trials) - len(failures),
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
