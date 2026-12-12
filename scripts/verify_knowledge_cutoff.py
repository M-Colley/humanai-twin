"""Measure event-time and knowledge-time leakage in a synthetic owner vault."""

import argparse
import hashlib
import json
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from evaluate_workflow import (
    CONTEXTS,
    PASSWORD,
    TRAIN_TIME,
    StudyClock,
    command,
    ingest,
    journey,
    teach,
    write_day,
)

from aitwin.vault import Vault

CONTEXT = CONTEXTS[0]
CUTOFF = TRAIN_TIME + timedelta(days=1)
LATE = CUTOFF + timedelta(days=1)
RECENT_EVENT = (TRAIN_TIME - timedelta(minutes=15)).isoformat()
EVENT_ONLY = ("--before", CUTOFF.isoformat())
KNOWLEDGE_ONLY = ("--known-before", CUTOFF.isoformat())
DUAL_CUTOFF = (*EVENT_ONLY, *KNOWLEDGE_ONLY)
COPY_PASSWORD = "separate synthetic passphrase for the rekeyed vault"


def note(path, description, *, event=RECENT_EVENT, grant="recall"):
    return command(path, ["note", description, "--at", event, "--use", grant])["id"]


def recalled(path, query, *cutoffs):
    return {row["id"] for row in command(path, ["recall", query, *cutoffs])}


def feedback(assistance):
    return {entry["comparison_id"] for row in assistance["ranking"] for entry in row["feedback"]}


def reset_preferences(path):
    args = ["reset-preferences", "--context", CONTEXT, "--purpose", "create"]
    preview = command(path, args)
    return command(path, [*args, "--confirm", preview["confirmation"]])["id"]


def seeded_fit(path, output):
    result = journey(
        path,
        "lesson",
        CONTEXT,
        *DUAL_CUTOFF,
        "--output",
        str(output),
        "--seed",
        "73",
        "--size",
        "64",
    )
    assistance = result["assistance"].copy()
    assistance.pop("revision")
    return assistance, hashlib.sha256(output.read_bytes()).hexdigest()


def assay(folder):
    owner = folder / "owner.vault"
    reference = folder / "survivor-reference.vault"
    rekeyed = folder / "transferred.vault"
    with patch("aitwin.vault._knowledge_now", return_value=TRAIN_TIME):
        command(owner, ["init"])
        images = ingest(owner, write_day(folder, "lesson", 0))
        early_choice = teach(owner, CONTEXT, images["vertical"])
        command(owner, ["backup", str(reference)])
        corrected = note(owner, "daybook initial account")
        regranted = note(owner, "violet marker", grant="none")
        future_event = note(owner, "future lantern", event=LATE.isoformat())

    with patch("aitwin.vault._knowledge_now", return_value=CUTOFF):
        at_boundary = note(owner, "boundary trinket")

    with patch("aitwin.vault._knowledge_now", return_value=LATE):
        # A delayed write may carry a backdated action clock or an earlier event time.
        with patch.object(StudyClock, "current", TRAIN_TIME + timedelta(hours=1)):
            late_choice = teach(owner, CONTEXT, images["horizontal"])
        event_only_feedback = journey(owner, "lesson", CONTEXT, *EVENT_ONLY)["assistance"]
        with patch.object(StudyClock, "current", TRAIN_TIME + timedelta(hours=2)):
            late_reset = reset_preferences(owner)
        manifest = folder / "delayed.jsonl"
        manifest.write_text(
            json.dumps({"at": RECENT_EVENT, "note": "lagged quarry"}) + "\n", encoding="utf-8"
        )
        delayed_review = journey(
            owner,
            "lagged quarry",
            CONTEXT,
            "--manifest",
            str(manifest),
            "--stream",
            "delayed-review",
            "--use",
            "recall",
            "--purpose",
            "recall",
            answers=("s",),
        )["review"]
        (late_ingest,) = delayed_review["saved_ids"]
        command(
            owner,
            ["edit", corrected, "--description", "corrected cedar", "--reaction", "positive"],
        )
        command(owner, ["edit", regranted, "--use", "recall"])

    def event_leak(query, identifier):
        return (
            recalled(owner, query, *EVENT_ONLY) == {identifier}
            and recalled(owner, query, *DUAL_CUTOFF) == set()
        )

    owner_fit, owner_png = seeded_fit(owner, folder / "owner.png")
    reference_fit, reference_png = seeded_fit(reference, folder / "reference.png")
    after_reset = journey(owner, "lesson", CONTEXT, *EVENT_ONLY)["assistance"]
    with Vault.open(owner, PASSWORD) as vault:
        _, known = vault.records_with_revision(known_before=CUTOFF.isoformat())
    checks = {
        "late_backdated_ingest_is_excluded": event_leak("lagged quarry", late_ingest),
        "post_cutoff_correction_and_reaction_are_excluded": event_leak(
            "corrected cedar", corrected
        ),
        "post_cutoff_grant_is_excluded": event_leak("violet marker", regranted),
        "approval_at_cutoff_is_excluded": event_leak("boundary trinket", at_boundary),
        "event_and_knowledge_bounds_are_independent": (
            recalled(owner, "future lantern", *KNOWLEDGE_ONLY) == {future_event}
            and recalled(owner, "future lantern", *DUAL_CUTOFF) == set()
        ),
        "reopened_vault_selects_only_current_versions_known_before_cutoff": (
            {row["id"] for row in known} == {*images.values(), early_choice, future_event}
        ),
        "late_backdated_comparison_is_excluded": (
            late_choice in feedback(event_only_feedback) and feedback(owner_fit) == {early_choice}
        ),
        "late_backdated_reset_is_excluded": (
            after_reset.get("preference_reset", {}).get("id") == late_reset
            and "preference_reset" not in owner_fit
        ),
        "dual_cutoff_fit_and_seeded_png_match_the_retained_evidence_control": (
            owner_fit == reference_fit and owner_png == reference_png
        ),
    }

    with patch("aitwin.vault._knowledge_now", return_value=LATE):
        command(owner, ["rekey", str(rekeyed)], answers=(COPY_PASSWORD, COPY_PASSWORD))
    with patch("evaluate_workflow.PASSWORD", COPY_PASSWORD):
        rekeyed_fit, rekeyed_png = seeded_fit(rekeyed, folder / "rekeyed.png")
    checks["rekey_preserves_known_times_and_seeded_output"] = (
        rekeyed_fit == owner_fit and rekeyed_png == owner_png
    )

    first_event = TRAIN_TIME - timedelta(hours=1)
    scope = [
        "withdraw",
        "--since",
        first_event.isoformat(),
        "--before",
        (first_event + timedelta(seconds=30)).isoformat(),
        "--revoke",
        "create",
    ]
    with patch("aitwin.vault._knowledge_now", return_value=LATE + timedelta(minutes=1)):
        preview = command(owner, scope)
        withdrawn = command(owner, [*scope, "--confirm", preview["confirmation"]])
        current = command(owner, ["show", images["vertical"]])
        after_withdrawal = journey(owner, "lesson", CONTEXT, *DUAL_CUTOFF)["assistance"]
        command(owner, ["forget", images["horizontal"]])
        after_forgetting = journey(owner, "lesson", CONTEXT, *DUAL_CUTOFF)["assistance"]
    checks["later_revoke_and_forget_dominate_retrospective_cutoffs"] = (
        withdrawn["changed_ids"] == [images["vertical"]]
        and early_choice in withdrawn["removed_comparison_ids"]
        and current["uses"] == ["recall"]
        and after_withdrawal["evidence_ids"] == [images["horizontal"]]
        and not feedback(after_withdrawal)
        and after_forgetting["evidence_ids"] == []
    )
    return checks, {
        "retrospective": owner_png,
        "survivor_control": reference_png,
        "rekeyed": rekeyed_png,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON report to this file")
    parser.add_argument("--check", action="store_true", help="fail on any unmet expectation")
    args = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() as directory,
        patch("aitwin.preferences.datetime", StudyClock),
    ):
        checks, image_hashes = assay(Path(directory))
    failures = [check for check, passed in checks.items() if not passed]
    report = {
        "protocol": "dual-clock-retained-evidence-v1",
        "cutoff": CUTOFF.isoformat(),
        "checks": checks,
        "checks_passed": len(checks) - len(failures),
        "failures": failures,
        "png_sha256": image_hashes,
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return int(args.check and bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
