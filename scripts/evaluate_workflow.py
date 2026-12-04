"""Exercise contextual preference transfer and withdrawal through the installed CLI entry point."""

import argparse
import io
import json
import platform
import re
import sys
import tempfile
import wave
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from aitwin.cli import main as cli

TRAIN_TIME = datetime(2026, 1, 6, 12, tzinfo=UTC)
TEST_TIME = TRAIN_TIME + timedelta(days=1)
CONTEXTS = ("making a print", "planning a display")
LAYOUTS = ("vertical", "horizontal")
PASSWORD = "only synthetic vaults use this passphrase"


class StudyClock(datetime):
    """Reproduce the instant when the simulated owner records a preference."""

    current = TRAIN_TIME

    @classmethod
    def now(cls, tz=None):
        return cls.current.astimezone(tz)


def command(vault, args, answers=()):
    """Exercise argparse, review prompts, real vault opening/closing and the result printer."""
    out, err = io.StringIO(), io.StringIO()
    lines = "\n".join((PASSWORD, *answers, ""))
    with (
        patch.object(sys, "stdin", io.StringIO(lines)),
        redirect_stdout(out),
        redirect_stderr(err),
    ):
        code = cli(["--vault", str(vault), "--password-stdin", *args])
    if code:
        raise RuntimeError(f"{args[0]} exited {code}: {err.getvalue().strip()}")
    if args[0] == "init":
        return None
    transcript = out.getvalue().rstrip()
    # An interactive review prints preliminary JSON and prompts without trailing newlines.
    for match in reversed(list(re.finditer(r"[{\[]", transcript))):
        try:
            return json.loads(transcript[match.start() :])
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Missing machine-readable result from {args[0]}")


def write_day(folder, day, variant):
    """Create equal-palette, equal-area patterns with changed spatial phase on day two."""
    offset = (0 if day == "lesson" else 1) + variant
    width = (4, 8, 16)[variant % 3]
    y, x = np.indices((128, 128))
    colors = np.array([(34, 51, 68), (204, 221, 170)], dtype=np.uint8)
    at = (TRAIN_TIME if day == "lesson" else TEST_TIME) - timedelta(hours=1)
    wav = folder / f"{day}.wav"
    amplitude = 2500 + 250 * variant
    signal = np.sin(np.arange(8000) * (2 * np.pi * (250 + 20 * variant) / 16000))
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes((signal * amplitude).astype("<i2").tobytes())
    items = []
    for slot, axis in enumerate((x, y)):
        image = folder / f"{day}-{slot}.png"
        Image.fromarray(colors[(axis + offset) // width % 2]).save(image)
        items.append(
            {
                "at": (at + timedelta(minutes=slot)).isoformat(),
                "image": image.name,
                "audio": wav.name,
                "note": day,
            }
        )
    manifest = folder / f"{day}.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in items), encoding="utf-8")
    return manifest


def journey(vault, query, context, *options, answers=()):
    return command(
        vault, ["journey", query, "--context", context, "--limit", "2", *options], answers=answers
    )


def ingest(vault, manifest):
    day = manifest.stem
    review = journey(
        vault,
        day,
        CONTEXTS[0],
        "--manifest",
        str(manifest),
        "--stream",
        day,
        "--use",
        "recall",
        "--use",
        "create",
        "--visual-memory",
        answers=("e", day, "s", "e", day, "s"),
    )["review"]
    if review["added"] != 2 or len(set(review["saved_ids"])) != 2:
        raise RuntimeError(f"Expected two separately approved experiences from {manifest.name}")
    return dict(zip(LAYOUTS, review["saved_ids"], strict=True))


def teach(vault, context, winner):
    offer = journey(vault, "lesson", context)["assistance"]
    ids = [row["source"]["id"] for row in offer["alternatives"]]
    report = journey(vault, "lesson", context, "--teach", answers=(str(1 + ids.index(winner)),))
    return report["comparison"]


def gradient_balance(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L"), dtype=float)
    dx, dy = [float(np.abs(np.diff(pixels, axis=axis)).mean()) for axis in (1, 0)]
    return (dx - dy) / (dx + dy) if dx + dy else 0.0


def trial(folder, variant, swap):
    vault = folder / "owner.vault"
    command(vault, ["init"])
    train = ingest(vault, write_day(folder, "lesson", variant))
    goals = dict(zip(CONTEXTS, reversed(LAYOUTS) if swap else LAYOUTS, strict=True))
    choices = {ctx: teach(vault, ctx, train[layout]) for ctx, layout in goals.items()}
    probe = ingest(vault, write_day(folder, "exhibit", variant))
    if set(train.values()) & set(probe.values()):
        raise AssertionError("Held-out experience IDs overlap with comparison sources")
    checks = {}
    cutoff = ["--before", TEST_TIME.isoformat()]
    hidden = journey(vault, "exhibit", CONTEXTS[0], "--before", TRAIN_TIME.isoformat())
    checks["future_experiences_hidden"] = hidden["assistance"]["evidence_ids"] == []
    baseline_path = folder / "untaught.png"
    render_options = ["--seed", "773", "--size", "128"]
    baseline = journey(
        vault,
        "exhibit",
        "untaught activity",
        *cutoff,
        "--output",
        str(baseline_path),
        *render_options,
    )["assistance"]
    checks["equal_baseline"] = set(baseline["weights"]) == set(probe.values()) and all(
        abs(weight - 0.5) < 1e-9 for weight in baseline["weights"].values()
    )
    checks["corrected_captions_equal"] = all(
        record["description"] == "exhibit" for record in baseline["evidence"]
    )
    observations = command(vault, ["list"])
    checks["audio_visual_channels_saved"] = all(
        {"episode", "visual_memory", "rms_dbfs"} <= row["features"].keys()
        for row in observations
        if row["id"] in {*train.values(), *probe.values()}
    )
    decisions = [row for row in observations if row.get("kind") == "comparison"]
    checks["decision_sources_only_in_lesson"] = len(decisions) == 2 and all(
        {r["id"] for r in row["references"]} == set(train.values()) for row in decisions
    )
    results = {}
    for context, layout in goals.items():
        uid = probe[layout]
        path = folder / f"{layout}.png"
        report = journey(
            vault,
            "exhibit",
            context,
            *cutoff,
            "--output",
            str(path),
            *render_options,
        )
        brief = report["assistance"]
        where = [c["comparison_id"] for r in brief["ranking"] for c in r["feedback"]]
        checks[f"{layout}_top1"] = brief["evidence_ids"][0] == uid
        checks[f"{layout}_decision_provenance"] = set(where) == {choices[context]}
        checks[f"{layout}_render_evidence"] = set(report["generation"]["evidence_ids"]) == set(
            probe.values()
        )
        checks[f"{layout}_render_weights"] = all(
            abs(report["generation"]["weights"][key] - weight) < 1e-9
            for key, weight in brief["weights"].items()
        )
        balance = gradient_balance(path)
        checks[f"{layout}_generated_orientation"] = (
            balance > 0 if layout == "vertical" else balance < 0
        )
        recall = journey(vault, "exhibit", context, *cutoff, "--purpose", "recall")["assistance"]
        checks[f"{layout}_purpose_isolation"] = recall["weights"] == baseline["weights"]
        late = journey(
            vault, "exhibit", context, "--before", (TEST_TIME + timedelta(days=60)).isoformat()
        )["assistance"]
        checks[f"{layout}_decay"] = 0.5 < late["weights"][uid] < brief["weights"][uid]
        results[layout] = {
            "target_weight": round(brief["weights"][uid], 6),
            "target_weight_after_60_more_days": round(late["weights"][uid], 6),
            "pixel_gradient_balance": round(balance, 6),
        }
    context = CONTEXTS[0]
    original = goals[context]
    opposite = next(layout for layout in LAYOUTS if layout != original)
    with patch.object(StudyClock, "current", TEST_TIME + timedelta(days=60)):
        new_choice = teach(vault, context, train[opposite])
        updated = journey(vault, "exhibit", context)["assistance"]
        checks["recent_opposing_choice_changes_same_activity"] = (
            updated["evidence_ids"][0] == probe[opposite]
        )
        historical = journey(vault, "exhibit", context, *cutoff)["assistance"]
        checks["later_choice_excluded_from_earlier_cutoff"] = (
            historical["evidence_ids"][0] == probe[original]
        )
        command(vault, ["forget", new_choice])
        undone = journey(vault, "exhibit", context)["assistance"]
        checks["forgetting_recent_choice_restores_old_preference"] = (
            undone["evidence_ids"][0] == probe[original]
        )
    command(vault, ["edit", train["vertical"], "--use", "recall"])
    after = command(vault, ["list"])
    checks["decisions_removed_on_withdrawal"] = not any(
        row.get("kind") == "comparison" for row in after
    )
    for context, layout in goals.items():
        output = folder / f"withdrawn-{layout}.png"
        withdrawn = journey(
            vault, "exhibit", context, *cutoff, "--output", str(output), *render_options
        )["assistance"]
        checks[f"{layout}_baseline_pixels_restored"] = (
            output.read_bytes() == baseline_path.read_bytes()
        )
        checks[f"{layout}_baseline_restored"] = withdrawn["weights"] == baseline[
            "weights"
        ] and not any(row["feedback"] for row in withdrawn["ranking"])
    command(vault, ["edit", train["vertical"], "--use", "create", "--use", "recall"])
    restored = journey(vault, "exhibit", CONTEXTS[0], *cutoff)["assistance"]
    checks["old_choices_stay_deleted_after_restoring_permission"] = (
        restored["weights"] == baseline["weights"]
    )
    return {
        "variant": variant,
        "reversed_owner_choices": swap,
        "untaught_top1_correct": sum(
            baseline["evidence_ids"][0] == probe[layout] for layout in goals.values()
        ),
        "layouts": results,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON report to this file")
    parser.add_argument(
        "--check", action="store_true", help="exit unsuccessfully for failed expectations"
    )
    args = parser.parse_args()
    trials = []
    with tempfile.TemporaryDirectory() as root, patch("aitwin.preferences.datetime", StudyClock):
        for variant in range(3):
            for swap in (False, True):
                folder = Path(root) / f"{variant}-{int(swap)}"
                folder.mkdir()
                trials.append(trial(folder, variant, swap))
    errors = [(i, k) for i, t in enumerate(trials) for k, v in t["checks"].items() if not v]
    report = {
        "protocol": "contextual-visual-transfer-v1",
        "environment": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("scikit-learn", "numpy", "Pillow", "cryptography")},
        },
        "synthetic_owners": len(trials),
        "fixture_pairs": 3,
        "context_queries": 2 * len(trials),
        "untaught_top1_correct": sum(t["untaught_top1_correct"] for t in trials),
        "taught_top1_correct": sum(
            t["checks"][f"{layout}_top1"] for t in trials for layout in LAYOUTS
        ),
        "generated_layout_correct": sum(
            t["checks"][f"{layout}_generated_orientation"] for t in trials for layout in LAYOUTS
        ),
        "checks_passed": sum(len(t["checks"]) for t in trials) - len(errors),
        "failures": errors,
        "trials": trials,
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return int(args.check and bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
