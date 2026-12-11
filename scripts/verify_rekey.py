"""Verify passphrase changes through fresh CLI processes with synthetic experiences."""

import argparse
import hashlib
import json
import re
import secrets
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from evaluate_workflow import write_day
from PIL import Image

ACTIVITY = ["journey", "lesson", "--context", "making a print", "--limit", "2"]
SEED = 773
SIZE = 128


def invoke(vault, password, args, *, answers=(), fails=False, private=()):
    """Run the real CLI, sending the passphrase and any review answers through stdin."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "aitwin.cli",
            "--vault",
            str(vault),
            "--password-stdin",
            *map(str, args),
        ],
        input="\n".join((password, *answers, "")),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if any(
        value in output for value in (password, *private) for output in (proc.stdout, proc.stderr)
    ):
        raise AssertionError("CLI disclosed a synthetic passphrase")
    if fails:
        if proc.returncode != 1 or not proc.stderr.startswith("aitwin:"):
            raise AssertionError(f"{args[0]} did not report the expected failure")
        return proc.stderr
    if proc.returncode:
        raise RuntimeError(f"{args[0]} failed: {proc.stderr.strip()}")
    if args[0] == "init":
        return None
    for match in reversed(list(re.finditer(r"[{\[]", proc.stdout))):
        try:
            return json.loads(proc.stdout[match.start() :])
        except json.JSONDecodeError:
            continue
    raise AssertionError(f"{args[0]} did not return its final JSON result")


def render(vault, password, path, as_of, winner, choice):
    args = [
        *ACTIVITY,
        "--before",
        as_of,
        "--output",
        path,
        "--seed",
        str(SEED),
        "--size",
        str(SIZE),
    ]
    result = invoke(vault, password, args)
    brief = result["assistance"]
    assert brief["evidence_ids"][0] == winner
    assert brief["weights"][winner] > 0.5
    assert {c["comparison_id"] for row in brief["ranking"] for c in row["feedback"]} == {choice}
    assert result["generation"]["weights"] == brief["weights"]
    with Image.open(path) as image:
        assert image.format == "PNG" and image.size == (SIZE, SIZE)
        image.verify()
    return path.read_bytes(), brief["weights"]


def verify(folder):
    source = folder / "original.vault"
    archive = folder / "archive.vault"
    dest = folder / "rotated.vault"
    old, new, mismatch = (secrets.token_urlsafe(32) for _ in range(3))
    invoke(source, old, ["init"])
    manifest = write_day(folder, "lesson", 0)
    replay = [
        *ACTIVITY,
        "--manifest",
        manifest,
        "--stream",
        "synthetic lesson",
        "--use",
        "create",
        "--use",
        "recall",
        "--visual-memory",
    ]
    review_answers = ("e", "lesson", "s", "e", "lesson", "s")
    reviewed = invoke(source, old, replay, answers=review_answers)["review"]
    ids = reviewed["saved_ids"]
    assert reviewed["added"] == 2 and len(set(ids)) == 2
    offer = invoke(source, old, ACTIVITY)["assistance"]
    options = [a["source"]["id"] for a in offer["alternatives"]]
    assert set(options) == set(ids)
    choice = invoke(
        source, old, [*ACTIVITY, "--teach"], answers=(str(options.index(ids[0]) + 1),)
    )["comparison"]
    original = invoke(source, old, ["list"])
    assert len(original) == 3 and {r["id"] for r in original} == {*ids, choice}
    assert all(set(row["uses"]) == {"recall", "create"} for row in original if row["id"] in ids)
    assert set(
        invoke(source, old, [*ACTIVITY, "--purpose", "recall"])["assistance"]["evidence_ids"]
    ) == set(ids)
    # Freeze the inference time so that decay of the taught preference is identical.
    latest = max(datetime.fromisoformat(row["occurred_at"]) for row in original)
    as_of = (latest + timedelta(microseconds=1)).astimezone(UTC).isoformat()
    reference = render(source, old, folder / "before.png", as_of, ids[0], choice)
    invoke(source, old, ["backup", archive])

    baseline_files = set(folder.iterdir())
    rekey = ["rekey", dest]
    invoke(source, old, rekey, answers=(new, mismatch), private=(new, mismatch), fails=True)
    assert set(folder.iterdir()) == baseline_files
    receipt = invoke(source, old, rekey, answers=(new, new), private=(new,))
    assert Path(receipt["rekeyed_vault"]) == dest
    assert set(folder.iterdir()) == baseline_files | {dest}
    protected_bytes = dest.read_bytes()
    invoke(source, old, rekey, answers=(new, new), private=(new,), fails=True)
    assert dest.read_bytes() == protected_bytes and set(folder.iterdir()) == baseline_files | {
        dest
    }
    for vault, wrong in ((dest, old), (source, new), (archive, new)):
        assert "authentication" in invoke(vault, wrong, ["list"], fails=True).lower()
    assert invoke(dest, new, ["list"]) == original
    repeated = invoke(dest, new, replay, answers=review_answers)["review"]
    assert (
        repeated["saved_ids"] == ids
        and repeated["already_present"] == 2
        and repeated["added"] == 0
    )
    assert invoke(dest, new, ["list"]) == original
    assert render(dest, new, folder / "after.png", as_of, ids[0], choice) == reference

    events = [datetime.fromisoformat(row["occurred_at"]) for row in original if row["id"] in ids]
    selection = [
        "withdraw",
        "--revoke",
        "create",
        "--since",
        min(events).isoformat(),
        "--before",
        (max(events) + timedelta(seconds=1)).isoformat(),
    ]
    preview = invoke(dest, new, selection)
    assert {item["id"] for item in preview["targets"]} == set(ids)
    applied = invoke(dest, new, [*selection, "--confirm", preview["confirmation"]])
    assert set(applied["changed_ids"]) == set(ids) and applied["removed_comparison_ids"] == [
        choice
    ]
    repeated = invoke(dest, new, replay, answers=review_answers)["review"]
    assert (
        repeated["saved_ids"] == ids
        and repeated["already_present"] == 2
        and repeated["added"] == 0
    )
    retained = invoke(dest, new, ["list"])
    assert {r["id"] for r in retained} == set(ids) and all(
        r["uses"] == ["recall"] for r in retained
    )
    assert set(
        invoke(dest, new, [*ACTIVITY, "--purpose", "recall"])["assistance"]["evidence_ids"]
    ) == set(ids)
    assert invoke(dest, new, ACTIVITY)["assistance"]["evidence_ids"] == []
    blocked = folder / "withdrawn.png"
    assert "eligible" in invoke(dest, new, [*ACTIVITY, "--output", blocked], fails=True)
    assert not blocked.exists()
    for vault in (source, archive):
        assert invoke(vault, old, ["list"]) == original
        assert (
            render(vault, old, folder / f"{vault.stem}.png", as_of, ids[0], choice) == reference
        )
    return {
        "protocol": "synthetic-cli-rekey-v1",
        "observations": len(ids),
        "retained_comparisons_before_withdrawal": 1,
        "replayed_slots_after_rekey": len(ids),
        "generated_png": {
            "size": SIZE,
            "seed": SEED,
            "sha256": hashlib.sha256(reference[0]).hexdigest(),
        },
        "mismatched_confirmation_left_no_file": True,
        "existing_destination_preserved": True,
        "cross_passphrase_attempts_rejected": 3,
        "record_contents_and_generation_matched": True,
        "new_vault_withdrawal_preserved_recall": True,
        "original_and_archive_retained_generation": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write a synthetic JSON verification report")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="aitwin-rekey-") as temp:
        result = verify(Path(temp))
    data = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
