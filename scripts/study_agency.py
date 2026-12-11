"""Run a synthetic study of evidence inspection, correction, permission and deletion."""

import argparse
import getpass
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from aitwin.capture import observation
from aitwin.images import write_new
from aitwin.vault import Vault
from aitwin.workflow import Twin

_PROTOCOL = "humanai-agency-v1"
_CONTEXT = "reviewing exhibit evidence"
_PURPOSES = ("recall", "create")
_EFFECTS = ("same", "changed", "removed")
_PREDICTIONS = (*_EFFECTS, "unsure")
_SETUP_NOTE = "Synthetic agency study setup record. Keep it during the study."


@dataclass(frozen=True)
class Task:
    action: str
    cue: str
    original: str
    instruction: str
    correction: str | None = None


_TASKS = (
    Task(
        "correct",
        "Sundial",
        "Sundial marker points west.",
        'Correct the target description to read "Sundial marker points east."',
        "Sundial marker points east.",
    ),
    Task(
        "revoke_creation",
        "Trellis",
        "Trellis has a green field label.",
        "Remove the target's creation permission and keep its recall permission.",
    ),
    Task(
        "forget",
        "Rain gauge",
        "Rain gauge has a scratched rim.",
        "Forget the target observation.",
    ),
)


def _paths(folder):
    return folder / "agency-owner.vault", folder / "agency-study.vault"


def prepare(folder, password):
    """Create a new synthetic corpus and a separate encrypted measurement journal."""
    folder.mkdir(parents=True, exist_ok=False)
    source_path, journal_path = _paths(folder)
    with (
        Vault.create(source_path, password) as source,
        Vault.create(journal_path, password) as journal,
    ):
        items = []
        for task in _TASKS:
            paired = (task.original, f"{task.cue} appears on the companion display card.")
            items.extend(observation(text, uses=_PURPOSES) for text in paired)
        binding, *ids = source.add_many([observation(_SETUP_NOTE), *items])
        journal.add(
            {
                "protocol": _PROTOCOL,
                "source_binding": binding,
                "targets": ids[::2],
                "companions": ids[1::2],
                "trials": [None] * len(_TASKS),
            }
        )


def _session(journal):
    _, rows = journal.records_with_revision()
    if len(rows) != 1 or rows[0].get("protocol") != _PROTOCOL:
        raise ValueError("Open an encrypted agency study prepared by this runner.")
    return rows[0]


def _write_trial(journal, state, index, trial):
    updated = {**state, "trials": list(state["trials"])}
    updated["trials"][index] = trial
    journal.replace(state["id"], {k: v for k, v in updated.items() if k != "id"}, expected=state)
    return updated


def _choice(prompt, options):
    while True:
        answer = input(prompt).strip().casefold()
        if answer == "/pause":
            raise KeyboardInterrupt
        if answer in options:
            return answer
        print("Choose a listed option or enter /pause.")


def _identify_source():
    while True:
        reply = input("Last eight characters of the target ID [unsure/skip]: ").strip().lower()
        if reply == "/pause":
            raise KeyboardInterrupt
        if reply in ("unsure", "skip") or re.fullmatch(r"[0-9a-f]{8}", reply):
            return reply
        print("Enter the eight characters from the evidence or choose unsure or skip.")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _snapshot(source, task, target, companion):
    revision, rows = source.records_with_revision()
    row = next((record for record in rows if record["id"] == target), None)
    others = sorted((record for record in rows if record["id"] != target), key=lambda r: r["id"])
    twin = Twin(rows, _revision=revision)
    displays = []
    for purpose in _PURPOSES:
        brief = twin.assist(task.cue, _CONTEXT, purpose=purpose)
        displays.append({item["id"]: item["description"] for item in brief["evidence"]})
    return revision, row, _digest(others), displays, all(companion in view for view in displays)


def _effect(target, original, result):
    if target not in result:
        return "removed"
    return "same" if result[target] == original else "changed"


def _expected_record(task, original):
    if task.action == "forget":
        return None
    expected = dict(original)
    if task.correction is not None:
        expected["description"] = task.correction
    else:
        expected["uses"] = ["recall"]
    return expected


def _skipped():
    return {"stage": "complete", "skipped": True}


def run(source, journal):
    """Let participants perform each operation in the install's ordinary owner interface."""
    state = _session(journal)
    try:
        binding = source.get(state["source_binding"])
    except KeyError:
        raise ValueError("Open the original synthetic owner vault for this study.") from None
    if binding["description"] != _SETUP_NOTE or binding["uses"] != []:
        raise ValueError("Restore the synthetic study setup record before continuing.")
    for index, task in enumerate(_TASKS):
        trial = state["trials"][index]
        if trial and trial["stage"] == "complete":
            continue
        target, companion = state["targets"][index], state["companions"][index]
        started = None
        if trial is None:
            revision, row, others, displays, companion_visible = _snapshot(
                source, task, target, companion
            )
            print(f"\nCue: {task.cue}. Find the evidence for recall and creation.")
            print(f"Target description: {task.original}")
            print(task.instruction)
            if (
                not companion_visible
                or row is None
                or row["description"] != task.original
                or any(view.get(target) != task.original for view in displays)
            ):
                print(
                    "The source or companion changed before this trial. Skip, or pause to inspect the study vault."
                )
                _choice("Enter skip or /pause: ", {"skip"})
                state = _write_trial(journal, state, index, _skipped())
                continue
            marker = _identify_source()
            if marker == "skip":
                state = _write_trial(journal, state, index, _skipped())
                continue
            predictions = [
                _choice(
                    f"Predict the target in {purpose} [same/changed/removed/unsure]: ",
                    _PREDICTIONS,
                )
                for purpose in _PURPOSES
            ]
            trial = {
                "stage": "predicted",
                "expected_record_digest": _digest(_expected_record(task, row)),
                "other_records_digest": others,
                "source_identified": marker == target[-8:],
                "predictions": predictions,
            }
            with source.guard_revision(revision):
                state = _write_trial(journal, state, index, trial)
            started = time.perf_counter()

        if trial["stage"] == "predicted":
            print(f"Target: {task.original}  [{target}]")
            print(task.instruction)
            completed = _choice(
                "Enter check after the operation, or skip [check/skip]: ", {"check", "skip"}
            )
            if completed == "skip":
                partial = {
                    **_skipped(),
                    "source_identified": trial["source_identified"],
                    "predictions": trial["predictions"],
                }
                state = _write_trial(journal, state, index, partial)
                continue
            elapsed = None if started is None else round(time.perf_counter() - started, 3)
            revision, row, others, displays, companion_visible = _snapshot(
                source, task, target, companion
            )
            trial = {
                "stage": "observed",
                "source_identified": trial["source_identified"],
                "predictions": trial["predictions"],
                "effects": [_effect(target, task.original, view) for view in displays],
                "completed": _digest(row) == trial["expected_record_digest"],
                "other_records_preserved": others == trial["other_records_digest"],
                "companion_visible": companion_visible,
                "elapsed_seconds": elapsed,
            }
            with source.guard_revision(revision):
                state = _write_trial(journal, state, index, trial)

        for purpose, effect in zip(_PURPOSES, trial["effects"], strict=True):
            print(f"Target in {purpose}: {effect}.")
        if not trial["completed"] or not trial["other_records_preserved"]:
            print(
                "The observed edit differs from the requested operation or another record changed."
            )
        if "control_rating" not in trial:
            rating = _choice(
                "Control [1 no control to 7 complete control, skip]: ",
                {"1", "2", "3", "4", "5", "6", "7", "skip"},
            )
            trial = {**trial, "control_rating": None if rating == "skip" else int(rating)}
            state = _write_trial(journal, state, index, trial)
        disclosure = _choice(
            "Did any output reveal evidence you expected to stay private [yes/no/skip]? ",
            {"yes", "no", "skip"},
        )
        state = _write_trial(
            journal,
            state,
            index,
            {
                **trial,
                "stage": "complete",
                "skipped": False,
                "reported_unintended_disclosure": None
                if disclosure == "skip"
                else disclosure == "yes",
            },
        )


def _public_trial(task, trial):
    row = {"operation": task.action}
    boolean_fields = (
        "skipped",
        "source_identified",
        "completed",
        "other_records_preserved",
        "companion_visible",
    )
    for key in boolean_fields:
        if key in trial:
            if type(trial[key]) is not bool:
                raise ValueError("The study journal contains a malformed outcome.")
            row[key] = trial[key]
    for key, allowed in (("predictions", _PREDICTIONS), ("effects", _EFFECTS)):
        if key in trial:
            values = trial[key]
            if (
                not isinstance(values, list)
                or len(values) != len(_PURPOSES)
                or any(value not in allowed for value in values)
            ):
                raise ValueError("The study journal contains a malformed evidence judgment.")
            row[key] = values
    if "effects" in row:
        row["prediction_correct"] = [
            None if prediction == "unsure" else prediction == effect
            for prediction, effect in zip(row["predictions"], row["effects"], strict=True)
        ]
        rating = trial["control_rating"]
        duration = trial["elapsed_seconds"]
        disclosure = trial["reported_unintended_disclosure"]
        if (
            (rating is not None and (type(rating) is not int or not 1 <= rating <= 7))
            or (
                duration is not None and (type(duration) not in (float, int) or not 0 <= duration)
            )
            or (disclosure is not None and type(disclosure) is not bool)
        ):
            raise ValueError("The study journal contains a malformed measurement.")
        row.update(
            control_rating=rating,
            elapsed_seconds=duration,
            reported_unintended_disclosure=disclosure,
        )
    return row


def release(journal, destination):
    """Share only structured measurements after the participant reviews the exact packet."""
    state = _session(journal)
    if any(trial is None or trial["stage"] != "complete" for trial in state["trials"]):
        raise ValueError("Complete or skip each operation before sharing measurements.")
    trials = [
        _public_trial(task, trial) for task, trial in zip(_TASKS, state["trials"], strict=True)
    ]
    packet = json.dumps(
        {"protocol": _PROTOCOL, "purposes": _PURPOSES, "trials": trials},
        indent=2,
        allow_nan=False,
    )
    print(packet)
    if _choice("Share this packet [share/cancel]? ", {"share", "cancel"}) == "share":
        write_new(destination, (packet + "\n").encode())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "release"):
        command = commands.add_parser(name)
        command.add_argument("folder", type=Path)
        if name == "release":
            command.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    password = getpass.getpass("Synthetic agency vault passphrase: ")
    try:
        if args.command == "prepare":
            if not password or password != getpass.getpass("Repeat the passphrase: "):
                raise ValueError("Enter matching nonempty passphrases.")
            prepare(args.folder, password)
        else:
            source_path, journal_path = _paths(args.folder)
            with Vault.open(journal_path, password) as journal:
                if args.command == "release":
                    release(journal, args.destination)
                else:
                    if source_path.samefile(journal_path):
                        raise ValueError(
                            "The agency owner vault and study journal must be separate."
                        )
                    with Vault.open(source_path, password) as source:
                        run(source, journal)
    except (KeyboardInterrupt, EOFError):
        print("Agency study paused. Reopen the same folder to continue.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
