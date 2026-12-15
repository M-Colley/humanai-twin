"""Review one synthetic owner's changing forest preferences in the real local workflow."""

import argparse
import json
import os
import socket
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluate_workflow import StudyClock
from personal_forest import CONTEXT, CUE, FIRST, _hash, _stimuli

from aitwin import preference_review
from aitwin.journey import export
from aitwin.preferences import comparison
from aitwin.vault import Vault
from aitwin.workflow import LiveTwin

PASSPHRASE = "temporary synthetic forest"
CHOICES = ["autumn"] * 9 + ["winter"] * 3


def prepare(vault, folder, start):
    # Replay one pair. The later query retrieves only two previously unseen variants.
    stimuli, _ = _stimuli(folder)
    StudyClock.current = start
    lesson = {
        key: vault.add({**row, "occurred_at": start.isoformat()})
        for key, row in stimuli["lesson"].items()
    }
    live = LiveTwin(vault)
    for choice in CHOICES:
        StudyClock.current += timedelta(hours=1)
        offer = live.current().assist("footbridge", CONTEXT, visual=True)
        comparison(vault, offer, lesson[choice])
    StudyClock.current += timedelta(hours=1)
    return {
        vault.add({**row, "occurred_at": StudyClock.current.isoformat()}): key
        for key, row in stimuli["later"].items()
    }


def desktop(path):
    import tkinter as tk

    from aitwin.desktop import Desktop

    root = tk.Tk()
    app = Desktop(root, path)
    root.title("Forest review | Temporary public example | Use synthetic data only")
    app.password.set(PASSPHRASE)
    app.unlock(False)
    panel = app.session.activity
    app.session.tabs.select(panel)
    panel.context.set(CONTEXT)
    panel.purpose.set("create")
    panel.query.set(CUE)
    panel.review_choices()
    app.session.status.set("Try either option. Closing the example discards the temporary vault.")
    root.mainloop()


def rehearse(vault, later, output, model=None, device="cpu"):
    live = LiveTwin(vault)
    review = preference_review.preview(vault, CONTEXT, "create")
    outcomes = preference_review.impact(live.current(), review, CUE, limit=1, require_guide=True)
    preview = {key: later[rows[0]["id"]] for key, rows in outcomes.items()}
    if preview != {"current": "autumn", "recent": "winter"}:
        raise AssertionError("The two options must select different held-out sources.")

    def generate(stage, predicted):
        brief = live.current().assist(CUE, CONTEXT, limit=1, require_guide=True)
        path = output / f"{stage}.png"
        trace = export(live, brief, path, seed=23, size=512, neural_model=model, device=device)
        if [later[uid] for uid in trace["evidence_ids"]] != [predicted]:
            raise AssertionError("The applied evidence differs from the preview.")
        return _hash(path)

    hashes = {"current": generate("current", preview["current"])}
    reset = preference_review.apply(vault, CONTEXT, "create", review["confirmation"])
    hashes["recent"] = generate("recent", preview["recent"])
    vault.forget(reset)
    hashes["undo"] = generate("undo", preview["current"])
    if hashes["current"] != hashes["undo"] or hashes["current"] == hashes["recent"]:
        raise AssertionError("Expected different images and byte-identical recovery after undo.")
    return {
        "synthetic": True,
        "activity": CONTEXT,
        "query": CUE,
        "seed": 23,
        "renderer": "Klein" if model else "pattern",
        "lesson_choices": CHOICES,
        "distinct_lesson_pairs": review["distinct_pairs"],
        "signal": review["signal"],
        "earlier_probability_of_winter": round(review["recent"][0]["probability"], 6),
        "predicted_and_observed_evidence": preview,
        "sha256": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--desktop", action="store_true", help="try both choices in a temporary vault"
    )
    mode.add_argument(
        "--output", type=Path, help="create a directory for three images and a trace"
    )
    parser.add_argument(
        "--klein", type=Path, help="use the local image model for scripted exports"
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    if args.desktop and args.klein:
        parser.error("Use --output with --klein.")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    attempts = []

    def deny(*args, **kwargs):
        attempts.append(True)
        raise OSError("Python networking is disabled for the forest example.")

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "example.vault"
        start = datetime.now(UTC) - timedelta(days=1) if args.desktop else FIRST
        with (
            Vault.create(path, PASSPHRASE) as vault,
            patch("aitwin.preferences.datetime", StudyClock),
            patch("aitwin.vault._knowledge_now", lambda: StudyClock.current),
            patch.object(StudyClock, "current", start),
        ):
            later = prepare(vault, Path(tmp), start)
            if args.output:
                with ExitStack() as checks:
                    checks.enter_context(
                        patch.dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
                    )
                    for obj, name in (
                        (socket, "getaddrinfo"),
                        (socket.socket, "connect"),
                        (socket.socket, "connect_ex"),
                    ):
                        checks.enter_context(patch.object(obj, name, deny))
                    report = rehearse(vault, later, args.output, args.klein, args.device)
                report["python_network_attempts"] = len(attempts)
                if attempts:
                    raise AssertionError("The example attempted to use the network.")
                text = json.dumps(report, indent=2) + "\n"
                (args.output / "review.json").write_text(text, encoding="utf-8")
                print(text, end="")
        if args.desktop:
            desktop(path)


if __name__ == "__main__":
    main()
