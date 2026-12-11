"""Rehearse large-history navigation and withdrawal through the desktop controls.

Run with a graphical session. On headless Linux, use
``xvfb-run -a uv run --locked python scripts/verify_library_pages.py``.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tkinter as tk
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from inspect import getfile
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from tkinter import ttk
from unittest.mock import patch
from zipfile import ZipFile

from aitwin.capture import observation
from aitwin.desktop import Desktop
from aitwin.vault import Vault

PASSWORD = "synthetic library rehearsal"
PAGE_SIZE = 100
START = datetime(2026, 1, 1, tzinfo=UTC)
REPO = Path(__file__).resolve().parents[1]


def populate(path, count):
    ids = []
    with Vault.create(path, PASSWORD) as vault:
        for start in range(0, count, 512):
            ids.extend(
                vault.add_many(
                    observation(
                        f"Synthetic field observation {index}",
                        occurred_at=(START - timedelta(minutes=index)).isoformat(),
                        uses=["recall", "create"],
                    )
                    for index in range(start, min(start + 512, count))
                )
            )
    return ids[::-1]


def find_button(widget, label):
    for child in widget.winfo_children():
        if isinstance(child, ttk.Button) and child.cget("text") == label:
            return child
        if match := find_button(child, label):
            return match
    return None


def page_ids(ui, expected, page):
    offset = PAGE_SIZE * (page - 1)
    visible = ui.tree.get_children()
    assert visible == tuple(expected[offset : offset + PAGE_SIZE])
    pages = (len(expected) + PAGE_SIZE - 1) // PAGE_SIZE
    assert ui.page_summary.get().startswith(f"Page {page:,} of {pages:,}")
    assert ui.newer_page_button.instate(["disabled"]) == (page == 1)
    assert ui.older_page_button.instate(["disabled"]) == (page == pages)
    return visible


def poll_now(root, ui):
    ui.after_cancel(ui.poll)
    ui.poll = ui.after(0, ui._check_library)
    root.update()


@contextmanager
def desktop_session(path):
    root = tk.Tk()
    root.withdraw()
    failures = []
    root.report_callback_exception = lambda _, error, __: failures.append(str(error))
    app = Desktop(root, path)
    try:
        with patch(
            "aitwin.desktop.messagebox.showerror",
            side_effect=lambda _, text, **kw: failures.append(text),
        ):
            yield root, app
    finally:
        try:
            app.close()
        finally:
            if failures:
                raise AssertionError(f"Desktop callbacks failed: {failures}")


def unlock(root, app):
    app.password.set(PASSWORD)
    before = perf_counter()
    find_button(app.gate, "Unlock vault").invoke()
    ui = app.session
    ui.tabs.select(ui.library)
    root.update_idletasks()
    return ui, (perf_counter() - before) * 1000


def rehearse(root, ui, path, expected):
    most_recent = page_ids(ui, expected, 1)[0]

    ui.older_page_button.invoke()
    reviewed = page_ids(ui, expected, 2)[0]
    ui.tree.selection_set(reviewed)
    find_button(ui.library, "Review selected").invoke()
    assert ui.edit_id == reviewed
    ui.description.insert("end", " with an unsaved correction")
    draft = ui.description.get("1.0", "end-1c")

    ui.tabs.select(ui.library)
    ui.newer_page_button.invoke()
    page_ids(ui, expected, 1)
    assert not ui.tree.exists(reviewed)
    assert ui.edit_id == reviewed and ui.description.get("1.0", "end-1c") == draft

    ui.tree.selection_set(most_recent)
    updated_description = "Corrected synthetic observation on the latest page"
    with Vault.open(path, PASSWORD) as other:
        updated = other.get(most_recent)
        del updated["id"]
        other.replace(
            most_recent, {**updated, "description": updated_description, "uses": ["recall"]}
        )
        poll_now(root, ui)
        page_ids(ui, expected, 1)
        assert ui.tree.selection() == (most_recent,)
        assert ui.tree.set(most_recent, "description") == updated_description
        assert ui.tree.set(most_recent, "uses") == "recall"
        assert ui.edit_id == reviewed and ui.description.get("1.0", "end-1c") == draft

        assert other.forget(reviewed)
        expected.remove(reviewed)
        poll_now(root, ui)
        page_ids(ui, expected, 1)
        assert ui.edit_id is None and ui.description.get("1.0", "end-1c") == ""

        latest = other.add(observation("New synthetic encounter", occurred_at=START.isoformat()))
        expected.insert(0, latest)
        poll_now(root, ui)
        assert page_ids(ui, expected, 1)[0] == latest

        revised_during_confirmation = "New description while forgetting was pending"

        def change_then_confirm(*args, **kwargs):
            changed = other.get(latest)
            del changed["id"]
            other.replace(latest, {**changed, "description": revised_during_confirmation})
            return True

        ui.tree.selection_set(latest)
        forget = find_button(ui.library, "Forget selected…")
        with (
            patch("aitwin.desktop.messagebox.askyesno", side_effect=change_then_confirm),
            patch("aitwin.desktop.messagebox.showerror") as refused,
        ):
            forget.invoke()
        refused.assert_called_once()
        assert "The vault changed" in refused.call_args.args[1]
        assert other.get(latest)["description"] == revised_during_confirmation
        assert ui.tree.set(latest, "description") == revised_during_confirmation
        assert ui.tree.selection() == (latest,)
        with patch("aitwin.desktop.messagebox.askyesno", return_value=True):
            forget.invoke()
        expected.remove(latest)
        page_ids(ui, expected, 1)

        oldest = expected[-1]
        assert not ui.tree.exists(oldest)
        with patch("aitwin.desktop.simpledialog.askstring", return_value=oldest):
            ui.review_id_button.invoke()
        assert ui.edit_id == oldest
        assert ui.description.get("1.0", "end-1c") == "Synthetic field observation 0"

        ui.tabs.select(ui.library)
        final_page = (len(expected) + PAGE_SIZE - 1) // PAGE_SIZE
        with patch("aitwin.desktop.simpledialog.askinteger", return_value=final_page):
            ui.jump_page_button.invoke()
        tail = page_ids(ui, expected, final_page)
        receipt = other.withdraw(tail, revision=other.revision())
        assert set(receipt["changed_ids"]) == set(tail)
        del expected[-len(tail) :]
        poll_now(root, ui)
        assert ui.edit_id is None
        assert len(page_ids(ui, expected, final_page - 1)) == PAGE_SIZE

    return {
        "maximum_rows_per_page": PAGE_SIZE,
        "last_page_reached": final_page,
        "observations_after_tail_withdrawal": len(expected),
        "newest_first_insertion_order_verified": True,
        "external_correction_and_selection_verified": True,
        "off_page_draft_preserved_then_forgotten": True,
        "stale_forget_refused_and_reviewed_retry_verified": True,
        "review_by_id_and_last_page_clamp_verified": True,
    }


def measure_unlock(path):
    with desktop_session(path) as (root, app):
        ui, measured = unlock(root, app)
        return {
            "loaded_rows": len(ui.tree.get_children()),
            "unlock_through_idle_layout_ms": round(measured, 1),
            "desktop_module": getfile(Desktop),
        }


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args], text=True).strip()


def compare_unlock(path, count, tag, trials):
    commit = git("rev-parse", "--verify", f"{tag}^{{commit}}")
    with TemporaryDirectory() as reference:
        folder = Path(reference)
        archive = folder / "baseline.zip"
        git("archive", "--format=zip", f"--output={archive}", commit, "src/aitwin")
        with ZipFile(archive) as zipped:
            zipped.extractall(folder)
        sources = {"baseline": folder / "src", "current": REPO / "src"}
        raw = {kind: [] for kind in sources}
        for trial in range(trials):
            order = tuple(sources) if trial % 2 == 0 else tuple(reversed(sources))
            for kind in order:
                source = sources[kind]
                env = os.environ.copy()
                env["PYTHONPATH"] = os.pathsep.join(
                    filter(None, (str(source), env.get("PYTHONPATH")))
                )
                output = subprocess.check_output(
                    [sys.executable, __file__, "--measure-unlock", path], env=env
                )
                sample = json.loads(output)
                assert Path(sample["desktop_module"]).resolve() == source / "aitwin/desktop.py"
                assert sample["loaded_rows"] == (count if kind == "baseline" else PAGE_SIZE)
                raw[kind].append(sample["unlock_through_idle_layout_ms"])
    return {
        "baseline_commit": commit,
        "current_head": git("rev-parse", "HEAD"),
        "current_sources_modified": bool(git("status", "--porcelain", "--", "src/aitwin")),
        "runtime": {
            "os": platform.system(),
            "python": platform.python_version(),
            "tk": tk.TkVersion,
        },
        "timing_scope": "Unlock through Tk idle layout in a withdrawn desktop window",
        "trials_per_version": trials,
        "loaded_rows": {"baseline": count, "current": PAGE_SIZE},
        "unlock_through_idle_layout_ms": {
            kind: {"trials": values, "median": round(median(values), 1)}
            for kind, values in raw.items()
        },
    }


def run(count, *, timing=False, baseline=None, trials=3):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "participant.vault"
        expected = populate(path, count)
        comparison = compare_unlock(path, count, baseline, trials) if baseline else None
        with desktop_session(path) as (root, app):
            ui, unlock_ms = unlock(root, app)
            results = rehearse(root, ui, path, expected)
    report = {"data": "synthetic", "initial_observations": count, **results}
    if timing:
        report["unlock_through_idle_layout_ms"] = round(unlock_ms, 1)
    if comparison:
        report["paired_unlock_comparison"] = comparison
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--records", type=int, default=8193, help="initial number of observations"
    )
    parser.add_argument(
        "--timing", action="store_true", help="include elapsed unlock and layout time"
    )
    parser.add_argument("--baseline", help="compare against a pre-paging Git tag such as v0.9.0")
    parser.add_argument("--trials", type=int, default=3, help="fresh processes per version")
    parser.add_argument("--measure-unlock", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure_unlock is not None:
        print(json.dumps(measure_unlock(args.measure_unlock)))
    elif args.records <= 2 * PAGE_SIZE:
        parser.error("--records must exceed 200 to exercise navigation and a partial withdrawal")
    elif args.trials < 1:
        parser.error("--trials must be positive")
    else:
        print(
            json.dumps(
                run(args.records, timing=args.timing, baseline=args.baseline, trials=args.trials),
                indent=2,
            )
        )
