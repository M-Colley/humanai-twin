"""Exercise the desktop against a pinned Gen 2 recording through the real SDK."""

import gc
import os
import time
from shutil import copyfile

import pytest


def _wait(root, predicate, message):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail(message())


def test_desktop_native_gen2_recording_round_trip(tmp_path, monkeypatch):
    fixture = os.environ.get("AITWIN_ARIA_CALLBACK_VRS")
    if not fixture:
        pytest.skip("Set AITWIN_ARIA_CALLBACK_VRS to the pinned Gen 2 callback recording.")
    import tkinter as tk

    from aitwin import desktop
    from aitwin.field_setup_ui import REPLAY

    root = tk.Tk()
    root.withdraw()
    app = desktop.Desktop(root, tmp_path / "owner.vault")
    monkeypatch.setattr(desktop.simpledialog, "askstring", lambda *_a, **_kw: "owner")
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *_a, **_kw: True)
    monkeypatch.setattr(desktop.messagebox, "showerror", lambda _, text, **_kw: pytest.fail(text))
    app.password.set("owner")
    app.unlock(True)

    def capture(recording):
        ui = app.session
        before = ui.vault.records()
        pane = ui.field_session
        ui.tabs.select(pane)
        setup = pane.setup
        setup.source.set(REPLAY)
        setup.recording.set(str(recording))
        setup.replay_origin.set("2026-01-01T12:00:00Z")
        setup.replay_rate.set("16000")
        setup.replay_channel.set("7")
        setup.duration.set("1")
        setup.interval.set("1")
        setup.clip.set("0.15")
        setup.audio_memory.set(True)
        setup.prepare_button.invoke()

        def problem():
            return setup.message.get() or ui.status.get()

        _wait(root, lambda: setup.start_button.instate(["!disabled"]), problem)
        assert ui.vault.records() == before
        setup.start_button.invoke()
        return pane

    try:
        pane = capture(fixture)
        review = pane.review
        _wait(root, lambda: review.save_button.instate(["!disabled"]), pane.setup.message.get)
        assert "audio_memory" in review.features.get("1.0", "end")
        assert not any(flag.get() for flag in review.permissions.values())
        assert not app.session.vault.records()
        review.description.delete("1.0", "end")
        review.description.insert("1.0", "Bracken stream on a winter walk")
        review.permissions["recall"].set(True)
        review.save_button.invoke()
        _wait(root, lambda: pane.job is None, pane.setup.message.get)
        app.lock()
        app.password.set("owner")
        app.unlock(False)
        ui = app.session
        (saved,) = ui.vault.records()
        assert saved["uses"] == ["recall"]
        assert saved["features"]["audio_status"] == "complete"
        uid = saved["id"]
        assert ui.vault.replay_span_with_revision(uid)[1][1] == 149953872

        pane = capture(fixture)
        review = pane.review
        _wait(root, lambda: review.save_button.instate(["!disabled"]), pane.setup.message.get)
        review.permissions["create"].set(True)
        review.save_button.invoke()
        _wait(root, lambda: pane.job is None, pane.setup.message.get)
        assert "Earlier approval retained" in pane.setup.message.get()
        assert ui.vault.records() == [saved]

        ui.tabs.select(ui.library)
        ui.tree.selection_set(uid)
        ui.forget_and_block_button.invoke()
        assert not ui.vault.records()

        renamed = tmp_path / "renamed.vrs"
        copyfile(fixture, renamed)
        pane = capture(renamed)
        _wait(root, lambda: pane.job is None, pane.setup.message.get)
        assert "Protected replay samples skipped 1" in pane.setup.message.get()
        assert pane.review.save_button.instate(["disabled"])
        assert not ui.vault.records()
    finally:
        app.close()
        gc.collect()
