"""Owner review, private cue checking and source invalidation for reminders."""

import wave

import numpy as np
import pytest
from PIL import Image

from aitwin.capture import encode_audio, observation
from aitwin.vault import Vault, VaultError
from aitwin.visual_memory import encode_visual

tk = pytest.importorskip("tkinter")
desktop = pytest.importorskip("aitwin.desktop")


@pytest.fixture
def owner(tmp_path, display, monkeypatch):
    def unexpected_error(_title, body, **_kwargs):
        pytest.fail(body)

    monkeypatch.setattr(desktop.messagebox, "showerror", unexpected_error)
    path = tmp_path / "private.db"
    with Vault.create(path, "owner") as vault:
        with Image.new("RGB", (24, 24), "navy") as sample:
            sample.save(tmp_path / "owner-image.png")
            image = encode_visual(sample)
        audio = tmp_path / "owner-sound.wav"
        samples = np.rint(10000 * np.sin(2 * np.pi * 400 * np.arange(8000) / 16000))
        with wave.open(str(audio), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(samples.astype("<i2").tobytes())
        features = encode_audio(audio, audio_memory=True)["features"]
        features["visual_memory"] = image
        target = vault.add(
            observation("Corner of the library", uses=["recall"], features=features)
        )
        vault.add_many(observation(f"Note {i}") for i in range(desktop.LIBRARY_PAGE_SIZE))
        with Image.new("RGB", (24, 24), "gold") as other:
            exception = vault.add(
                observation(
                    "Station entrance",
                    uses=["recall"],
                    features={"visual_memory": encode_visual(other)},
                )
            )
        private = vault.add(observation("Private detail", uses=["create"], features=features))
    window = tk.Toplevel(display)
    window.withdraw()
    app = desktop.Desktop(window, path)
    app.password.set("owner")
    app.unlock(False)
    try:
        yield app, target, exception, private
    finally:
        app.close()


def draft(owner):
    app, target, _, _ = owner
    ui = app.session
    ui.older_page_button.invoke()
    ui.tree.selection_set(target)
    panel = ui.reminders
    ui.tabs.select(ui.library)
    ui.library_views.select(panel)
    panel.target_button.invoke()
    panel.message.set("Return the red book")
    panel.expiry.set("2099-04-30T13:30:00Z")
    return panel


def test_reminder_across_pages_review_test_and_finish(owner, tmp_path, monkeypatch):
    app, target, exception, private = owner
    ui = app.session
    panel = draft(owner)
    ui.newer_page_button.invoke()
    ui.tree.selection_set(private)
    with pytest.raises(ValueError, match="recall"):
        panel.add_source(False)
    assert private not in panel.examples.get_children()
    ui.tree.selection_set(exception)
    panel.avoid_button.invoke()
    assert panel.examples.get_children() == (target, exception)
    assert panel.save_button.instate(["disabled"])
    panel.preview_button.invoke()
    text = panel.review.get("1.0", "end")
    assert "Corner of the library" in text and "Station entrance" in text
    assert "Return the red book" in text and "Private detail" not in text
    assert panel.save_button.instate(["!disabled"])
    panel.save_button.invoke()
    (uid,) = panel.saved.get_children()
    assert ui.tree.set(uid, "kind") == "Reminder"
    assert "red book" not in str(ui.tree.item(uid))
    assert "red book" not in ui.status.get()
    ui.tree.selection_set(uid)
    ui.review()
    assert ui.library_views.select() == str(panel)
    assert ui.preference_detail is None and panel.saved.selection() == (uid,)
    assert "Return the red book" in panel.details.get("1.0", "end")
    revision = ui.vault.revision()
    monkeypatch.setattr(
        desktop.filedialog, "askopenfilename", lambda **_: str(tmp_path / "owner-image.png")
    )
    panel.cue_picker.choose("image")
    panel.check_button.invoke()
    assert ui.vault.revision() == revision and panel.saved.get_children() == (uid,)
    text = panel.details.get("1.0", "end")
    assert "Return the red book" in text and target in text and "owner-image" not in text
    panel.cue_picker.clear()
    assert not panel.saved.get_children() and not panel.details.get("1.0", "end-1c")
    panel.show_saved(uid)
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **kw: False)
    panel.finish_button.invoke()
    assert ui.vault.get(uid)
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **kw: True)
    panel.finish_button.invoke()
    assert not panel.saved.get_children() and not ui.tree.exists(uid)
    assert ui.vault.get(target) and ui.vault.get(exception)


def test_preview_binds_mode_expiry_message_and_examples(owner):
    panel = draft(owner)
    for variable, value in [
        (panel.mode, "audio"),
        (panel.expiry, ""),
        (panel.message, "Call the office"),
    ]:
        panel.preview_button.invoke()
        assert panel.save_button.instate(["!disabled"])
        variable.set(value)
        assert panel.save_button.instate(["disabled"])
        assert not panel.review.get("1.0", "end-1c")
    panel.preview_button.invoke()
    panel.examples.selection_set(owner[1])
    panel.remove_button.invoke()
    assert not panel.examples.get_children()
    assert panel.save_button.instate(["disabled"])


def test_paired_cue_checked_privately_and_cleared_on_lock(owner, tmp_path, monkeypatch):
    app, *_ = owner
    panel = draft(owner)
    panel.mode.set("paired")
    panel.preview_button.invoke()
    panel.save_button.invoke()
    (uid,) = panel.saved.get_children()
    files = iter([tmp_path / "owner-image.png", tmp_path / "owner-sound.wav"])
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_: str(next(files)))
    panel.cue_picker.choose("image")
    panel.check_button.invoke()
    assert not panel.saved.get_children()
    panel.cue_picker.choose("audio")
    panel.check_button.invoke()
    assert panel.saved.get_children() == (uid,)
    app.lock()
    assert panel.cue_picker.cue is None
    assert panel.message.get() == panel.expiry.get() == ""
    assert panel.preview_data is None and panel.revision is None
    assert not panel.winfo_exists()


def test_correction_between_review_and_save_clears_every_source(owner, tmp_path):
    app, target, *_ = owner
    panel = draft(owner)
    panel.preview_button.invoke()
    with Vault.open(tmp_path / "private.db", "owner") as second:
        second.replace(target, observation("Revised", uses=[]))
    with pytest.raises(VaultError):
        panel.save()
    assert not panel.examples.get_children()
    assert panel.preview_data is None and not panel.review.get("1.0", "end-1c")
    assert not panel.message.get()
    assert not any(r.get("event") == "intention" for r in app.session.vault.records())


def test_reviewed_selection_cannot_change_under_owner(owner, tmp_path):
    app, target, *_ = owner
    panel = draft(owner)
    panel.examples.selection_set(target)
    panel.remove_button.invoke()
    with Vault.open(tmp_path / "private.db", "owner") as second:
        second.replace(target, observation("Changed source", uses=["recall"]))
    with pytest.raises(VaultError):
        panel.add_source(False)
    assert not panel.examples.get_children()


def test_source_withdrawal_clears_private_list_during_confirmation(owner, tmp_path, monkeypatch):
    app, target, *_ = owner
    panel = draft(owner)
    panel.preview_button.invoke()
    panel.save_button.invoke()
    (uid,) = panel.saved.get_children()

    def withdraw(*args, **kwargs):
        with Vault.open(tmp_path / "private.db", "owner") as second:
            second.forget(target)
        app.session.refresh()
        return True

    monkeypatch.setattr(desktop.messagebox, "askyesno", withdraw)
    panel.finish_button.invoke()
    assert not app.session.tree.exists(uid)
    assert not panel.saved.get_children()
    assert not panel.details.get("1.0", "end-1c")
    assert panel.finish_button.instate(["disabled"])


def test_minimum_window_keeps_actions_visible(owner):
    app, *_ = owner
    window = app.root
    window.geometry("700x550")
    window.deiconify()
    panel = draft(owner)
    for action in (
        panel.save_button,
        panel.avoid_button,
        panel.show_button,
        panel.finish_button,
        panel.check_button,
    ):
        if action is panel.finish_button:
            panel.show_saved()
        window.update()
        assert action.winfo_ismapped()
        assert (
            action.winfo_rootx() + action.winfo_width()
            <= window.winfo_rootx() + window.winfo_width()
        )
        assert (
            action.winfo_rooty() + action.winfo_height()
            <= window.winfo_rooty() + window.winfo_height()
        )


def test_edit_match_adds_competing_cue_and_replaces_same_reminder(owner, tmp_path, monkeypatch):
    app, target, exception, _ = owner
    ui = app.session
    ui.vault.replace(
        exception,
        observation(
            "A similar entrance", uses=["recall"], features=ui.vault.get(target)["features"]
        ),
    )
    ui.refresh()
    panel = draft(owner)
    panel.preview_button.invoke()
    panel.save_button.invoke()
    (uid,) = panel.saved.get_children()
    monkeypatch.setattr(
        desktop.filedialog, "askopenfilename", lambda **_: str(tmp_path / "owner-image.png")
    )
    panel.cue_picker.choose("image")
    panel.check_button.invoke()
    assert panel.saved.selection() == (uid,)
    panel.edit_button.invoke()
    assert panel.edit_id == uid and panel.examples.get_children() == (target,)
    assert panel.message.get() == "Return the red book" and panel.mode.get() == "image"
    assert panel.cue_picker.cue is None and not panel.saved.get_children()
    assert panel.save_button.instate(["disabled"])
    ui.newer_page_button.invoke()
    ui.tree.selection_set(exception)
    panel.avoid_button.invoke()
    panel.preview_button.invoke()
    assert panel.preview_data["suppressed_targets"] == [target]
    assert "blocked" in panel.review.get("1.0", "end").lower()
    panel.message.set("Return the blue book")
    assert panel.save_button.instate(["disabled"])
    panel.preview_button.invoke()
    panel.save_button.invoke()
    assert panel.saved.get_children() == (uid,)
    assert app.session.vault.get(uid)["text"] == "Return the blue book"
    panel.cue_picker.choose("image")
    panel.check_button.invoke()
    assert not panel.saved.get_children()
    assert "No reminders" in panel.details.get("1.0", "end")


def test_cancel_edit_keeps_original_and_concurrent_change_invalidates_edit(owner, tmp_path):
    app, _, _, _ = owner
    panel = draft(owner)
    panel.preview_button.invoke()
    panel.save_button.invoke()
    (uid,) = panel.saved.get_children()
    revision = app.session.vault.revision()
    panel.edit_button.invoke()
    panel.message.set("Changed text")
    panel.cancel_button.invoke()
    assert panel.edit_id is None and not panel.message.get()
    assert app.session.vault.revision() == revision
    panel.show_saved(uid)
    panel.edit_button.invoke()
    assert panel.message.get() == "Return the red book"
    panel.message.set("Deleted elsewhere")
    panel.preview_button.invoke()
    with Vault.open(tmp_path / "private.db", "owner") as other:
        other.forget(uid)
    with pytest.raises(VaultError):
        panel.save()
    assert panel.edit_id is None and panel.preview_data is None
    assert not panel.message.get() and not panel.examples.get_children()


def test_lock_during_overwrite_prompt_blocks_edit(owner, monkeypatch):
    app, *_ = owner
    panel = draft(owner)
    panel.preview_button.invoke()
    panel.save_button.invoke()
    panel.compose()
    panel.message.set("Unsaved")
    panel.show_saved()

    def lock(*args, **kwargs):
        app.lock()
        return True

    monkeypatch.setattr(desktop.messagebox, "askyesno", lock)
    panel.edit_button.invoke()
    assert app.session is None and panel.edit_id is None and not panel.message.get()
