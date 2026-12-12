import argparse
import gc
import io
import os
import wave
from datetime import datetime
from shutil import copyfile

import numpy as np
import pytest
from PIL import Image

tk = pytest.importorskip("tkinter")

desktop = pytest.importorskip("aitwin.desktop")


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A Tk display is required for the desktop checks: {exc}")
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def participant(tmp_path, monkeypatch, display):
    root = tk.Toplevel(display)
    root.withdraw()

    def unexpected_device(*_args):
        pytest.fail("A sensor was activated before the participant selected it.")

    monkeypatch.setattr(desktop.capture, "camera_frame", unexpected_device)
    monkeypatch.setattr(desktop.capture, "microphone_clip", unexpected_device)
    monkeypatch.setattr(desktop.simpledialog, "askstring", lambda *a, **kw: "owner")
    app = desktop.Desktop(root, tmp_path / "participant.db")
    app.password.set("owner")
    app.unlock(True)
    root.update_idletasks()
    try:
        yield app
    finally:
        app.close()
        gc.collect()


def test_concurrent_edit_requires_review_before_saving_scene(participant, tmp_path, monkeypatch):
    ui = participant.session
    row = desktop.capture.observation("Pine forest", tags=["pine"], uses=["create"])
    uid = ui.vault.add(row)
    ui.load_draft(ui.vault.get(uid))
    ui.query.set("forest")
    ui.run_query(True)
    with desktop.Vault.open(tmp_path / "participant.db", "owner") as second:
        second.replace(uid, {**row, "description": "Birch forest", "tags": ["birch"]})
    out = tmp_path / "updated.png"
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **kw: str(out))
    ui.export()
    assert not out.exists()
    assert "tree = birch" in ui.results.get("1.0", "end")
    with pytest.raises(ValueError, match="Reload"):
        ui.save()
    ui.export()
    assert out.is_file()


def test_knowledge_cutoff_covers_both_desktop_query_views(participant, monkeypatch):
    from aitwin import vault as store

    ui = participant.session
    clock = datetime.fromisoformat("2026-03-01T10:00:00Z")
    monkeypatch.setattr(store, "_knowledge_now", lambda: clock)
    early = ui.vault.add(
        desktop.capture.observation(
            "Birch stream with reeds", occurred_at=clock.isoformat(), uses=["recall"]
        )
    )
    clock = datetime.fromisoformat("2026-03-03T10:00:00Z")
    late = ui.vault.add(
        desktop.capture.observation(
            "Birch stream with a bridge", occurred_at="2026-02-16T10:00:00Z", uses=["recall"]
        )
    )
    ui.refresh()
    ui.query.set("birch stream")
    ui.run_query(False)
    assert late in ui.results.get("1.0", "end")

    monkeypatch.setattr(
        desktop.simpledialog, "askstring", lambda *a, **kw: "2026-03-02T11:00:00+01:00"
    )
    ui.choose_knowledge_cutoff()
    assert ui.known_before == "2026-03-02T10:00:00+00:00"
    assert not ui.results.get("1.0", "end-1c")
    ui.run_query(False)
    results = ui.results.get("1.0", "end")
    assert early in results and late not in results

    panel = ui.activity
    panel.context.set("walking along a stream")
    panel.query.set("birch stream")
    panel.run()
    assert panel.brief["evidence_ids"] == [early]
    assert panel.brief["known_before"] == ui.known_before
    assert panel.reset_choices_button.instate(["disabled"])
    with pytest.raises(ValueError, match="current evidence"):
        panel.request_preference_reset()
    panel.base_models()
    assert panel.known_before == ui.known_before

    monkeypatch.setattr(desktop.simpledialog, "askstring", lambda *a, **kw: "")
    ui.choose_knowledge_cutoff()
    panel.run()
    assert {early, late} == set(panel.brief["evidence_ids"])
    assert panel.reset_choices_button.instate(["!disabled"])


def test_changing_knowledge_cutoff_inside_save_dialog_requires_a_new_brief(
    participant, tmp_path, monkeypatch
):
    from aitwin import vault as store

    ui = participant.session
    monkeypatch.setattr(
        store, "_knowledge_now", lambda: datetime.fromisoformat("2026-03-01T10:00:00Z")
    )
    ui.vault.add(
        desktop.capture.observation(
            "Woodland stream through pine trees", tags=["pine"], uses=["create"]
        )
    )
    ui.query.set("woodland stream")
    ui.run_query(True)
    path = tmp_path / "out.png"
    monkeypatch.setattr(
        desktop.simpledialog, "askstring", lambda *a, **kw: "2026-03-02T10:00:00Z"
    )

    def save_path(**kwargs):
        ui.choose_knowledge_cutoff()
        return str(path)

    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", save_path)
    ui.export()
    assert not path.exists() and ui.export_button.instate(["disabled"])
    assert "knowledge cutoff changed" in ui.status.get()
    ui.run_query(True)
    ui.export()
    assert path.is_file()


def test_workspace_media_cue_recall_and_stale_export(participant, tmp_path, monkeypatch):
    ui = participant.session
    choices = []
    for color in ("darkgreen", "gold"):
        source = tmp_path / f"private-cue-{color}.png"
        Image.new("RGB", (28, 28), color).save(source)
        record = desktop.capture.encode_image(source, visual_memory=True)
        record.update(description="Forest stream with a stone bank", uses=["recall", "create"])
        choices.append((source, ui.vault.add(record)))
    cue_path = choices[1][0]
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_: str(cue_path))
    ui.cue_picker.choose("image")
    cue_path.rename(tmp_path / "moved-cue.png")
    assert not ui.query.get()
    ui.run_query(False)
    visible = ui.results.get("1.0", "end")
    assert choices[1][1] in visible and choices[0][1] not in visible
    assert "Image similarity" in visible and "private-cue" not in visible

    ui.query.set("forest stream")
    ui.run_query(True)
    assert ui.displayed_brief["evidence_ids"] == [choices[1][1]]
    output = tmp_path / "approved.png"

    def change_cue(**kwargs):
        nonlocal cue_path
        cue_path = choices[0][0]
        ui.cue_picker.choose("image")
        return str(output)

    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", change_cue)
    ui.export()
    assert not output.exists() and ui.export_button.instate(["disabled"])
    ui.run_query(True)
    assert ui.displayed_brief["evidence_ids"] == [choices[0][1]]
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **_: str(output))
    ui.export()
    assert output.is_file()
    participant.lock()
    assert ui.cue_picker.cue is None


def test_library_applies_interval_protection_and_refreshes_other_views(participant):
    ui = participant.session
    source = "a" * 64
    memory = desktop.capture.observation(
        "Garden field note", occurred_at="2026-01-07T12:00:00Z", uses=["recall"]
    )
    protected, _ = ui.vault.add_once(memory, ingest_key="b" * 64, source_span=(source, 7, 10))
    survivor = ui.vault.add(
        desktop.capture.observation(
            "Later field note", occurred_at="2026-01-07T14:00:00Z", uses=["recall"]
        )
    )
    ui.refresh()
    ui.tabs.select(ui.library)
    ui.library_views.select(ui.withdrawal)
    panel = ui.withdrawal
    panel.since.set("2026-01-07T12:00:00Z")
    panel.before.set("2026-01-07T13:00:00Z")
    panel.action.set("Forget observations")
    panel.block_replay.set(True)
    panel.preview_button.invoke()
    assert panel.tree.get_children() == (protected,)
    assert panel.apply_button.instate(["!disabled"])
    panel.tree.selection_set(protected)
    panel.tree.event_generate("<<TreeviewSelect>>")
    panel.inspect_button.invoke()
    assert "Garden field note" in panel.details.get("1.0", "end")
    panel.apply_button.invoke()
    assert ui.tree.get_children() == (survivor,)
    assert ui.replay_blocks.tree.get_children() == (protected,)
    assert not panel.tree.get_children()
    assert "Garden field note" not in panel.details.get("1.0", "end")
    assert ui.vault.replay_block_ranges(source) == ((7, 10),)


def test_desktop_withdrawal_blocks_renamed_native_aria_recording(
    participant, tmp_path, monkeypatch
):
    from aitwin import aria

    fixture = os.environ.get("AITWIN_ARIA_CALIBRATION_VRS")
    if not fixture:
        pytest.skip("Set AITWIN_ARIA_CALIBRATION_VRS to the pinned calibration recording.")
    parser = argparse.ArgumentParser()
    aria.add_arguments(parser)

    def arguments(path, offset, duration):
        return parser.parse_args(
            [
                str(path),
                "--first-frame-at",
                "2026-01-01T12:00:00Z",
                "--offset-seconds",
                offset,
                "--interval-seconds",
                "0.2",
                "--audio-seconds",
                duration,
                "--max-frames",
                "1",
                "--use",
                "recall",
            ]
        )

    ui = participant.session
    monkeypatch.setattr("builtins.input", lambda _: "s")
    monkeypatch.setattr(desktop.messagebox, "showerror", lambda _, text, **_kw: pytest.fail(text))
    seed = aria.review_import(arguments(fixture, "0.1", "0.09"), ui.vault)
    (uid,) = seed["saved_ids"]
    ui.refresh()
    ui.tabs.select(ui.library)
    ui.library_views.select(ui.withdrawal)
    panel = ui.withdrawal
    panel.since.set("2026-01-01T12:00:00.180000Z")
    panel.before.set("2026-01-01T12:00:00.181000Z")
    panel.action.set("Forget observations")
    panel.block_replay.set(True)
    panel.preview_button.invoke()
    assert panel.tree.get_children() == (uid,)
    panel.tree.selection_set(uid)
    panel.update()
    panel.inspect_button.invoke()
    assert "100,000,625 through 189,994,138" in panel.details.get("1.0", "end")
    panel.apply_button.invoke()
    assert not ui.vault.records()

    renamed = tmp_path / "renamed-calibration.vrs"
    copyfile(fixture, renamed)
    participant.lock()
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Blocked clip reached review"))
    with desktop.Vault.open(tmp_path / "participant.db", "owner") as reopened:
        replayed = aria.review_import(arguments(renamed, "0.145", "0.06"), reopened)
        assert replayed["replay_blocked"] == 1
        assert not replayed["saved_ids"] and not reopened.records()


def test_library_forgets_one_selected_range_and_requires_fresh_selection(
    participant, tmp_path, monkeypatch
):
    ui = participant.session
    recording = "c" * 64
    original, _ = ui.vault.add_once(
        desktop.capture.observation("An approved range"),
        ingest_key="d" * 64,
        source_span=(recording, 12, 16),
    )
    ui.refresh()
    ui.tree.selection_set(original)
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **kw: False)
    ui.forget_and_block_button.invoke()
    assert ui.vault.get(original)["description"] == "An approved range"

    def confirm_after_edit(*_args, **_kwargs):
        with desktop.Vault.open(tmp_path / "participant.db", "owner") as other:
            record = other.get(original)
            record.pop("id")
            other.replace(original, {**record, "description": "Current approved range"})
        return True

    monkeypatch.setattr(desktop.messagebox, "askyesno", confirm_after_edit)
    with pytest.raises(desktop.VaultError, match="vault changed"):
        ui.forget_and_block()
    assert ui.vault.get(original)["description"] == "Current approved range"
    assert ui.vault.replay_block_ranges(recording) == ()
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **kw: True)
    ui.forget_and_block_button.invoke()
    assert not ui.tree.exists(original)
    assert ui.vault.replay_block_ranges(recording) == ((12, 16),)


def test_copy_under_new_passphrase_preserves_active_vault_and_unsaved_draft(
    participant, tmp_path, monkeypatch
):
    ui = participant.session
    source = tmp_path / "participant.db"
    destination = tmp_path / "portable.db"
    saved = desktop.capture.observation("Saved memory", uses=["recall"])
    uid = ui.vault.add(saved)
    ui.load_draft(desktop.capture.observation("Draft being edited"))
    ui.description.insert("end", " here")
    draft = ui._form()
    dialogs = []
    errors = []
    monkeypatch.setattr(
        desktop.messagebox, "showerror", lambda title, message, **kw: errors.append(message)
    )

    def invoke(path, answers):
        def choose_path(**options):
            assert options["confirmoverwrite"] is False and options["parent"] is ui
            return path

        def ask(_title, label, **options):
            assert options["show"] == "*" and options["parent"] is ui
            dialogs.append(label)
            return answers.pop(0)

        monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", choose_path)
        monkeypatch.setattr(desktop.simpledialog, "askstring", ask)
        ui.copy_button.invoke()
        assert not answers
        assert ui is participant.session and ui._form() == draft
        assert not participant.password.get() and ui.vault.get(uid) == {**saved, "id": uid}

    invoke("", [])
    assert not dialogs
    for answers in ([None], ["new secret", None], [""], ["left", "right"]):
        invoke(str(destination), answers)
        assert not destination.exists()
    assert errors == [
        "Enter a nonempty passphrase for the vault copy.",
        "The passphrases must match.",
    ]
    errors.clear()
    invoke(str(source), [])
    assert errors == ["Choose an unused filename for the vault copy."]
    errors.clear()
    invoke(str(destination), ["new secret", "new secret"])
    assert not errors and str(destination) in ui.status.get()
    assert "new secret" not in ui.status.get()
    with (
        desktop.Vault.open(destination, "new secret") as copy,
        desktop.Vault.open(source, "owner") as original,
    ):
        assert copy.records() == original.records() == [{**saved, "id": uid}]
    for path, wrong in [(source, "new secret"), (destination, "owner")]:
        with pytest.raises(ValueError, match="authentication"):
            desktop.Vault.open(path, wrong)


def _poll_now(ui):
    ui.after_cancel(ui.poll)
    ui.poll = ui.after(0, ui._check_library)
    ui.update()


def test_activity_rebuilds_on_query_after_external_withdrawal(participant, tmp_path):
    ui = participant.session
    activity = ui.activity
    row = desktop.capture.observation("Forest stream by a footbridge", uses=["recall"])
    uid = ui.vault.add(row)
    ui.refresh()
    activity.query.set("forest stream")
    activity.context.set("walk planning")
    activity.run()
    assert activity.brief["evidence_ids"] == [uid]

    with desktop.Vault.open(tmp_path / "participant.db", "owner") as other:
        other.withdraw([uid], revision=other.revision(), use="recall")
    _poll_now(ui)
    assert activity.brief is None and activity.live.snapshot is None
    activity.run()
    assert activity.brief["evidence_ids"] == []


def test_desktop_can_keep_and_remove_only_the_sound_summary(participant, tmp_path, monkeypatch):
    ui = participant.session
    audio = tmp_path / "synthetic.wav"
    rate = 16000
    waveform = (2000 * np.sin(2 * np.pi * 250 * np.arange(rate // 4) / rate)).astype("<i2")
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", ""))
        stream.writeframes(waveform.tobytes())
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **_: str(audio))
    ui.audio_capture.set(True)
    ui.preview("audio")
    assert "audio_memory" in ui.base["features"]
    assert not ui.remove_audio_button.instate(["disabled"])
    assert "160 to 320 Hz 100%" in ui.audio_details.cget("text")
    ui.permissions["recall"].set(True)
    ui.save()
    uid = ui.edit_id
    before = ui.vault.get(uid)
    ui.remove_audio_button.invoke()
    assert ui.remove_audio_button.instate(["disabled"])
    assert ui.audio_details.cget("text") == ""
    assert "audio_memory" in ui.vault.get(uid)["features"]
    ui.save()
    after = ui.vault.get(uid)
    assert after["uses"] == ["recall"]
    assert after["features"] == {
        k: v for k, v in before["features"].items() if k != "audio_memory"
    }


def test_forget_confirms_one_displayed_revision(participant, tmp_path, monkeypatch):
    ui = participant.session
    uid = ui.vault.add(desktop.capture.observation("Old description"))
    ui.refresh()
    ui.tree.selection_set(uid)

    def confirm_after_external_edit(*args, **kwargs):
        with desktop.Vault.open(tmp_path / "participant.db", "owner") as other:
            other.replace(uid, desktop.capture.observation("Corrected description"))
        return True

    monkeypatch.setattr(desktop.messagebox, "askyesno", confirm_after_external_edit)
    with pytest.raises(ValueError, match="Review the current record"):
        ui.forget()
    assert ui.vault.get(uid)["description"] == "Corrected description"
    assert ui.tree.selection() == (uid,)
    assert ui.tree.set(uid, "description") == "Corrected description"


@pytest.mark.parametrize("entry", ["just_saved", "review_legacy"])
def test_poll_clears_open_editor_after_remote_forget(participant, tmp_path, entry):
    ui = participant.session
    record = desktop.capture.observation(
        "synthetic footbridge",
        tags=["bridge"],
        reaction="positive",
        uses=["recall", "create"],
        features={"material": "blue glass"},
    )
    if entry == "just_saved":
        ui.load_draft(record)
        for flag in ui.permissions.values():
            flag.set(True)
        ui.save()
        uid = ui.edit_id
    else:
        record.pop("schema_version")
        uid = ui.vault.add(record)
        ui.refresh()
        ui.tree.selection_set(uid)
        ui.review()
    ui.description.insert("end", " with an unsaved change")
    with desktop.Vault.open(tmp_path / "participant.db", "owner") as other:
        assert other.forget(uid)
    _poll_now(ui)
    assert not ui.tree.exists(uid)
    assert ui.edit_id is None and ui.original is None and ui.base == {}
    assert ui._form() == ui.baseline == ("", "", "unspecified", (), "{}")
    assert ui.features.get("1.0", "end-1c") == "{}"
    assert uid not in ui.heading.get() and ui.save_button.cget("text") == "Save experience"


def test_poll_preserves_independent_draft_and_existing_edit_conflict(participant, tmp_path):
    ui = participant.session
    row = desktop.capture.observation("retained original")
    uid = ui.vault.add(row)
    discarded = ui.vault.add(desktop.capture.observation("elsewhere"))
    ui.load_draft(desktop.capture.observation("new unsaved draft", features={"color": "blue"}))
    ui.permissions["create"].set(True)
    draft = ui._form()
    with desktop.Vault.open(tmp_path / "participant.db", "owner") as other:
        assert other.forget(discarded)
        _poll_now(ui)
        assert ui.edit_id is None and ui._form() == draft
        ui.load_draft(ui.vault.get(uid))
        ui.description.insert("end", " with my edit")
        other.replace(uid, {**row, "description": "concurrent edit"})
    _poll_now(ui)
    assert (
        ui.edit_id == uid
        and ui.description.get("1.0", "end-1c") == "retained original with my edit"
    )
    with pytest.raises(ValueError, match="Reload"):
        ui.save()


def test_participant_capture_recall_export_revoke_lock(participant, tmp_path, monkeypatch):
    app = participant
    ui = app.session
    assert not app.password.get()
    assert not ui.vault.records()
    ui.preview("note")
    ui.description.insert("1.0", "I saw a birch forest in snow.")
    ui.tag_text.insert("1.0", "birch\nsnow")
    ui.reaction.set("positive")
    assert not any(flag.get() for flag in ui.permissions.values())
    for flag in ui.permissions.values():
        flag.set(True)
    ui.save_button.invoke()
    uid = ui.edit_id
    assert ui.vault.get(uid)["tags"] == ["birch", "snow"]
    ui.query.set("forest")
    ui.run_query(False)
    assert uid in ui.results.get("1.0", "end")
    ui.run_query(True)
    assert f"tree = birch [{uid}]" in ui.results.get("1.0", "end")
    assert not ui.export_button.instate(["disabled"])
    image = tmp_path / "scene.png"
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **kw: str(image))
    ui.export_button.invoke()
    with Image.open(image) as rendered:
        assert rendered.format == "PNG"
    ui.tree.selection_set(uid)
    ui.review()
    ui.permissions["create"].set(False)
    ui.save_button.invoke()
    assert ui.results.get("1.0", "end-1c") == ""
    assert ui.export_button.instate(["disabled"])
    ui.run_query(True)
    assert uid not in ui.results.get("1.0", "end")
    ui.run_query(False)
    assert uid in ui.results.get("1.0", "end")
    ui.tree.selection_set(uid)
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **kw: False)
    ui.forget()
    assert ui.vault.get(uid)
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **kw: True)
    ui.forget()
    assert not ui.vault.records()
    ui.description.insert("1.0", "draft private text")
    app.lock()
    assert app.session is None and app.gate.winfo_exists()
    assert not ui.winfo_exists()
    assert not ui.query.get() and not ui.base and not ui.baseline[0]
    app.password.set("owner")
    app.unlock(False)
    assert not app.session.vault.records()
    assert app.session.description.get("1.0", "end-1c") == ""


def test_device_previews_use_bounded_synthetic_media(participant, monkeypatch):
    ui = participant.session
    calls = []
    image = io.BytesIO()
    Image.new("RGB", (4, 4), "#334422").save(image, format="PNG")
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 16000)

    def camera():
        calls.append("frame")
        return image.getvalue()

    def microphone(seconds):
        calls.append(seconds)
        return audio.getvalue()

    monkeypatch.setattr(desktop.capture, "camera_frame", camera)
    monkeypatch.setattr(desktop.capture, "microphone_clip", microphone)
    ui.preview("camera")
    assert calls == ["frame"]
    assert ui.base["features"]["palette"] == ["#334422"]
    assert not ui.vault.records()
    ui.clear_features()
    ui.save()
    record = ui.vault.get(ui.edit_id)
    assert record["features"] == {} and record["uses"] == []
    ui.preview("microphone")
    assert calls == ["frame", 5]
    assert ui.base["features"]["duration_seconds"] == 1
    assert len(ui.vault.records()) == 1
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **kw: True)
    ui.discard()
    assert ui.description.get("1.0", "end-1c") == ""
    assert len(ui.vault.records()) == 1


def test_library_removes_wearer_gaze_appearance_without_clearing_other_evidence(participant):
    from aitwin.visual_memory import GAZE_VISUAL_MEMORY, encode_visual

    ui = participant.session
    full = encode_visual(Image.new("RGB", (8, 8), "green"))
    gaze = encode_visual(Image.new("RGB", (8, 8), "blue"))
    identifier = ui.vault.add(
        desktop.capture.observation(
            "Forest clearing",
            uses=["recall"],
            features={"visual_memory": full, GAZE_VISUAL_MEMORY: gaze},
        )
    )
    ui._review_record(identifier)
    assert "blue" in ui.audio_details.cget("text").lower()
    assert GAZE_VISUAL_MEMORY not in ui.features.get("1.0", "end")
    ui.remove_gaze_button.invoke()
    assert not ui.audio_details.cget("text")
    assert ui.vault.get(identifier)["features"][GAZE_VISUAL_MEMORY] == gaze
    ui.save()
    assert ui.vault.get(identifier)["features"] == {"visual_memory": full}
    assert ui.vault.get(identifier)["uses"] == ["recall"]


def test_file_preview_model_selection_and_cancel(participant, tmp_path, monkeypatch):
    ui = participant.session
    image = tmp_path / "local.png"
    Image.new("RGB", (8, 8), "green").save(image)
    monkeypatch.setattr(desktop.filedialog, "askdirectory", lambda **kw: str(tmp_path))
    ui.choose_model("image")
    assert ui.models["image"] == str(tmp_path)
    ui.clear_models()
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **kw: str(image))
    ui.preview("image")
    assert ui.base["modality"] == "image"
    assert ui.base["features"]["palette"] == ["#008000"]
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **kw: False)
    ui.preview("note")
    assert ui.base["modality"] == "image"
    assert not ui.vault.records()


def test_activity_choice_and_lock_clear_personal_controls(participant):
    ui = participant.session
    a, b = [
        ui.vault.add(desktop.capture.observation(f"river {word}", uses=["recall"]))
        for word in ("stone", "reed")
    ]
    panel = ui.activity
    panel.query.set("river")
    panel.context.set("planning my walk")
    panel.run()
    assert {s["source"]["id"] for s in panel.brief["alternatives"]} == {a, b}
    winner = panel.brief["alternatives"][1]["source"]["id"]
    panel.choose(1)
    assert panel.brief["evidence_ids"][0] == winner
    assert len(ui.tree.get_children()) == 3
    panel.context.set("another activity")
    assert panel.brief is None
    panel.run()
    assert all(not r["feedback"] for r in panel.brief["ranking"])
    participant.lock()
    assert not panel.query.get() and not panel.context.get() and panel.live.snapshot is None


def test_activity_recovers_a_distinct_encounter_from_nearby_repeats(participant):
    ui = participant.session
    for second in range(10):
        ui.vault.add(
            desktop.capture.observation(
                "Bridge",
                occurred_at=f"2026-01-01T10:00:{second:02}+00:00",
                uses=["recall"],
            )
        )
    later = ui.vault.add(
        desktop.capture.observation(
            "Bridge with a brass mile marker",
            occurred_at="2026-01-02T10:00:00+00:00",
            uses=["recall"],
        )
    )
    panel = ui.activity
    panel.query.set("bridge")
    panel.context.set("remembering walks")
    panel.run()
    assert later not in panel.brief["evidence_ids"]
    panel.group_repeats.set(True)
    assert panel.brief is None
    panel.run()
    assert later in panel.brief["evidence_ids"]
    assert "Grouped 9 nearby repeat matches" in panel.output.get("1.0", "end")
    panel.group_repeats.set(False)
    panel.run()
    assert later not in panel.brief["evidence_ids"]


def test_activity_shows_a_gap_range_or_unavailable_time_for_nearby_recall(participant):
    ui = participant.session
    cases = [
        ("Oak observed", "10", "calibrated_device_anchor", 1_000_000),
        ("Raven observed", "10.500000", "calibrated_device_anchor", 1_000_000),
        ("Meadow observed", "13", "calibrated_device_anchor", 200_000),
        ("Kite observed", "11", "first_rgb_host_receipt", None),
    ]
    for description, seconds, basis, error in cases:
        ui.vault.add(
            desktop.capture.observation(
                description,
                occurred_at=f"2026-01-01T12:00:{seconds}Z",
                uses=["recall"],
                features={
                    "aria_wall_time_basis": basis,
                    "aria_wall_time_uncertainty_us": error,
                    "aria_coverage_us": 0,
                },
            )
        )
    panel = ui.activity
    panel.context.set("remembering walks")
    panel.neighbors.set(True)
    panel.query.set("oak")
    panel.run()
    output = panel.output.get("1.0", "end")
    assert "1.8 to 4.2 s after" in output and "Meadow observed" in output
    assert "Raven observed" not in output
    panel.query.set("kite")
    panel.run()
    output = panel.output.get("1.0", "end")
    assert "Kite observed" in output and "No verified time span" in output
