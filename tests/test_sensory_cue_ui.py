"""Exercise file cues and their lifetime through the owner-facing Tk controls."""

import gc
import json
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from aitwin.capture import encode_audio, observation
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual

tk = pytest.importorskip("tkinter")
activity = pytest.importorskip("aitwin.activity_ui")
picker_ui = pytest.importorskip("aitwin.sensory_cue_ui")


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A display is required for the Tk controls: {exc}")
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def window(display):
    window = tk.Toplevel(display)
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture
def media(tmp_path):
    image, audio = tmp_path / "private-cue-photo.png", tmp_path / "private-cue-sound.wav"
    with Image.new("RGB", (24, 24), (18, 113, 49)) as sample:
        sample.save(image)
    samples = np.rint(10000 * np.sin(2 * np.pi * 400 * np.arange(8000) / 16000))
    with wave.open(str(audio), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(samples.astype("<i2").tobytes())
    return image, audio


def test_picker_combines_channels_and_clears_a_pending_pick(window, media, monkeypatch):
    image, audio = media
    changes = []
    picker = picker_ui.MediaCuePicker(window, lambda: changes.append(picker.cue))
    chosen = iter((str(image), str(audio)))
    monkeypatch.setattr(picker_ui.filedialog, "askopenfilename", lambda **_: next(chosen))
    picker.choose("image")
    assert picker.cue.modalities == ("image",)
    picker.choose("audio")
    assert picker.cue.modalities == ("image", "audio")
    assert picker.cget("text") == "Image and sound cues ▾"
    picker._menu.invoke("Clear image")
    assert picker.cue.modalities == ("audio",) and len(changes) == 3

    def lock_during_dialog(**_):
        picker.clear(notify=False)
        return str(image)

    monkeypatch.setattr(picker_ui.filedialog, "askopenfilename", lock_during_dialog)
    picker.choose("image")
    assert picker.cue is None and len(changes) == 3
    assert picker.cget("text") == "Media cue ▾"


def test_media_only_activity_filters_permissions_and_keeps_cues_private(
    window, media, tmp_path, monkeypatch
):
    image, audio = media
    with Image.open(image) as sample:
        features = {"visual_memory": encode_visual(sample)}
    features.update(encode_audio(audio, audio_memory=True)["features"])
    chosen = iter((str(image), str(audio)))
    monkeypatch.setattr(picker_ui.filedialog, "askopenfilename", lambda **_: next(chosen))
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        approved = vault.add(
            observation("Spring river", features=features, uses=["recall", "create"])
        )
        vault.add(observation("Private draft", features=features, uses=[]))
        vault.add(observation("Text only spring river", uses=["recall", "create"]))
        revision = vault.revision()
        panel = activity.ActivityPanel(window, vault, tk.StringVar(window))
        try:
            panel.context.set("remembering nature")
            panel.media_cue.choose("image")
            panel.media_cue.choose("audio")
            panel.run()
            assert panel.brief["evidence_ids"] == [approved]
            assert panel.brief["cue_modalities"] == ["image", "audio"]
            assert "Image match 1.00, Sound match 1.00" in panel.output.get("1.0", "end")
            brief = json.dumps(panel.brief)
            assert image.name not in brief and audio.name not in brief
            assert "Private draft" not in brief and vault.revision() == revision

            panel.purpose.set("create")
            panel.run()
            assert panel.save.instate(["!disabled"])
            brief_input, source_rows = json.loads(
                activity._generation_input(panel.live.current(), panel.brief)
            )
            assert brief_input["query"] and brief_input["evidence_ids"] == [approved]
            assert "cue_similarity" not in brief_input and "cue_modalities" not in brief_input
            assert [row["id"] for row in source_rows] == [approved]

            output = tmp_path / "scene.png"
            monkeypatch.setattr(activity.filedialog, "asksaveasfilename", lambda **_: str(output))
            panel.save_image()
            assert output.is_file() and vault.revision() == revision

            stale_output = tmp_path / "stale.png"

            def clear_during_dialog(**_):
                panel.media_cue.clear()
                return str(stale_output)

            monkeypatch.setattr(activity.filedialog, "asksaveasfilename", clear_during_dialog)
            panel.save_image()
            assert panel.brief is None and panel.save.instate(["disabled"])
            assert not stale_output.exists()
        finally:
            panel.close()
            assert panel.media_cue.cue is None


def test_selecting_a_new_cue_cancels_pending_generation(window, media, tmp_path, monkeypatch):
    image, _ = media
    released, polled = [], []
    monkeypatch.setattr(picker_ui.filedialog, "askopenfilename", lambda **_: str(image))
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        panel = activity.ActivityPanel(window, vault, tk.StringVar(window))
        try:
            panel.job = SimpleNamespace(release=lambda: released.append(True))
            panel.poll = panel.after(0, lambda: polled.append(True))
            panel.media_cue.choose("image")
            window.update()
            assert released == [True] and not polled
            assert panel.job is None and panel.poll is None and panel.brief is None
        finally:
            panel.close()
