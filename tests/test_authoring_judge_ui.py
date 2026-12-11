"""Review authenticated image packets through the independent judge controls."""

import gc
import json

import pytest
from PIL import Image

from aitwin.authoring_packet import match_ratings, pack, read_packet
from aitwin.images import generated_png_bytes

tk = pytest.importorskip("tkinter")
ui = pytest.importorskip("aitwin.authoring_judge_ui")
ARTIFACTS = ["1" * 32, "2" * 32]


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A display is required for Tk: {exc}")
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def stimuli(tmp_path):
    items = []
    for index, color in enumerate(("green", "blue")):
        with Image.new("RGB", (48, 48), color) as image:
            png = generated_png_bytes(image)
        items.append({"artifact": ARTIFACTS[index], "brief": f"Brief {index + 1}", "png": png})
    packet_path = tmp_path / "images.zip"
    packet_path.write_bytes(pack(items))
    return packet_path, tmp_path / "ratings.json"


class ReverseOrder:
    def shuffle(self, artifacts):
        assert artifacts == ARTIFACTS
        artifacts.reverse()


def test_judge_can_revise_then_publish_only_complete_opaque_ratings(
    display, stimuli, monkeypatch
):
    packet_path, destination = stimuli
    monkeypatch.setattr(ui, "SystemRandom", ReverseOrder)
    packet = read_packet(packet_path)
    root = tk.Toplevel(display)
    root.withdraw()
    view = ui.JudgeView(root, packet, destination)
    try:
        assert view.brief.get("1.0", "end-1c") == "Brief 2"
        assert view.progress.get() == "Image 1 of 2" and view.photo is not None
        assert view.back.instate(["disabled"])
        view.forward.invoke()
        assert "Select" in view.notice.get()
        assert not destination.exists()

        view.score.set(4)
        view.forward.invoke()
        assert view.brief.get("1.0", "end-1c") == "Brief 1"
        assert not destination.exists()
        view.back.invoke()
        assert view.score.get() == 4
        view.score.set(6)
        view.forward.invoke()
        view.score.set(2)
        view.forward.invoke()
        assert view.saved
        rows = json.loads(destination.read_text("utf-8"))
        assert rows == [
            {"artifact": ARTIFACTS[0], "sha256": packet[ARTIFACTS[0]]["sha256"], "creativity": 2},
            {"artifact": ARTIFACTS[1], "sha256": packet[ARTIFACTS[1]]["sha256"], "creativity": 6},
        ]
        assert match_ratings(packet, rows) == {ARTIFACTS[0]: 2, ARTIFACTS[1]: 6}
    finally:
        if root.winfo_exists():
            root.destroy()
        gc.collect()


def test_judge_does_not_overwrite_file_created_after_session_start(display, stimuli):
    packet_path, destination = stimuli
    root = tk.Toplevel(display)
    root.withdraw()
    view = ui.JudgeView(root, read_packet(packet_path), destination)
    try:
        view.score.set(3)
        view.forward.invoke()
        destination.write_text("already exists", encoding="utf-8")
        view.score.set(5)
        view.forward.invoke()
        assert not view.saved
        assert "new output file" in view.notice.get()
        assert destination.read_text(encoding="utf-8") == "already exists"
    finally:
        root.destroy()
        gc.collect()


def test_judge_entrypoint_requires_checked_packet_and_new_destination(stimuli):
    packet_path, destination = stimuli
    destination.write_text("already exists", encoding="utf-8")
    with pytest.raises(FileExistsError, match="new creativity ratings"):
        ui.run_judging(packet_path, destination)
    destination.unlink()
    packet_path.write_bytes(b"not a judge packet")
    with pytest.raises(ValueError, match="invalid"):
        ui.run_judging(packet_path, destination)
    assert not destination.exists()
