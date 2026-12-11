import hashlib
import importlib
import io
import json
import warnings
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import pytest
from PIL import Image

from aitwin.images import generated_png_bytes


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_contrast")


def packet(path, members, trial=b"1" * 32, compression=ZIP_STORED):
    with ZipFile(path, "w") as archive:
        archive.comment = trial
        for name, payload in members:
            entry = ZipInfo(name)
            entry.compress_type = compression
            archive.writestr(entry, payload)
    return path


def png(color="green", size=(48, 48)):
    return generated_png_bytes(Image.new("RGB", size, color))


def facilitator(trial, hashes):
    return {
        "trial_id": trial,
        "images": {
            name: {"condition": role, "sha256": hashes[name]}
            for name, role in (("A.png", "personal"), ("B.png", "baseline"))
        },
    }


def test_decode_pairing_and_identical_images(study, tmp_path, capsys):
    data = png()
    members = [("A.png", data), ("B.png", data)]
    p1, p2 = (
        packet(tmp_path / "one.zip", members),
        packet(tmp_path / "two.zip", members, b"2" * 32),
    )
    trial, hashes, images = study.read_pair(p1)
    assert images["A.png"].size == images["B.png"].size == (48, 48)
    assert hashes["A.png"] == hashes["B.png"] == hashlib.sha256(data).hexdigest()
    key = facilitator(trial, hashes)
    response = {
        "trial_id": trial,
        "images": hashes,
        "response": "A",
        "intention": "An urban garden.",
    }
    for chosen, expected in [
        ("A", "personal"),
        ("B", "baseline"),
        ("equal", "equal"),
        ("neither", "neither"),
    ]:
        result = study.decode({**response, "response": chosen}, key)
        assert result == {
            "trial_id": trial,
            "response": chosen,
            "selected_condition": expected,
            "byte_identical": True,
        }
    with pytest.raises(ValueError, match="different trial IDs"):
        study.decode(response, facilitator(study.read_pair(p2)[0], hashes))
    with pytest.raises(ValueError, match="digest"):
        study.decode({**response, "images": {**hashes, "B.png": "f" * 64}}, key)
    with pytest.raises(ValueError, match="allocation"):
        study.decode(
            response, {**key, "images": {**key["images"], "B.png": key["images"]["A.png"]}}
        )
    response_path, key_path = tmp_path / "response.json", tmp_path / "key.json"
    response_path.write_text(json.dumps(response), encoding="utf-8")
    key_path.write_text(json.dumps(key), encoding="utf-8")
    assert study.main(["decode", str(response_path), str(key_path)]) == 0
    assert json.loads(capsys.readouterr().out)["selected_condition"] == "personal"


def test_reader_rejects_unexpected_members_formats_and_sizes(study, tmp_path):
    rgb = png()
    rgba = io.BytesIO()
    Image.new("RGBA", (48, 48)).save(rgba, "PNG")
    cases = [
        ([("A.png", rgb), ("A.png", rgb)], b"a" * 32, ZIP_STORED),
        ([("A.png", rgb), ("B.png", rgb), ("key.json", b"{}")], b"a" * 32, ZIP_STORED),
        ([("A.png", rgb), ("B.png", rgb)], b"personal", ZIP_STORED),
        ([("A.png", rgb), ("B.png", rgb)], b"a" * 32, ZIP_DEFLATED),
        ([("A.png", rgb), ("B.png", rgba.getvalue())], b"a" * 32, ZIP_STORED),
        ([("A.png", rgb), ("B.png", png(size=(49, 49)))], b"a" * 32, ZIP_STORED),
        ([("A.png", rgb), ("B.png", png(size=(48, 49)))], b"a" * 32, ZIP_STORED),
        ([("A.png", rgb), ("B.png", png(size=(31, 31)))], b"a" * 32, ZIP_STORED),
        ([("A.png", rgb), ("B.png", b"0" * (study.MAX_MEMBER + 1))], b"a" * 32, ZIP_STORED),
    ]
    for members, trial, compression in cases:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Duplicate name:.*")
            path = packet(tmp_path / "invalid.zip", members, trial, compression)
        with pytest.raises(ValueError):
            study.read_pair(path)


@pytest.fixture
def display():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A display is required for this test: {exc}")
    root.withdraw()
    yield root
    if root.winfo_exists():
        root.destroy()


def test_tk_requires_intention_and_decision_then_saves_private_response(study, tmp_path, display):
    import tkinter as tk

    path = packet(tmp_path / "stimuli.zip", [("A.png", png()), ("B.png", png("blue"))])
    destination = tmp_path / "decision.json"
    viewer = study.Rating(tk.Toplevel(display), study.read_pair(path), destination)
    assert not hasattr(viewer, "photos") and not destination.exists()
    viewer.show_button.invoke()
    assert not hasattr(viewer, "photos") and viewer.error.get()
    viewer.intention_box.insert("1.0", "I want to recall the evening light.")
    viewer.show_button.invoke()
    assert set(viewer.photos) == {"A.png", "B.png"}
    assert not viewer.choice.get()
    viewer.save_button.invoke()
    assert not destination.exists()
    viewer.choice.set("equal")
    viewer.explanation.insert("1.0", "Both convey the light.")
    viewer.save_button.invoke()
    result = json.loads(destination.read_text(encoding="utf-8"))
    assert result["response"] == "equal" and result["intention"] == viewer.intention
    assert result["explanation"] == "Both convey the light." and result["viewing_seconds"] >= 0
    assert result["images"] == viewer.hashes and result["trial_id"] == viewer.trial
    assert "personal" not in result.values() and "baseline" not in result.values()
    before = destination.read_bytes()
    with pytest.raises(FileExistsError):
        study.rate(path, destination)
    assert destination.read_bytes() == before


@pytest.mark.parametrize("shown", [False, True])
def test_cancel_keeps_response_absent(study, tmp_path, display, shown):
    import tkinter as tk

    path = packet(tmp_path / "stimuli.zip", [("A.png", png()), ("B.png", png("blue"))])
    destination = tmp_path / "cancelled.json"
    viewer = study.Rating(tk.Toplevel(display), study.read_pair(path), destination)
    if shown:
        viewer.intention_box.insert("1.0", "A walk in the woods.")
        viewer.show_button.invoke()
    viewer.root.tk.call(viewer.root.protocol("WM_DELETE_WINDOW"))
    assert not destination.exists() and not viewer.saved
