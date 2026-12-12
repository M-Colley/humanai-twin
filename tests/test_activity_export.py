"""Check Tk responsiveness and owner permissions while a separate process is generating."""

import gc
import multiprocessing as mp
import sqlite3
import time
from contextlib import closing

import pytest
from PIL import Image

from aitwin.capture import observation
from aitwin.vault import Vault, VaultError
from aitwin.visual_memory import encode_visual

tk = pytest.importorskip("tkinter")
ui = pytest.importorskip("aitwin.activity_ui")


def delayed_worker(snapshot, folder, device, pixels, sender):
    """A separate process with a deterministic synthetic inference gate."""
    from unittest.mock import patch

    def generate(brief, records, checkpoint, *, weights, seed, size, device):
        assert all("private-control" not in str(row) for row in records)
        assert [row["id"] for row in records] == brief["evidence_ids"]
        assert "private-control" not in str(brief)
        assert checkpoint == folder and weights == brief["weights"] and seed == 0 and size == 512
        (folder / "ready").touch()
        deadline = time.monotonic() + 20
        while not (folder / "finish").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Fixture did not release inference.")
            time.sleep(0.01)
        return Image.new("RGB", (size, size), (26, 26, 26)), {}

    # The spawned interpreter imports the normal worker adapter. Replace only inference.
    with patch("aitwin.neural.generate_neural", generate):
        ui._generate_worker(snapshot, folder, device, pixels, sender)


def pump(root, predicate):
    end = time.monotonic() + 20
    while not predicate():
        root.update()
        if time.monotonic() > end:
            pytest.fail("The Tk export did not reach the expected state.")
        time.sleep(0.005)
    root.update()


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A display is required for the Tk event loop: {exc}")
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def panel(tmp_path, display):
    root = tk.Toplevel(display)
    root.withdraw()
    vault = Vault.create(tmp_path / "owner.db", "owner")
    uid = vault.add(
        observation(
            "river through a forest",
            features={
                "visual_memory": encode_visual(Image.new("RGB", (8, 8), "green"))
                | {"private-control": "unused nested metadata"},
                "private-control": "unused sensory detail",
            },
            uses=["create", "recall"],
            tags=["private-control"],
        )
    )
    vault.add(observation("private-control unrelated memory", uses=[]))
    widget = ui.ActivityPanel(root, vault, tk.StringVar(root))
    widget.neural_model = tmp_path
    widget.context.set("nature drawing")
    widget.purpose.set("create")
    widget.query.set("forest river")
    widget.run()
    assert widget.brief["evidence_ids"] == [uid]
    yield root, widget, vault, uid
    if widget.winfo_exists():
        widget.close()
    root.destroy()
    vault.close()
    gc.collect()


def start(panel, tmp_path, monkeypatch):
    root, widget, _, _ = panel
    path = tmp_path / "private-destination.png"
    monkeypatch.setattr(ui, "_generate_worker", delayed_worker)
    monkeypatch.setattr(ui.filedialog, "asksaveasfilename", lambda **_: str(path))
    seen = []
    root.after(1, lambda: seen.append(True))
    widget.save_image()
    assert widget.job and widget.save.instate(["disabled"])
    pump(root, lambda: seen and (tmp_path / "ready").exists())
    assert not path.exists()
    return path


def test_neural_output_and_destination_exclusively_owned_by_tk(panel, tmp_path, monkeypatch):
    import threading

    root, widget, _, _ = panel
    owned = threading.get_ident()
    path = start(panel, tmp_path, monkeypatch)
    original = ui.save_generated_png

    def save(image, destination):
        assert threading.get_ident() == owned
        with closing(sqlite3.connect(tmp_path / "owner.db", timeout=0)) as other:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                other.execute("BEGIN IMMEDIATE")
        return original(image, destination)

    monkeypatch.setattr(ui, "save_generated_png", save)
    (tmp_path / "finish").touch()
    pump(root, lambda: widget.job is None)
    with Image.open(path) as result:
        assert result.size == (512, 512) and result.getpixel((0, 0)) == (26, 26, 26)
        assert result.info == {"Description": "Generated scene from HumanAI Twin"}
    assert "Saved" in widget.status.get()


def test_revocation_during_generation_suppresses_file(panel, tmp_path, monkeypatch):
    root, widget, _, uid = panel
    path = start(panel, tmp_path, monkeypatch)
    with Vault.open(tmp_path / "owner.db", "owner") as other:
        assert other.forget(uid)
    (tmp_path / "finish").touch()
    pump(root, lambda: widget.job is None)
    assert not path.exists() and widget.brief is None
    assert "vault changed" in widget.status.get()


def test_knowledge_cutoff_change_cancels_pending_generation(panel, tmp_path, monkeypatch):
    root, widget, _, _ = panel
    path = start(panel, tmp_path, monkeypatch)
    pid = widget.job.process.pid
    widget.set_knowledge_cutoff("2026-12-01T12:00:00Z")
    assert widget.brief is None and widget.save.instate(["disabled"])
    assert widget.job is None and widget.poll is None
    pump(root, lambda: not any(process.pid == pid for process in mp.active_children()))
    assert not path.exists()


@pytest.mark.parametrize("how", ["cancel", "lock", "destroy"])
def test_close_or_cancel_terminates_native_work_without_waiting_for_inference(
    panel, tmp_path, monkeypatch, how
):
    root, widget, _, _ = panel
    path = start(panel, tmp_path, monkeypatch)
    pid = widget.job.process.pid
    if how == "lock":
        widget.close()
        assert widget.live.snapshot is None
    elif how == "destroy":
        widget.destroy()
    else:
        widget.cancel_export()
        assert widget.save.instate(["!disabled"])
    assert widget.job is None and widget.poll is None and not path.exists()
    pump(root, lambda: not any(process.pid == pid for process in mp.active_children()))
    assert not (tmp_path / "finish").exists() and not path.exists()


def test_withdrawal_after_assist_never_reaches_card_or_text(panel, tmp_path, monkeypatch):
    _, widget, _, uid = panel
    twin = widget.live.current()
    assist = twin.assist

    def withdraw(*args, **kwargs):
        brief = assist(*args, **kwargs)
        assert brief["evidence_ids"] == [uid]
        with Vault.open(tmp_path / "owner.db", "owner") as other:
            other.forget(uid)
        return brief

    monkeypatch.setattr(twin, "assist", withdraw)
    with pytest.raises(VaultError, match="vault changed"):
        widget.run()
    assert widget.brief is None and widget.output.get("1.0", "end-1c") == ""
    assert all(not card.cget("text") for card in widget.cards)
    assert widget.save.instate(["disabled"])


def test_actual_worker_checkpoint_failure_does_not_create_output(panel, tmp_path, monkeypatch):
    root, widget, _, _ = panel
    path = tmp_path / "missing-model.png"
    monkeypatch.setattr(ui.filedialog, "asksaveasfilename", lambda **_: str(path))
    widget.save_image()
    pump(root, lambda: widget.job is None)
    assert "complete local" in widget.status.get() and not path.exists()


def test_destination_created_during_inference_is_preserved(panel, tmp_path, monkeypatch):
    root, widget, _, _ = panel
    path = start(panel, tmp_path, monkeypatch)
    path.write_bytes(b"existing owner document")
    (tmp_path / "finish").touch()
    pump(root, lambda: widget.job is None)
    assert path.read_bytes() == b"existing owner document"
    assert "export stopped" in widget.status.get()
