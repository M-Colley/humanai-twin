import gc

import pytest

from aitwin.capture import observation
from aitwin.vault import ReplayBlockedError, Vault

tk = pytest.importorskip("tkinter")
replay_blocks_ui = pytest.importorskip("aitwin.replay_blocks_ui")


SOURCE = "1a" * 32
KEY = "2b" * 32
OTHER_SOURCE = "3c" * 32
OTHER_KEY = "4d" * 32


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A Tk display is required for the replay protection checks: {exc}")
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def participant(tmp_path, display):
    root = tk.Toplevel(display)
    root.withdraw()
    path = tmp_path / "owner.db"
    changes = []
    with Vault.create(path, "owner") as vault:
        for key, source, low, high in (
            (KEY, SOURCE, 1000, 2000),
            (OTHER_KEY, OTHER_SOURCE, 5, 10),
        ):
            uid, _ = vault.add_once(
                observation("Private recording"), ingest_key=key, source_span=(source, low, high)
            )
            vault.withdraw([uid], revision=vault.revision(), block_replay=True)
        status = tk.StringVar(root)
        panel = replay_blocks_ui.ReplayBlocksPanel(
            root, vault, status, lambda: changes.append(True)
        )
        try:
            yield panel, vault, status, changes, path
        finally:
            panel.close()
            root.destroy()
            gc.collect()


def _select(panel, vault):
    _, blocks = vault.replay_blocks_with_revision()
    uid = next(block["id"] for block in blocks if block["source"] == SOURCE)
    panel.tree.selection_set(uid)
    panel.tree.event_generate("<<TreeviewSelect>>")
    panel.update()
    return uid


def test_replay_block_panel_requires_confirmation_and_keeps_source_metadata_private(
    participant, monkeypatch
):
    panel, vault, status, changes, _ = participant
    uid = _select(panel, vault)
    row = panel.tree.item(uid, "values")
    assert row == (uid[:13], SOURCE[:16], "1,000", "2,000")
    displayed = str([panel.tree.item(iid) for iid in panel.tree.get_children()])
    assert all(private not in displayed for private in (SOURCE, OTHER_SOURCE, KEY, OTHER_KEY))
    assert "Private recording" not in displayed
    assert panel.tree.bind("<Return>")
    assert not panel.lift_button.instate(["disabled"])

    responses = iter([False, True])

    def confirm(_title, message, *, parent):
        assert parent is panel and panel.lift_button.instate(["disabled"])
        assert SOURCE[:16] not in message and uid not in message
        assert "new approval" in message
        return next(responses)

    monkeypatch.setattr(replay_blocks_ui.messagebox, "askyesno", confirm)
    panel.lift_button.invoke()
    assert panel.tree.exists(uid) and not changes
    panel.lift_button.invoke()
    assert not panel.tree.exists(uid)
    assert len(panel.tree.get_children()) == 1
    assert changes == [True] and status.get() == "Replay protection lifted."
    assert vault.records() == []
    assert vault.replay_block_ranges(SOURCE) == ()
    assert vault.replay_block_ranges(OTHER_SOURCE) == ((5, 10),)


def test_replay_block_panel_rejects_confirmation_from_an_older_revision(participant, monkeypatch):
    panel, vault, status, changes, path = participant
    uid = _select(panel, vault)

    def concurrent_update(_title, _message, *, parent):
        with Vault.open(path, "owner") as other:
            other.add(observation("New observation in another connection"))
        return True

    monkeypatch.setattr(replay_blocks_ui.messagebox, "askyesno", concurrent_update)
    panel.lift_button.invoke()
    assert panel.tree.exists(uid)
    assert not panel.tree.selection()
    assert panel.revision == vault.revision()
    assert panel.lift_button.instate(["disabled"])
    assert "Preview the replay block again" in status.get() and not changes
    with pytest.raises(ReplayBlockedError):
        vault.add_once(observation("Replay"), ingest_key=KEY, source_span=(SOURCE, 1000, 2000))


def test_replay_block_panel_clears_snapshot_on_lock_during_confirmation(participant, monkeypatch):
    panel, vault, status, changes, _ = participant
    _select(panel, vault)

    def lock(_title, _message, *, parent):
        panel.close()
        return True

    monkeypatch.setattr(replay_blocks_ui.messagebox, "askyesno", lock)
    panel.lift_button.invoke()
    panel.refresh()
    assert panel.revision is None and panel.vault is None
    assert not panel.tree.get_children()
    assert panel.lift_button.instate(["disabled"])
    assert not status.get() and not changes
    assert vault.replay_block_ranges(SOURCE) == ((1000, 2000),)


def test_replay_block_panel_rejects_a_changed_selection_during_confirmation(
    participant, monkeypatch
):
    panel, vault, status, changes, _ = participant
    uid = _select(panel, vault)
    other = next(iid for iid in panel.tree.get_children() if iid != uid)

    def select_other(_title, _message, *, parent):
        panel.tree.selection_set(other)
        return True

    monkeypatch.setattr(replay_blocks_ui.messagebox, "askyesno", select_other)
    panel.lift_button.invoke()
    assert panel.tree.exists(uid) and panel.tree.exists(other)
    assert status.get() == "The selection changed. Review the protection again."
    assert not changes and vault.replay_block_ranges(SOURCE) == ((1000, 2000),)
