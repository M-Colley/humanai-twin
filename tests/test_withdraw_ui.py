import pytest

from aitwin.capture import observation
from aitwin.vault import Vault

tk = pytest.importorskip("tkinter")

from aitwin import withdraw_ui  # noqa: E402

START = "2026-01-07T12:00:00Z"
END = "2026-01-07T13:00:00Z"


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A Tk display is required to test withdrawal: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def owner(display, tmp_path, monkeypatch):
    from aitwin import desktop

    path = tmp_path / "owner.vault"
    errors = []
    changed = []
    monkeypatch.setattr(
        desktop.messagebox, "showerror", lambda _title, message, **_: errors.append(message)
    )
    with Vault.create(path, "synthetic owner") as vault:
        status = tk.StringVar(display)
        panel = withdraw_ui.WithdrawalPanel(display, vault, status, lambda: changed.append(True))
        panel.since.set(START)
        panel.before.set(END)
        try:
            yield panel, vault, path, errors, changed
        finally:
            panel.destroy()


def _select(panel, uid):
    panel.tree.selection_set(uid)
    panel.update()


def test_panel_reviews_includes_and_protects_interval(owner):
    panel, vault, _, errors, changed = owner
    known, _ = vault.add_once(
        observation("Saved source in interval", occurred_at=START, uses=["recall", "create"]),
        ingest_key="a" * 64,
        source_span=("b" * 64, 0, 9),
    )
    unmeasured = vault.add(
        observation(
            "Host-timed source needs review",
            occurred_at="2026-01-07T11:30:00Z",
            features={"aria_wall_time_basis": "first_rgb_host_receipt"},
            uses=["recall"],
        )
    )
    outside = vault.add(observation("Outside interval", occurred_at=END))
    comparison = vault.add({"kind": "comparison", "references": [{"id": known}]})

    panel.action.set("Forget observations")
    panel.block_replay.set(True)
    panel.preview_button.invoke()
    assert panel.tree.set(known, "selection") == "Selected"
    assert panel.tree.set(unmeasured, "selection") == "Needs review"
    assert not panel.tree.exists(outside)
    assert "Comparisons to remove 1" in panel.summary.get()
    assert "Replay blocks planned 1" in panel.summary.get()
    assert not panel.apply_button.instate(["disabled"])
    assert panel.apply_button.cget("text") == "Forget and block replay"
    assert len(vault.records()) == 4
    panel.block_replay.set(False)
    assert panel.apply_button.instate(["disabled"])
    panel.block_replay.set(True)
    panel.preview_button.invoke()

    _select(panel, known)
    panel.inspect_button.invoke()
    assert "Replay block positions 0 through 9 (inclusive)" in panel.details.get("1.0", "end")

    _select(panel, unmeasured)
    panel.inspect_button.invoke()
    assert "Host-timed source needs review" in panel.details.get("1.0", "end")
    assert unmeasured in panel.details.get("1.0", "end")
    assert "unmeasured" in panel.details.get("1.0", "end")
    panel.include_button.invoke()
    assert panel.tree.set(unmeasured, "selection") == "Included after review"
    assert panel.tree.set(unmeasured, "replay") == "No saved range"
    panel.leave_out_button.invoke()
    assert panel.tree.set(unmeasured, "selection") == "Needs review"
    panel.include_button.invoke()
    panel.apply_button.invoke()

    assert not errors and changed == [True]
    with pytest.raises(KeyError):
        vault.get(comparison)
    assert [record["id"] for record in vault.records()] == [outside]
    assert vault.replay_block_ranges("b" * 64) == ((0, 9),)
    assert panel.apply_button.instate(["disabled"])
    assert panel.tree.get_children() == ()


def test_panel_invalidates_edited_and_stale_previews(owner):
    panel, vault, path, errors, changed = owner
    uid = vault.add(observation("Initial caption", occurred_at=START, uses=["recall", "create"]))
    panel.preview_button.invoke()
    assert panel.tree.exists(uid)
    panel.since.set("2026-01-07T12:30:00Z")
    assert panel.apply_button.instate(["disabled"])
    assert panel.tree.get_children() == ()
    panel.apply_button.invoke()
    assert vault.get(uid)["uses"] == ["recall", "create"]

    panel.since.set(START)
    panel.preview_button.invoke()
    with Vault.open(path, "synthetic owner") as writer:
        writer.replace(
            uid, observation("New caption", occurred_at=START, uses=["recall", "create"])
        )
    panel.apply_button.invoke()
    assert not changed and "vault changed" in errors[-1].lower()
    assert panel.apply_button.instate(["disabled"])
    assert panel.tree.get_children() == ()
    assert vault.get(uid)["uses"] == ["recall", "create"]

    panel.preview_button.invoke()
    _select(panel, uid)
    panel.inspect_button.invoke()
    assert "New caption" in panel.details.get("1.0", "end")
    panel.invalidate_if_stale(vault.revision())
    assert panel.tree.exists(uid)
    panel.apply_button.invoke()
    assert changed == [True] and vault.get(uid)["uses"] == ["recall"]
    panel.action.set("Revoke recall permission")
    panel.preview_button.invoke()
    assert (
        panel.tree.exists(uid) and panel.apply_button.cget("text") == "Revoke recall permission"
    )
    with Vault.open(path, "synthetic owner") as writer:
        writer.forget(uid)
    panel.invalidate_if_stale(vault.revision())
    assert panel.tree.get_children() == ()
    assert panel.details.get("1.0", "end").strip() == ""
