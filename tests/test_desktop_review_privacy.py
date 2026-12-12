import gc

import pytest

from aitwin.capture import observation
from aitwin.vault import Vault

tk = pytest.importorskip("tkinter")
desktop = pytest.importorskip("aitwin.desktop")


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def participant(tmp_path, display):
    root = tk.Toplevel(display)
    root.withdraw()
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner") as vault:
        uid = vault.add(observation("Synthetic identifying detail", uses=["recall"]))
    app = desktop.Desktop(root, path)
    app.password.set("owner")
    app.unlock(False)
    try:
        yield app, path, uid
    finally:
        app.close()
        gc.collect()


def _check_now(ui):
    ui.after_cancel(ui.poll)
    ui._check_library()


def _confirm_during_tk_dialog(parent, callback):
    dialog = tk.Toplevel(parent)
    dialog.withdraw()
    completed = []

    def finish():
        callback()
        completed.append(True)
        if dialog.winfo_exists():
            dialog.destroy()

    dialog.after_idle(finish)
    dialog.wait_window()
    assert completed
    return True


@pytest.mark.parametrize("change", ["forget", "correct"])
def test_discard_dialog_cannot_disclose_an_externally_changed_selection(
    participant, monkeypatch, change
):
    app, path, uid = participant
    ui = app.session
    ui.load_draft(observation("Independent unsaved draft"))
    ui.tabs.select(ui.library)
    ui.tree.selection_set(uid)

    def change_selected():
        with Vault.open(path, "owner") as other:
            if change == "forget":
                assert other.forget(uid)
            else:
                other.replace(uid, observation("Corrected synthetic description"))
            _check_now(ui)
            assert ui.library_revision == other.revision()

    monkeypatch.setattr(
        desktop.messagebox,
        "askyesno",
        lambda *args, **kwargs: _confirm_during_tk_dialog(ui, change_selected),
    )
    ui.review()
    _check_now(ui)
    assert ui.edit_id is None
    assert ui.description.get("1.0", "end-1c") == "Independent unsaved draft"
    assert ui.tabs.select() == str(ui.library)


def test_unrelated_revision_preserves_review_intent(participant, monkeypatch):
    app, path, uid = participant
    ui = app.session
    ui.load_draft(observation("Independent unsaved draft"))
    ui.tree.selection_set(uid)

    def add_unrelated_record():
        with Vault.open(path, "owner") as other:
            other.add(observation("Separate observation"))
            _check_now(ui)

    monkeypatch.setattr(
        desktop.messagebox,
        "askyesno",
        lambda *args, **kwargs: _confirm_during_tk_dialog(ui, add_unrelated_record),
    )
    ui.review()
    assert ui.edit_id == uid
    assert ui.description.get("1.0", "end-1c") == "Synthetic identifying detail"


def test_lock_during_discard_dialog_abandons_pending_review(participant, monkeypatch):
    app, _, uid = participant
    ui = app.session
    ui.load_draft(observation("Independent unsaved draft"))
    ui.tree.selection_set(uid)
    monkeypatch.setattr(
        desktop.messagebox,
        "askyesno",
        lambda *args, **kwargs: _confirm_during_tk_dialog(ui, app.lock),
    )
    ui.review()
    assert app.session is None
    assert app.gate.winfo_exists()
    assert ui.original is None and ui.base == {}


def test_poll_reloads_clean_editor_after_an_external_correction(participant):
    app, path, uid = participant
    ui = app.session
    ui._review_record(uid)
    assert ui._form() == ui.baseline

    current = observation("Corrected synthetic description", uses=["create"])
    with Vault.open(path, "owner") as other:
        other.replace(uid, current)
    _check_now(ui)

    assert ui.tree.set(uid, "description") == current["description"]
    assert ui.description.get("1.0", "end-1c") == current["description"]
    assert ui.original == {**current, "id": uid}
    assert ui._form() == ui.baseline
    assert not ui.permissions["recall"].get() and ui.permissions["create"].get()


@pytest.fixture
def private_choice(participant):
    app, _, uid = participant
    ui = app.session
    original = ui.vault.get(uid)
    alternative_id = ui.vault.add(observation("Second source", uses=["recall"]))
    alternative = ui.vault.get(alternative_id)
    context = "Private synthetic activity"
    choice = observation("Synthetic comparison")
    choice.update(
        kind="comparison",
        context=context,
        purpose="recall",
        references=[
            {"id": source["id"], "digest": "synthetic"} for source in (original, alternative)
        ],
    )
    choice_id = ui.vault.add_checked(choice, expected=[original, alternative])
    _check_now(ui)
    return choice_id, context


@pytest.mark.parametrize("change", ["lock", "forget_source", "unrelated"])
def test_private_choice_detail_closes_on_lock_or_vault_change(
    participant, private_choice, change
):
    app, path, uid = participant
    ui = app.session
    choice_id, context = private_choice
    ui.tree.selection_set(choice_id)
    ui.review()
    detail = ui.preference_detail
    assert detail.winfo_exists() and detail.title() == "Activity choice"
    [body] = [child for child in detail.winfo_children() if isinstance(child, tk.Text)]
    assert context in body.get("1.0", "end-1c")

    if change == "lock":
        app.lock()
        assert app.session is None and app.gate.winfo_exists()
    else:
        with Vault.open(path, "owner") as other:
            if change == "forget_source":
                assert other.forget(uid)
                with pytest.raises(KeyError):
                    other.get(choice_id)
            else:
                other.add(observation("Unrelated observation"))
        _check_now(ui)

    assert ui.preference_detail is None and not detail.winfo_exists()


def test_review_does_not_publish_choice_from_superseded_revision(
    participant, private_choice, monkeypatch
):
    app, path, uid = participant
    ui = app.session
    choice_id, _ = private_choice
    get = ui.vault.get

    def forget_after_read(identifier):
        row = get(identifier)
        assert identifier == choice_id
        with Vault.open(path, "owner") as other:
            assert other.forget(uid)
        return row

    monkeypatch.setattr(ui.vault, "get", forget_after_read)
    ui.tree.selection_set(choice_id)
    ui.review()

    assert ui.preference_detail is None and not ui.tree.exists(choice_id)
    assert "The selected record changed" in ui.status.get()
