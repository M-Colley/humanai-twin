"""Exercise owner-directed choice resets through the Tk desktop controls."""

import gc
import json

import pytest
from PIL import Image

from aitwin.capture import observation
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual

tk = pytest.importorskip("tkinter")
desktop = pytest.importorskip("aitwin.desktop")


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
def workspace(tmp_path, display):
    root = tk.Toplevel(display)
    root.withdraw()
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner") as vault:
        vault.add_many(
            observation(
                description,
                modality="image",
                features={"visual_memory": encode_visual(Image.new("RGB", (8, 8), color))},
                reaction="positive" if color == "green" else "neutral",
                uses=["create", "recall"],
            )
            for description, color in (
                ("forest trail with birch", "green"),
                ("forest pond", "blue"),
            )
        )
    app = desktop.Desktop(root, path)
    app.password.set("owner")
    app.unlock(False)
    try:
        yield app.session, path
    finally:
        app.close()
        gc.collect()


def show(panel, activity, purpose):
    panel.context.set(activity)
    panel.purpose.set(purpose)
    panel.query.set("forest")
    panel.run()
    return panel.brief


def teach(panel, activity, purpose):
    offer = show(panel, activity, purpose)
    assert len(offer["alternatives"]) == 2
    panel.choose(0)
    decisions = provenance(panel.brief)
    assert len(decisions) == 1
    return decisions.pop()


def provenance(brief):
    return {decision["comparison_id"] for hit in brief["ranking"] for decision in hit["feedback"]}


def test_reset_and_undo_one_activity_purpose_through_desktop_controls(workspace, monkeypatch):
    view, _ = workspace
    panel = view.activity
    reading = teach(panel, "Trail planning", "recall")
    images = teach(panel, "Trail planning", "create")
    other = teach(panel, "Daily journal", "recall")
    show(panel, "  TRAIL planning ", "recall")
    original = {row["id"]: row for row in view.vault.records()}
    confirmations = []

    def confirm(title, message, *, parent):
        confirmations.append((title, message, parent))
        return True

    monkeypatch.setattr(desktop.messagebox, "askyesno", confirm)

    def unexpected_fit():
        pytest.fail("Resetting choices must not refit the activity while the owner waits.")

    with monkeypatch.context() as checks:
        checks.setattr(panel.live, "current", unexpected_fit)
        panel.reset_choices_button.invoke()

    [(title, prompt, parent)] = confirmations
    assert title == "Reset learned choices" and parent is panel
    assert "“trail planning”" in prompt and "recall" in prompt
    assert panel.brief is None and panel.live.snapshot is None
    assert "Saved activity reset" in panel.status.get()
    [reset] = [row for row in view.vault.records() if row.get("event") == "preference_reset"]
    reset_id = reset["id"]
    assert {row["id"]: row for row in view.vault.records() if row["id"] != reset_id} == original
    assert reset["context"] == "trail planning" and reset["purpose"] == "recall"
    assert view.tree.set(reset_id, "kind") == "Reset"
    assert view.tree.set(reset_id, "description") == "Reset choices for trail planning (recall)"

    view.tree.selection_set(reset_id)
    view.review()
    detail = view.preference_detail
    assert detail.title() == "Preference reset" and view.edit_id is None
    [body] = [child for child in detail.winfo_children() if isinstance(child, tk.Text)]
    assert json.loads(body.get("1.0", "end-1c")) == reset

    current = show(panel, "Trail planning", "recall")
    assert current["preference_reset"]["id"] == reset_id
    assert not provenance(current) and len(current["evidence_ids"]) == 2
    assert reset_id in panel.output.get("1.0", "end-1c")
    assert provenance(show(panel, "Trail planning", "create")) == {images}
    assert provenance(show(panel, "Daily journal", "recall")) == {other}

    view.tree.selection_set(reset_id)
    view.forget()
    assert confirmations[-1][0] == "Forget preference reset"
    assert "trail planning (recall)" in confirmations[-1][1]
    assert "Earlier choices may apply again" in confirmations[-1][1]
    assert {row["id"]: row for row in view.vault.records()} == original
    assert not view.tree.exists(reset_id)
    assert not detail.winfo_exists() and view.preference_detail is None
    restored = show(panel, "Trail planning", "recall")
    assert "preference_reset" not in restored and provenance(restored) == {reading}


@pytest.mark.parametrize("changed", ["vault", "purpose", "activity"])
def test_reset_confirmation_refuses_stale_scope_or_revision(workspace, monkeypatch, changed):
    view, path = workspace
    panel = view.activity
    show(panel, "Trail planning", "recall")
    errors = []

    def change_in_dialog(*args, **kwargs):
        if changed == "vault":
            with Vault.open(path, "owner") as second:
                second.add(observation("another record"))
        elif changed == "purpose":
            panel.purpose.set("create")
        else:
            panel.context.set("Daily journal")
        return True

    monkeypatch.setattr(desktop.messagebox, "askyesno", change_in_dialog)
    monkeypatch.setattr(
        desktop.messagebox, "showerror", lambda _, text, **kw: errors.append(text)
    )
    panel.reset_choices_button.invoke()

    assert len(errors) == 1 and "changed" in errors[0].lower()
    assert panel.brief is None and not any(
        row.get("event") == "preference_reset" for row in view.vault.records()
    )


def test_declining_reset_leaves_current_evidence_visible(workspace, monkeypatch):
    view, _ = workspace
    panel = view.activity
    brief = show(panel, "Trail planning", "recall")
    revision = view.vault.revision()
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *args, **kwargs: False)
    panel.reset_choices_button.invoke()
    assert panel.brief is brief and view.vault.revision() == revision
