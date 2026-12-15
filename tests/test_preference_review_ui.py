"""Owner review of disagreement with the Twin's earlier preference model."""

import gc

import pytest

from aitwin.capture import observation
from aitwin.vault import Vault

tk = pytest.importorskip("tkinter")
desktop = pytest.importorskip("aitwin.desktop")


@pytest.fixture
def workspace(tmp_path, display, monkeypatch):
    errors = []
    monkeypatch.setattr(
        desktop.messagebox, "showerror", lambda _, message, **kw: errors.append(message)
    )
    root = tk.Toplevel(display)
    root.withdraw()
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner") as vault:
        vault.add_many(
            observation("Forest trail", tags=[tree], uses=["recall", "create"])
            for tree in ("birch", "cedar")
        )
    app = desktop.Desktop(root, path)
    app.password.set("owner")
    app.unlock(False)
    panel = app.session.activity
    panel.context.set("  Trail PLANNING ")
    try:
        yield app
        assert not errors
    finally:
        app.close()
        gc.collect()


def test_review_needs_no_cue_and_clears_when_owner_selects_past_evidence(workspace):
    ui = workspace.session
    panel = ui.activity
    revision = ui.vault.revision()
    panel.review_choices_button.invoke()
    assert "0 eligible choices" in panel.review.output.get("1.0", "end")
    assert panel.review.apply_button.instate(["disabled"])
    panel.set_knowledge_cutoff("2026-01-01T00:00:00Z")
    assert not panel.review.output.get("1.0", "end-1c")
    assert panel.review_choices_button.instate(["disabled"])
    with pytest.raises(ValueError, match="current evidence"):
        panel.review_choices()
    panel.set_knowledge_cutoff(None)
    assert panel.review_choices_button.instate(["!disabled"])
    assert ui.vault.revision() == revision


def teach(ui, *, recent=1):
    panel = ui.activity
    sources = [row["id"] for row in ui.vault.records()]
    panel.query.set("Forest")
    panel.run()
    for winner in [sources[0]] * 5 + [sources[recent]] * 3:
        pair = [item["source"]["id"] for item in panel.brief["alternatives"]]
        panel.choose(pair.index(winner))
    return sources


def test_review_explains_repeated_pair_and_owner_can_keep_history(workspace, monkeypatch):
    ui = workspace.session
    panel = ui.activity
    sources = teach(ui)
    revision = ui.vault.revision()
    panel.review_choices()
    summary = panel.review.output.get("1.0", "end")
    assert "trail planning" in summary and "recall" in summary
    assert "same pair" in summary and "5 earlier" in summary
    assert "What would change for this cue?" in summary
    current, projected = summary.split("Use recent choices")
    assert current.index(sources[0]) < current.index(sources[1])
    assert projected.index(sources[1]) < projected.index(sources[0])
    assert summary.count("You chose") == 3 and summary.count("Other option") == 3
    assert "birch" in summary and "cedar" in summary
    for source in sources:
        assert source in summary
    assert panel.brief is None and panel.review.apply_button.instate(["!disabled"])
    monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **kw: False)
    panel.review.apply_button.invoke()
    assert panel.review.output.get("1.0", "end") == summary
    panel.review.keep_button.invoke()
    assert not panel.review.output.get("1.0", "end-1c")
    assert panel.review.apply_button.instate(["disabled"])
    assert ui.vault.revision() == revision


def test_restart_keeps_recent_choices_and_can_be_undone_in_library(workspace, monkeypatch):
    ui = workspace.session
    panel = ui.activity
    earlier, recent = teach(ui)
    assert panel.brief["evidence_ids"][0] == earlier
    original = ui.vault.records()
    panel.review_choices()
    prompts = []

    def confirm(title, message, **kwargs):
        prompts.append((title, message, kwargs))
        return True

    monkeypatch.setattr(desktop.messagebox, "askyesno", confirm)
    panel.review.apply_button.invoke()
    [(title, prompt, kwargs)] = prompts
    assert "recent choices" in title
    assert "trail planning" in prompt and "recall" in prompt and "three" in prompt
    assert kwargs["default"] == "no"
    assert panel.brief is None and panel.live.snapshot is None
    assert not panel.review.output.get("1.0", "end-1c")
    assert ui.vault.records()[:-1] == original
    panel.run()
    assert panel.brief["evidence_ids"][0] == recent
    reset = panel.brief["preference_reset"]
    assert reset["retain_from"] in panel.output.get("1.0", "end")
    assert ui.tree.set(reset["id"], "kind") == "Reset"
    ui.tree.selection_set(reset["id"])
    ui.forget()
    panel.run()
    assert panel.brief["evidence_ids"][0] == earlier
    assert ui.vault.records() == original


@pytest.mark.parametrize("change", ["revoke", "purpose", "cutoff"])
def test_restart_rechecks_scope_and_access_after_confirmation(workspace, monkeypatch, change):
    ui = workspace.session
    panel = ui.activity
    earlier, _ = teach(ui)
    panel.review_choices()

    def interrupt(*args, **kwargs):
        if change == "revoke":
            with Vault.open(workspace.path.get(), "owner") as second:
                second.forget(earlier)
        elif change == "purpose":
            panel.purpose.set("create")
        else:
            panel.set_knowledge_cutoff("2026-03-01T00:00:00Z")
        return True

    monkeypatch.setattr(desktop.messagebox, "askyesno", interrupt)
    with pytest.raises(ValueError, match="changed"):
        panel.restart_recent()
    assert panel.review.apply_button.instate(["disabled"])
    assert not panel.review.output.get("1.0", "end-1c")
    assert not any(row.get("event") == "preference_reset" for row in ui.vault.records())


def test_preview_generated_patterns_and_clear_them_on_edit(workspace):
    from PIL import Image

    from aitwin.visual_memory import encode_visual

    ui = workspace.session
    panel = ui.activity
    for row, color in zip(ui.vault.records(), ("teal", "orange"), strict=True):
        uid = row.pop("id")
        row["features"] = {"visual_memory": encode_visual(Image.new("RGB", (72, 72), color))}
        ui.vault.replace(uid, row)
    panel.purpose.set("create")
    teach(ui)
    panel.review_choices()
    assert len(panel.review.images) == 2
    assert "of the source weight" in panel.review.output.get("1.0", "end")
    assert panel.save.instate(["disabled"])
    panel.query.set("river")
    assert panel.review.images == [] and not panel.review.output.image_names()
    panel.review_choices()
    assert "Neither option" in panel.review.output.get("1.0", "end")


def test_consistent_choices_keep_existing_fit(workspace):
    ui = workspace.session
    panel = ui.activity
    teach(ui, recent=0)
    panel.review_choices_button.invoke()
    assert "favored your selection" in panel.review.output.get("1.0", "end")
    assert panel.review.apply_button.instate(["disabled"])


def test_choice_review_controls_fit_window_and_have_keyboard_order(workspace):
    window = workspace.root
    ui = workspace.session
    panel = ui.activity
    teach(ui)
    ui.tabs.select(panel)
    window.deiconify()
    for geometry in ("700x550", "1060x780"):
        window.geometry(geometry)
        panel.review_choices_button.invoke()
        window.update()
        review = panel.review
        for button in (
            panel.review_choices_button,
            panel.reset_choices_button,
            review.keep_button,
            review.apply_button,
        ):
            assert button.winfo_ismapped()
            assert button.winfo_width() == button.winfo_reqwidth()
            assert button.winfo_rootx() + button.winfo_width() <= (
                window.winfo_rootx() + window.winfo_width()
            )
            assert button.winfo_rooty() + button.winfo_height() <= (
                window.winfo_rooty() + window.winfo_height()
            )
        assert review.output.tk_focusNext() is review.keep_button
        assert review.keep_button.tk_focusNext() is review.apply_button
        assert review.keep_button.tk_focusPrev() is review.output
        review.keep_button.invoke()
        window.update_idletasks()
        assert not review.winfo_ismapped()
        assert panel.output.winfo_ismapped()
