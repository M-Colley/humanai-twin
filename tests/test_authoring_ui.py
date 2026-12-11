"""Exercise the matched participant controls against an encrypted authoring session."""

import gc

import pytest
from PIL import Image

from aitwin.authoring_session import AuthoringSession
from aitwin.capture import observation
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual

tk = pytest.importorskip("tkinter")
ui = pytest.importorskip("aitwin.authoring_ui")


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
def study(tmp_path):
    source = tmp_path / "owner.vault"
    journal = tmp_path / "study.vault"
    with Vault.create(source, "owner") as vault, Vault.create(journal, "journal") as records:
        with Image.new("RGB", (16, 16), "#2149a0") as guide:
            record = observation(
                "A sheltered stream under pine needles",
                modality="image",
                features={"visual_memory": encode_visual(guide)},
                uses=["create"],
            )
        source_id = vault.add(record)
        session = AuthoringSession.prepare(
            vault,
            records,
            briefs=["A quiet stream", "A still pool"],
            retrieval_cues=["stream", "stream"],
            context="Study authoring",
            index=0,
            seed=123,
            duration_seconds=240,
            attempt_limit=3,
            size=64,
            limit=1,
            apparatus="synthetic-test",
            neural=True,
        )
        yield session, source_id


class Renderer:
    def __init__(self):
        self.calls = []

    def generate(self, brief, records, *, weights, seed, size):
        self.calls.append((brief["query"], seed))
        if brief["query"] == "Fail this attempt":
            raise ValueError("private model error with secret source names")
        return Image.new("RGB", (size, size), "#b44f23"), {"model": "synthetic-test"}


def widgets(parent):
    for child in parent.winfo_children():
        yield child
        yield from widgets(child)


def click(view, label):
    for widget in widgets(view.content):
        if isinstance(widget, (ui.ttk.Button, ui.ttk.Checkbutton, ui.ttk.Radiobutton)):
            if widget.cget("text") == label:
                widget.invoke()
                return
    pytest.fail(f"Missing participant control {label!r}")


def view_for(display, session, renderer):
    root = tk.Toplevel(display)
    root.withdraw()
    return ui.AuthoringView(root, session, apparatus="synthetic-test", renderer=renderer)


def enter(widget, text):
    widget.delete("1.0", "end")
    widget.insert("1.0", text)


def test_participant_recovers_revises_selects_rates_and_controls_sharing(
    display, study, monkeypatch
):
    session, _ = study
    renderer = Renderer()
    monkeypatch.setattr(ui.messagebox, "askyesno", lambda *args, **kwargs: True)
    view = view_for(display, session, renderer)
    try:
        assert not any(isinstance(widget, tk.Text) for widget in widgets(view.content))
        click(view, "Begin block")
        enter(view.prompt, "Fail this attempt")
        click(view, "Generate image")
        assert "private model error" not in view.notice.get()
        assert session.status()["pending_attempt"]
        view.close()

        view = view_for(display, session, renderer)
        click(view, "Retry image")
        assert renderer.calls[0] == renderer.calls[1]
        click(view, "Discard attempt")
        enter(view.prompt, "A warm light brushing the stream")
        click(view, "Generate image")
        enter(view.prompt, "Reduce the light and keep a warm reflection")
        click(view, "Generate image")
        assert session.status()["completed_images"] == [2, 3]
        assert view.generate.instate(["disabled"])
        click(view, "Image 2")
        assert view.photo is not None
        click(view, "Confirm final image")
        assert "intention" in view.notice.get()
        enter(view.intention, "The water catches a glint of late sunlight.")
        click(view, "Confirm final image")
        click(view, "6")
        click(view, "Continue")

        assert not any(isinstance(widget, tk.Text) for widget in widgets(view.content))
        click(view, "Begin block")
        click(view, "Skip this block")
        click(view, "Continue")
        assert session.status()["finals"] == [1]
        assert session.status()["approved"] == []
        click(view, "Review image")
        assert view.photo is not None
        click(view, "Share final image from block 1")
        click(view, "Save sharing choices")
        assert session.status()["approved"] == [1]
        click(view, "Share final image from block 1")
        click(view, "Save sharing choices")
        assert session.status()["approved"] == []
    finally:
        view.close()
        gc.collect()


def test_source_change_during_generation_hides_private_diagnostic_and_preview(display, study):
    session, source_id = study

    class Withdraws(Renderer):
        def generate(self, *args, **kwargs):
            image, trace = super().generate(*args, **kwargs)
            session.source.withdraw([source_id], revision=session.source.revision(), use="create")
            return image, trace

    view = view_for(display, session, Withdraws())
    try:
        click(view, "Begin block")
        enter(view.prompt, "A soft shape in the water")
        click(view, "Generate image")
        assert view.photo is None
        assert view.heading.get() == "Image authoring study"
        assert (
            view.notice.get()
            == "The session is unavailable. Close this window and ask the facilitator."
        )
        assert not view.content.winfo_children()
    finally:
        view.close()
        gc.collect()


def test_stale_sharing_approval_and_display_after_owner_withdrawal(display, study, tmp_path):
    session, source_id = study
    renderer = Renderer()
    for _ in range(2):
        session.start()
        session.render("A calm pool", apparatus="synthetic-test", renderer=renderer)
        session.finish(1, intention="Create a calm pool")
        session.survey()
    session.consent([1])
    view = view_for(display, session, renderer)
    try:
        with Vault.open(tmp_path / "study.vault", "journal") as journal:
            AuthoringSession.open(session.source, journal).consent([])
        click(view, "Share final image from block 2")
        click(view, "Save sharing choices")
        assert session.status()["approved"] == []
        assert "Review the current choices" in view.notice.get()

        click(view, "Review image")
        assert view.photo is not None
        with Vault.open(tmp_path / "owner.vault", "owner") as source:
            source.withdraw([source_id], revision=source.revision(), use="create")
        view.check_source()
        assert view.photo is None and not view.content.winfo_children()
    finally:
        view.close()
        gc.collect()
