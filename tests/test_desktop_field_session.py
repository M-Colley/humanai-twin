import gc
import time

import pytest
from PIL import Image

from aitwin import capture, field, field_capture
from aitwin.field_control import BystanderControl
from aitwin.model import PersonalModel, grounded_brief
from aitwin.vault import Vault

tk = pytest.importorskip("tkinter")
desktop = pytest.importorskip("aitwin.desktop")


def _sample(index):
    return capture.observation(
        f"Private synthetic sample {index + 1}",
        occurred_at=f"2026-01-01T12:00:0{index}+00:00",
        modality="image",
        features={"palette": ["#224466"]},
    )


def _camera_worker(plan, sender, stop):
    with sender:
        sender.send(("ready", time.perf_counter()))
        for index in (0, 1):
            nominal = 10_000.0 + index * 5
            timing = {"status": "completed", "_reaction_window": (nominal, nominal + 5)}
            sender.send(("draft", index, timing, _sample(index)))
        sender.send(("slot", 2, {"status": "started"}))
        stop.wait(plan.duration)
        # The driver can deliver an encoded sample during cooperative shutdown.
        sender.send(("draft", 2, {"status": "completed"}, _sample(2)))
        sender.send(("end", "participant stopped"))


class _PublicStop(BystanderControl):
    """Keep production commit admission while supplying a controllable public stop signal."""

    def __init__(self, mode):
        super().__init__(mode)
        self.phases = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.closed = True

    def vetoed(self):
        return self._stop.is_set()

    def set_phase(self, phase):
        self.check()
        self.phases.append(phase)

    def press(self):
        self._latch()


@pytest.fixture(scope="module")
def display():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A graphical display is required for the desktop field checks: {exc}")
    root.withdraw()
    yield root
    root.destroy()
    gc.collect()


@pytest.fixture
def participant(display, tmp_path):
    window = tk.Toplevel(display)
    window.withdraw()
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner"):
        pass
    app = desktop.Desktop(window, path)
    app.password.set("owner")
    app.unlock(False)
    app.session.tabs.select(app.session.field_session)
    try:
        yield app, path
    finally:
        session = app.session
        pane = session.field_session if session is not None else None
        job = pane.job if pane is not None else app._retired_field_job
        app.close()
        if job is not None:
            job.close()
            job._thread.join(8)
            assert job.finished
        gc.collect()


@pytest.fixture
def camera(monkeypatch):
    actual_collect = field.collect
    calls = []

    def collect(plan, **options):
        calls.append(plan)
        return actual_collect(plan, worker=_camera_worker, **options)

    monkeypatch.setattr(field, "collect", collect)
    return calls


def _wait(window, predicate, diagnostic):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        window.update()
        if predicate():
            return
        time.sleep(0.015)
    pytest.fail(f"Timed out while waiting for {diagnostic}.")


def _prepare(app, *, bystander=False, grouped=False):
    pane = app.session.field_session
    setup = pane.setup
    setup.duration.set("30")
    setup.interval.set("5")
    setup.bystander.set(bystander)
    setup.episodes.set(grouped)
    setup.prepare_button.invoke()
    _wait(app.root, lambda: setup.start_button.instate(["!disabled"]), "session preparation")
    return pane


def _start(app, pane):
    pane.setup.start_button.invoke()
    _wait(
        app.root,
        lambda: "Slot 2/6 completed." in pane.setup.message.get(),
        "two completed observations",
    )


def _contents(widget):
    return widget.get("1.0", "end-1c")


def test_desktop_stops_capture_and_saves_only_the_owner_approved_draft(participant, camera):
    app, path = participant
    pane = _prepare(app)
    assert not camera
    assert pane.setup.stop_button.instate(["disabled"])
    assert not app.session.vault.records()

    _start(app, pane)
    assert len(camera) == 1
    assert not app.session.vault.records()
    assert not _contents(pane.review.description)
    pane.setup.stop_button.invoke()
    _wait(app.root, lambda: pane.review.save_button.instate(["!disabled"]), "private review")

    assert _contents(pane.review.description) == _sample(0)["description"]
    assert not any(flag.get() for flag in pane.review.permissions.values())
    assert not app.session.vault.records()
    pane.review.description.delete("1.0", "end")
    pane.review.description.insert("1.0", "Owner's account of the walk")
    pane.review.reaction.set("positive")
    pane.review.permissions["recall"].set(True)
    pane.review.save_button.invoke()
    assert _contents(pane.review.description) == _sample(1)["description"]
    assert not any(flag.get() for flag in pane.review.permissions.values())
    pane.review.discard_button.invoke()
    _wait(app.root, lambda: pane.job is None, "session after discarding the second draft")
    assert not _contents(pane.review.description)
    assert pane.review.save_button.instate(["disabled"])
    with Vault.open(path, "owner") as reopened:
        (saved,) = reopened.records()
        assert saved["description"] == "Owner's account of the walk"
        assert saved["reaction"] == "positive" and saved["uses"] == ["recall"]
        assert app.session.tree.get_children() == (saved["id"],)
    app.session.query.set("account of the walk")
    app.session.run_query(False)
    assert "Owner's account of the walk" in _contents(app.session.results)


def test_live_reactions_wait_for_owner_review_and_only_save_with_their_samples(
    participant, camera, monkeypatch
):
    app, path = participant
    clock = 10_000.25
    monkeypatch.setattr(field_capture, "perf_counter", lambda: clock)
    app.root.attributes("-alpha", 0.0)
    app.root.deiconify()
    pane = _prepare(app, grouped=True)
    assert not pane.mark_reaction("positive")
    _start(app, pane)
    buttons = pane.setup.reaction_buttons
    assert buttons["positive"].winfo_viewable() and buttons["positive"].instate(["!disabled"])
    buttons["negative"].invoke()
    clock = 10_000.75
    buttons["positive"].invoke()
    clock = 10_005.5
    buttons["negative"].invoke()
    clock = 10_010.25
    buttons["neutral"].invoke()
    assert not app.session.vault.records()
    pane.setup.stop_button.invoke()
    assert not pane.mark_reaction("neutral")
    review = pane.review
    _wait(app.root, lambda: review.save_button.instate(["!disabled"]), "review of live marks")
    assert review.details.get().startswith("Sample 1")
    assert review.reaction.get() == "positive"
    assert not any(flag.get() for flag in review.permissions.values())
    assert "Unmatched marks discarded 1." in app.session.status.get()
    review.permissions["recall"].set(True)
    review.save_button.invoke()
    assert review.details.get().startswith("Sample 2") and review.reaction.get() == "negative"
    review.discard_button.invoke()
    _wait(app.root, lambda: pane.job is None, "after discarding the negative mark")
    with Vault.open(path, "owner") as reopened:
        (saved,) = reopened.records()
        assert saved["reaction"] == "positive" and saved["uses"] == ["recall"]
        assert saved["features"]["field_reaction"] == {
            "value": "positive",
            "slot": 0,
            "offset_ms": 750,
        }
        assert "reaction_open_host_s" not in str(saved) and "10000." not in str(saved)


def test_approved_live_reactions_reach_personal_generation_and_withdrawal(
    participant, camera, tmp_path, monkeypatch
):
    app, _ = participant
    clock = 10_000.5
    monkeypatch.setattr(field_capture, "perf_counter", lambda: clock)
    pane = _prepare(app)
    _start(app, pane)
    assert pane.mark_reaction("positive")
    clock = 10_005.5
    assert pane.mark_reaction("negative")
    pane.setup.stop_button.invoke()
    review = pane.review
    _wait(app.root, lambda: review.save_button.instate(["!disabled"]), "private review")
    for description in ("Birch forest stream", "Pine forest stream"):
        review.description.delete("1.0", "end")
        review.description.insert("1.0", description)
        review.permissions["create"].set(True)
        review.save_button.invoke()
    _wait(app.root, lambda: pane.job is None, "session after review")

    ui = app.session
    selected, excluded = ui.vault.records()
    assert (selected["reaction"], excluded["reaction"]) == ("positive", "negative")
    ui.tabs.select(ui.search)
    ui.query.set("forest stream")
    ui.run_query(True)
    assert ui.displayed_brief["evidence_ids"] == [selected["id"]]
    assert ui.displayed_brief["exclusions"][0]["id"] == excluded["id"]
    path = tmp_path / "owner-approved-stream.png"
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **_: str(path))
    ui.export()
    with Image.open(path) as image:
        assert image.format == "PNG" and image.size == (768, 512)

    ui.vault.withdraw([selected["id"]], revision=ui.vault.revision(), use="create")
    ui.refresh()
    ui.run_query(True)
    assert ui.displayed_brief is None and ui.export_button.instate(["disabled"])


@pytest.mark.parametrize("preferred", ["birch", "pine"])
def test_live_reaction_transfers_to_a_later_unrated_encounter(
    participant, camera, monkeypatch, preferred
):
    app, _ = participant
    clock = 10_000.5
    monkeypatch.setattr(field_capture, "perf_counter", lambda: clock)
    pane = _prepare(app)
    _start(app, pane)
    assert pane.mark_reaction("positive" if preferred == "birch" else "negative")
    clock = 10_005.5
    assert pane.mark_reaction("positive" if preferred == "pine" else "negative")
    pane.setup.stop_button.invoke()
    review = pane.review
    _wait(app.root, lambda: review.save_button.instate(["!disabled"]), "private review")
    for tree in ("birch", "pine"):
        review.description.delete("1.0", "end")
        review.description.insert("1.0", f"{tree} forest stream")
        review.permissions["create"].set(True)
        review.save_button.invoke()
    _wait(app.root, lambda: pane.job is None, "completed approval")

    vault = app.session.vault
    later = {
        vault.add(
            capture.observation(
                f"{tree} forest stream",
                tags=[tree],
                uses=["create"],
                occurred_at="2026-01-02T12:00:00Z",
            )
        ): tree
        for tree in ("birch", "pine")
    }
    model = PersonalModel(vault.records())
    cue = "forest stream"
    baseline = model.candidates(cue, "create", allowed_ids=set(later), use_reactions=False)
    ranked = model.candidates(cue, "create", allowed_ids=set(later))
    assert baseline[0]["score"] == pytest.approx(baseline[1]["score"])
    assert ranked[0]["score"] > ranked[1]["score"]
    assert later[ranked[0]["id"]] == preferred
    assert grounded_brief(cue, ranked[:1])["scene"]["controls"]["tree"] == preferred


def test_public_stop_blocks_save_before_desktop_observes_veto(participant, camera, monkeypatch):
    app, path = participant
    control = _PublicStop("image")
    monkeypatch.setattr(field_capture, "BystanderControl", lambda _mode: control)
    monkeypatch.setattr(field_capture, "perf_counter", lambda: 10_000.25)
    pane = _prepare(app, bystander=True)
    _start(app, pane)
    assert pane.mark_reaction("negative")
    pane.setup.stop_button.invoke()
    _wait(app.root, lambda: pane.review.save_button.instate(["!disabled"]), "private review")
    assert _contents(pane.review.description) == _sample(0)["description"]
    assert pane.review.reaction.get() == "negative"
    pane.review.permissions["recall"].set(True)

    control.press()
    # Deliberately invoke Save before pumping the scheduled veto check.
    pane.review.save_button.invoke()
    assert not _contents(pane.review.description)
    assert pane.review.save_button.instate(["disabled"])
    _wait(app.root, lambda: pane.job is None, "public veto cleanup")
    assert "Pending observations were discarded." in app.session.status.get()
    assert control.phases[-2:] == ["capturing", "review"] and control.closed
    with Vault.open(path, "owner") as reopened:
        assert not reopened.records()


def test_desktop_split_carries_redaction_and_grants_to_independent_drafts(participant, camera):
    app, path = participant
    pane = _prepare(app, grouped=True)
    _start(app, pane)
    pane.setup.stop_button.invoke()
    review = pane.review
    _wait(app.root, lambda: review.split_button.instate(["!disabled"]), "grouped review")
    assert review.details.get().startswith("Samples 1 to 2")
    assert "palette" in _contents(review.features)
    assert _contents(review.source) == _sample(1)["description"]
    assert not app.session.vault.records()

    review.clear_features_button.invoke()
    review.permissions["create"].set(True)
    review.split_button.invoke()

    assert review.details.get().startswith("Sample 1")
    assert _contents(review.description) == _sample(0)["description"]
    assert not _contents(review.features)
    assert not review.permissions["recall"].get() and review.permissions["create"].get()
    assert not app.session.vault.records()
    review.save_button.invoke()
    assert review.details.get().startswith("Sample 2")
    assert _contents(review.description) == _sample(1)["description"]
    assert not _contents(review.features)
    assert not review.permissions["recall"].get() and review.permissions["create"].get()
    review.discard_button.invoke()

    _wait(app.root, lambda: pane.job is None, "session after split review")
    with Vault.open(path, "owner") as reopened:
        (saved,) = reopened.records()
        assert saved["description"] == _sample(0)["description"]
        assert saved["occurred_at"] == _sample(0)["occurred_at"]
        assert saved["features"] == {} and saved["uses"] == ["create"]


def test_lock_discards_received_and_late_drafts_while_sensor_releases(participant, camera):
    app, path = participant
    pane = _prepare(app)
    _start(app, pane)
    job = pane.job
    app.lock()
    assert app.session is None and app.gate.winfo_exists()
    assert app._retired_field_job is job
    assert not pane.winfo_exists()
    _wait(app.root, lambda: app._retired_field_job is None, "retired sensor worker")
    assert job.finished and not job.events()

    app.password.set("owner")
    app.unlock(False)
    assert not app.session.tree.get_children()
    assert not _contents(app.session.field_session.review.description)
    assert app.session.field_session.review.save_button.instate(["disabled"])
    with Vault.open(path, "owner") as reopened:
        assert not reopened.records()
