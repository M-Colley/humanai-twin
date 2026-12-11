import argparse
import threading
import time
from types import SimpleNamespace

import pytest

from aitwin import episodes, field, field_control
from aitwin.vault import Vault


def _args(*extra):
    parser = argparse.ArgumentParser()
    field.add_arguments(parser)
    return parser.parse_args(
        [
            "--mode",
            "image",
            "--duration-seconds",
            "3",
            "--interval-seconds",
            "1",
            "--bystander-control",
            *extra,
        ]
    )


class _Control(field_control.BystanderControl):
    """Use the production admission lock with a simulated visible control."""

    def __init__(self):
        super().__init__()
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


@pytest.fixture
def control(monkeypatch):
    instance = _Control()

    def open_control(*, mode):
        assert mode == "image"
        return instance

    monkeypatch.setattr(field_control, "BystanderControl", open_control)
    return instance


def _draft(index):
    return {
        "description": "Private sample",
        "occurred_at": f"2026-01-01T12:00:0{index}+00:00",
        "modality": "image",
        "features": {"palette": ["#224466"]},
        "source": "camera",
        "reaction": "unspecified",
        "uses": [],
        "tags": [],
    }


@pytest.fixture
def samples(monkeypatch):
    pending = [_draft(i) for i in range(3)]

    def collect(_plan, **_kwargs):
        return pending, {
            "completed": len(pending),
            "slots": [{"status": "completed"} for _ in pending],
        }

    monkeypatch.setattr(field, "collect", collect)
    return pending


def _worker_finishes_encoding_after_stop(_plan, pipe, stop):
    pipe.send(("ready", time.perf_counter()))
    pipe.send(("draft", 0, {"status": "completed"}, _draft(0)))
    pipe.send(("slot", 1, {"status": "started"}))
    stop.wait(12)
    # A native encoder may finish after the supervisor has stopped polling.
    pipe.send(("draft", 1, {"status": "completed"}, _draft(1)))
    pipe.close()


def test_veto_reaps_worker_and_drops_received_and_inflight_samples():
    event = threading.Event()
    plan = field.SessionPlan("image", 10, 1)
    drafts, report = field.collect(
        plan,
        worker=_worker_finishes_encoding_after_stop,
        vetoed=event.is_set,
        progress=lambda message: event.set() if "1/10 completed" in message else None,
    )
    assert not drafts and report["completed"] == 0
    assert report["reason"] == "bystander veto"
    # Under load the supervisor can legitimately terminate the worker after its stop deadline.
    assert report["worker_exit_code"] is not None
    assert report["slots"][0]["status"] == "retracted"
    assert all(slot["status"] != "completed" for slot in report["slots"])


def test_veto_while_waiting_for_start_never_opens_devices(monkeypatch, control):
    monkeypatch.setattr(field, "collect", lambda *_a, **_kw: pytest.fail("opened devices"))

    def start(_prompt):
        control.press()
        return "START"

    monkeypatch.setattr("builtins.input", start)
    assert field.review_session(_args(), None) == {"reason": "bystander veto", "saved_ids": []}
    assert control.phases == ["ready"] and control.closed


def test_control_loss_after_capture_prevents_first_presentation(
    tmp_path, monkeypatch, control, samples, capsys
):
    set_phase = control.set_phase

    def lose_panel(phase):
        if phase == "review":
            control.press()
        set_phase(phase)

    monkeypatch.setattr(control, "set_phase", lose_panel)
    monkeypatch.setattr("builtins.input", lambda _: "START")
    path = tmp_path / "private.db"
    with Vault.create(path, "owner") as vault:
        report = field.review_session(_args("--episodes"), vault)
    assert "Private sample" not in capsys.readouterr().out
    assert samples == [] and report["completed"] == 0 and not report["saved_ids"]
    with Vault.open(path, "owner") as vault:
        assert vault.records() == []


@pytest.mark.parametrize("response", ["s", "x", "e"])
def test_veto_during_owner_prompt_prevents_save_and_new_disclosure(
    tmp_path, monkeypatch, control, samples, capsys, response
):
    prompted = threading.Event()
    stopped = threading.Event()

    def press_while_blocked():
        if prompted.wait(5):
            control.press()
            stopped.set()

    def answer(prompt):
        if "START" in prompt:
            return "START"
        assert prompt.startswith("Save /")
        prompted.set()
        assert stopped.wait(5)
        return response

    monkeypatch.setattr("builtins.input", answer)
    path = tmp_path / "private.db"
    with Vault.create(path, "owner") as vault:
        visitor = threading.Thread(target=press_while_blocked)
        visitor.start()
        try:
            report = field.review_session(_args("--episodes"), vault)
        finally:
            visitor.join(6)
    assert not visitor.is_alive()
    assert control.phases == ["ready", "capturing", "review"] and control.closed
    assert samples == [] and report["completed"] == 0 and report["quit"]
    assert report["reason"] == "bystander veto" and report["saved_ids"] == []
    assert [s["status"] for s in report["slots"]] == ["retracted"] * 3
    assert '"original"' not in capsys.readouterr().out
    with Vault.open(path, "owner") as vault:
        assert vault.records() == []


def test_veto_between_owner_answer_and_commit_preserves_only_earlier_save(
    tmp_path, monkeypatch, control, samples
):
    choices = iter(["START", "s", "s"])
    monkeypatch.setattr("builtins.input", lambda _: next(choices))
    original = episodes._review_choice
    approvals = []

    def choose(*args):
        response = original(*args)
        approvals.append(response)
        if len(approvals) == 2:
            control.press()
        return response

    monkeypatch.setattr(episodes, "_review_choice", choose)
    path = tmp_path / "private.db"
    with Vault.create(path, "owner") as vault:
        report = field.review_session(_args(), vault)
    assert report["quit"] and report["completed"] == 1 and samples == []
    with Vault.open(path, "owner") as vault:
        (saved,) = vault.records()
        assert saved["occurred_at"] == _draft(0)["occurred_at"]
        assert report["slot_ids"] == {0: saved["id"]} and report["saved_ids"] == [saved["id"]]
    assert [s["status"] for s in report["slots"]] == ["completed", "retracted", "retracted"]


def test_veto_during_an_admitted_episode_write_preserves_that_write(
    tmp_path, monkeypatch, control, samples
):
    # Saving just the first split piece must leave both queued samples retractable.
    choices = iter(["START", "x", "1", "s"])
    monkeypatch.setattr("builtins.input", lambda _: next(choices))
    admitted = threading.Event()
    stopped = threading.Event()
    add = Vault.add

    def slow_add(vault, draft):
        admitted.set()
        assert stopped.wait(5)
        return add(vault, draft)

    def press_while_saving():
        if admitted.wait(5):
            control.press()
            stopped.set()

    monkeypatch.setattr(Vault, "add", slow_add)
    path = tmp_path / "private.db"
    with Vault.create(path, "owner") as vault:
        visitor = threading.Thread(target=press_while_saving)
        visitor.start()
        try:
            report = field.review_session(_args("--episodes"), vault)
        finally:
            visitor.join(6)
    assert not visitor.is_alive()
    assert report["quit"] and report["completed"] == 1 and samples == []
    with Vault.open(path, "owner") as vault:
        (saved,) = vault.records()
        assert saved["features"]["episode"]["sample_count"] == 1
        assert report["slot_ids"] == {0: saved["id"]} and report["saved_ids"] == [saved["id"]]


def test_withdrawn_worker_skips_device_open(monkeypatch):
    stop = threading.Event()
    stop.set()
    events = []
    sender = SimpleNamespace(send=events.append, close=lambda: events.append("closed"))
    monkeypatch.setattr(field.signal, "signal", lambda *_: None)
    monkeypatch.setattr(field, "_Devices", lambda *_: pytest.fail("Opened a withdrawn device"))
    field._worker(field.SessionPlan("image", 1, 1), sender, stop)
    assert events == [("end", "participant stopped"), "closed"]


def test_withdrawn_encoding_never_sends_its_descriptor(monkeypatch):
    stop = threading.Event()
    events = []
    devices = SimpleNamespace(sample=lambda *_: (b"fixture", None, {}))

    def withdraw_while_encoding(*_):
        stop.set()
        return {"description": "pending descriptor"}

    monkeypatch.setattr(field, "_encode", withdraw_while_encoding)
    reason = field._sample_slots(field.SessionPlan("image", 1, 1), devices, events.append, stop)
    assert reason == "participant stopped" and [e[0] for e in events] == ["ready", "slot"]
