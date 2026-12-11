import os
import threading
import time
from datetime import timedelta
from functools import partial

import pytest

from aitwin import capture, field


def _recovery_worker(plan, pipe, stop, window, *, failure):
    pipe.send(("ready", window.start, window.origin))

    def save_draft(index):
        offset = plan.offsets()[index]
        draft = capture.observation(
            f"Synthetic sample {index}",
            occurred_at=(window.origin + timedelta(seconds=offset)).isoformat(),
        )
        pipe.send(("draft", index, {"status": "completed"}, draft))

    try:
        if window.first_slot == 0:
            save_draft(0)
            pipe.send(("slot", 1, {"status": "started"}))
            if failure == "lost":
                pipe.send(
                    (
                        "slot",
                        1,
                        {"status": "failed", "reason": "Lost camera", "device_lost": True},
                    )
                )
                pipe.send(("end", "Lost camera", "device unavailable"))
                return
            if failure == "crash":
                os._exit(87)
            if failure == "stall":
                time.sleep(30)
                return
            pipe.send(("slot", 1, {"status": "encoding"}))
            if stop.wait(1.3):
                return
            save_draft(1)
        else:
            offset = plan.offsets()[window.first_slot]
            if stop.wait(max(0, window.start + offset - time.perf_counter())):
                return
            save_draft(window.first_slot)
        pipe.send(("end", "finished schedule"))
    finally:
        pipe.close()


@pytest.mark.parametrize(
    ("failure", "reason", "status"),
    [
        ("lost", "device unavailable", "failed"),
        ("crash", "worker exited", "incomplete"),
        ("stall", "sensor read stalled", "incomplete"),
    ],
)
def test_owner_can_recover_after_loss_crash_or_native_stall(failure, reason, status):
    decisions = []
    plan = field.SessionPlan("image", 6, 0.5, recover=True)

    def approve(problem):
        decisions.append(problem)
        # Device replacement takes long enough to leave a real gap on the original clock.
        time.sleep(0.9)
        return True

    drafts, report = field.collect(
        plan, worker=partial(_recovery_worker, failure=failure), reconnect=approve
    )
    assert decisions == [reason]
    assert report["reason"] == "finished schedule" and report["completed"] == 2
    first, second = report["attempts"]
    recovered = second["first_slot"]
    assert first["first_slot"] == 0 and recovered >= 2
    assert report["slots"][1]["status"] == status
    assert report["slots"][recovered]["status"] == "completed"
    if failure == "stall":
        assert first["worker_exit_code"] != 0
        assert all(s["status"] == "missed" for s in report["slots"][2:recovered])
    assert [d["description"] for d in drafts] == [
        "Synthetic sample 0",
        f"Synthetic sample {recovered}",
    ]
    start, later = (field.datetime.fromisoformat(d["occurred_at"]) for d in drafts)
    assert (later - start).total_seconds() == plan.offsets()[recovered]
    assert all(d["uses"] == [] for d in drafts)


def test_declining_recovery_keeps_already_delivered_drafts_for_review():
    drafts, report = field.collect(
        field.SessionPlan("image", 5, 0.5, recover=True),
        worker=partial(_recovery_worker, failure="lost"),
        reconnect=lambda _: False,
    )
    assert len(drafts) == 1 and report["completed"] == 1
    assert report["reason"] == "reconnection declined"
    assert len(report["attempts"]) == 1


def test_veto_at_reconnection_prompt_discards_delivered_drafts():
    veto = threading.Event()

    def confirm_after_veto(_):
        veto.set()
        return True

    drafts, report = field.collect(
        field.SessionPlan("image", 5, 0.5, recover=True),
        worker=partial(_recovery_worker, failure="crash"),
        reconnect=confirm_after_veto,
        vetoed=veto.is_set,
    )
    assert drafts == [] and report["reason"] == "bystander veto"
    assert report["slots"][0]["status"] == "retracted"
    assert len(report["attempts"]) == 1


def test_slow_encoding_does_not_trigger_sensor_recovery():
    drafts, report = field.collect(
        field.SessionPlan("image", 5, 0.5, recover=True),
        worker=partial(_recovery_worker, failure="slow encoding"),
        reconnect=lambda _: pytest.fail("Recovery triggered by slow encoding"),
    )
    assert len(drafts) == 2 and report["reason"] == "finished schedule"
    assert len(report["attempts"]) == 1


def test_reconnection_prompt_identifies_the_selected_devices(monkeypatch, capsys):
    plan = field.SessionPlan("paired", 10, 2, camera=2, microphone=9, recover=True)
    phases = []

    class Control:
        def set_phase(self, phase):
            phases.append(phase)

    monkeypatch.setattr("builtins.input", lambda _: "RECONNECT")
    assert field._confirm_reconnection(plan, "device unavailable", Control())
    assert phases == ["reconnecting", "capturing"]
    text = capsys.readouterr().out
    assert "camera index 2" in text and "microphone (9)" in text
