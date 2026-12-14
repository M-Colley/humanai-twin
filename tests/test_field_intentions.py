"""Session reminders use private drafts and respect capture and disclosure gates."""

import argparse
import io
import threading
import time
import wave
from datetime import UTC, datetime, timedelta
from functools import partial

import numpy as np
import pytest
from PIL import Image

from aitwin import capture, field, field_aria, field_control, intentions
from aitwin.vault import Vault

MESSAGE = "Return the borrowed recorder"


def _args(*extra):
    parser = argparse.ArgumentParser()
    field.add_arguments(parser)
    return parser.parse_args(
        [
            "--mode",
            "image",
            "--duration-seconds",
            "2",
            "--interval-seconds",
            "1",
            "--visual-memory",
            "--check-reminders",
            *extra,
        ]
    )


def _draft():
    with io.BytesIO() as file:
        Image.new("RGB", (16, 16), "#298644").save(file, format="PNG")
        return capture.encode_image(file, visual_memory=True)


def _plant(vault, **more):
    uid = vault.add({**_draft(), "uses": ["recall"]})
    options = dict(text=MESSAGE, mode="image", targets=[uid], **more)
    preview = intentions.plan(vault, **options)
    identifier = intentions.save(vault, confirm=preview["preview_id"], **options)
    return uid, identifier


def _worker(plan, pipe, stop):
    pipe.send(("ready", time.perf_counter()))
    for i in range(2):
        pipe.send(("draft", i, {"status": "completed"}, _draft()))
    pipe.send(("end", "finished schedule"))
    pipe.close()


def _answer(monkeypatch, *answers):
    responses = iter(answers)

    def answer(prompt):
        value = next(responses)
        return value() if callable(value) else value

    monkeypatch.setattr("builtins.input", answer)


@pytest.fixture
def session(tmp_path, monkeypatch):
    with Vault.create(tmp_path / "private.db", "owner") as vault:
        uid, rid = _plant(vault)
        monkeypatch.setattr(field, "collect", partial(field.collect, worker=_worker))
        yield vault, uid, rid


def test_requires_explicit_selection_before_start():
    args = _args()
    args.visual_memory = False
    with pytest.raises(ValueError, match="--visual-memory"):
        field.session_plan(args)


def test_paired_session_requires_both_summaries(tmp_path, monkeypatch, capsys):
    args = _args("--mode", "paired", "--audio-memory", "--clip-seconds", "0.2")
    plan = field.session_plan(args)

    def paired(frequency):
        frame, sound = io.BytesIO(), io.BytesIO()
        Image.new("RGB", (24, 24), "skyblue").save(frame, format="PNG")
        samples = np.sin(2 * np.pi * frequency * np.arange(3200) / 16000)
        with wave.open(sound, "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes((samples * 4000).astype("<i2").tobytes())
        return field._encode(plan, frame.getvalue(), sound.getvalue())

    def supervise(_plan, *, on_draft, progress, **kwargs):
        samples = [paired(1250), paired(275)]
        on_draft(samples[0])
        progress("Different sound checked")
        on_draft(samples[1])
        progress("Same sound checked")
        return samples, {"completed": 2, "slots": [{"status": "completed"} for _ in samples]}

    monkeypatch.setattr(field, "collect", supervise)
    _answer(monkeypatch, "START", "SHOW", "q")
    with Vault.create(tmp_path / "paired.vault", "owner") as vault:
        uid = vault.add({**paired(250), "uses": ["recall"]})
        kwargs = dict(text=MESSAGE, mode="paired", targets=[uid])
        intentions.save(vault, confirm=intentions.plan(vault, **kwargs)["preview_id"], **kwargs)
        result = field.review_session(args, vault)
        assert not result["saved_ids"] and len(vault.records()) == 2
    output = capsys.readouterr().out
    assert (
        output.index("Different sound checked")
        < output.index("Private reminder available")
        < output.index("Same sound checked")
    )
    assert output.count(MESSAGE) == 1


@pytest.mark.parametrize("choice", ["", "SHOW"])
def test_worker_matches_once_and_asks_after_stop(session, monkeypatch, capsys, choice):
    vault, uid, rid = session
    before = vault.records()
    _answer(monkeypatch, "START", choice, "q")
    report = field.review_session(_args(), vault)
    output = capsys.readouterr().out
    assert output.count("Private reminder available") == 1
    assert output.index("Private reminder available") < output.index("Capture stopped.")
    assert output.index("Capture stopped.") < output.index("Type SHOW")
    assert output.count(MESSAGE) == int(choice == "SHOW")
    assert report["completed"] == 2 and not report["saved_ids"] and vault.records() == before
    for private in (uid, rid, MESSAGE, "reminder"):
        assert private not in str(report)


def test_default_capture_does_not_read_reminders(session, monkeypatch, capsys):
    monkeypatch.setattr(intentions, "Watcher", lambda _: pytest.fail("opened reminders"))
    args = _args()
    args.check_reminders = False
    _answer(monkeypatch, "START", "q")
    assert field.review_session(args, session[0])["completed"] == 2
    assert "reminder" not in capsys.readouterr().out.lower()


def test_owner_can_decline_before_loading_any_reminders(monkeypatch):
    _answer(monkeypatch, "")
    assert field.review_session(_args(), None)["reason"] == "start declined"


def test_changed_vault_while_awaiting_text_blocks_disclosure(session, monkeypatch, capsys):
    vault, uid, _ = session

    def withdraw():
        assert vault.forget(uid)
        return "SHOW"

    _answer(monkeypatch, "START", withdraw, "q")
    result = field.review_session(_args(), vault)
    assert result["completed"] == 2
    output = capsys.readouterr().out
    assert "Type SHOW" in output and MESSAGE not in output


def test_bystander_veto_at_reveal_discards_pending_drafts(session, monkeypatch, capsys):
    class Control(field_control.BystanderControl):
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self._latch()

        def vetoed(self):
            return self._stop.is_set()

        def set_phase(self, _phase):
            self.check()

    control = Control()

    def veto():
        control._latch()
        return "SHOW"

    _answer(monkeypatch, "START", veto)
    vault, _, _ = session
    before = vault.records()
    result = field._run_session(_args(), vault, field.session_plan(_args()), 2, control)
    assert result["reason"] == "bystander veto" and result["completed"] == 0
    assert vault.records() == before
    output = capsys.readouterr().out
    assert (
        "Type SHOW" in output and MESSAGE not in output and "Observed image colors" not in output
    )


def test_expiry_while_owner_is_deciding_to_reveal(tmp_path, monkeypatch, capsys):
    with Vault.create(tmp_path / "expiry.vault", "owner") as vault:
        end = datetime.now(UTC) + timedelta(days=1)
        _plant(vault, expires_at=end.isoformat())

        def late():
            monkeypatch.setattr(intentions, "_now", lambda: end)
            return "SHOW"

        _answer(monkeypatch, "START", late, "q")
        monkeypatch.setattr(field, "collect", partial(field.collect, worker=_worker))
        field.review_session(_args(), vault)
    output = capsys.readouterr().out
    assert "Type SHOW" in output and MESSAGE not in output


def test_changed_source_during_match_blocks_even_first_notice(session, monkeypatch, capsys):
    vault, uid, _ = session
    original = intentions.Watcher.check_draft

    def revoke(self, draft):
        result = original(self, draft)
        assert result["matches"]
        vault.forget(uid)
        return result

    monkeypatch.setattr(intentions.Watcher, "check_draft", revoke)
    _answer(monkeypatch, "START", "q")
    assert field.review_session(_args(), vault)["completed"] == 2
    output = capsys.readouterr().out
    assert "checking stopped" in output
    assert "Private reminder available" not in output and "Type SHOW" not in output


def _stall(plan, pipe, stop):
    draft = _draft()
    pipe.send(("ready", time.perf_counter()))
    pipe.send(("draft", 0, {"status": "completed"}, draft))
    stop.wait(15)
    pipe.close()


def test_supervisor_reaps_stalled_sensor_during_slow_matching(session, monkeypatch):
    vault, _, _ = session
    closed = threading.Event()
    collect = field.collect.func

    def supervise(plan, **options):
        result = collect(plan, worker=_stall, **options)
        closed.set()
        return result

    original = intentions.Watcher.check_draft

    def slow(self, draft):
        assert closed.wait(5), "The vault check stalled the sensor supervisor."
        return original(self, draft)

    monkeypatch.setattr(field, "collect", supervise)
    monkeypatch.setattr(intentions.Watcher, "check_draft", slow)
    _answer(monkeypatch, "START", "", "q")
    args = _args("--duration-seconds", "0.3")
    report = field.review_session(args, vault)
    assert report["reason"] == "session deadline" and report["worker_exit_code"] is not None


def test_reconnection_runs_in_owner_thread_and_does_not_repeat_notice(
    session, monkeypatch, capsys
):
    vault, _, _ = session
    main = threading.current_thread()

    def supervise(plan, *, on_draft, reconnect, **kwargs):
        assert threading.current_thread() != main
        samples = [_draft(), _draft()]
        on_draft(samples[0])
        assert reconnect("device unavailable")
        on_draft(samples[1])
        return samples, {"completed": 2, "slots": [{"status": "completed"} for _ in samples]}

    def reconnect():
        assert threading.current_thread() == main
        return "RECONNECT"

    monkeypatch.setattr(field, "collect", supervise)
    _answer(monkeypatch, "START", reconnect, "SHOW", "q")
    result = field.review_session(_args("--recover-devices"), vault)
    assert result["completed"] == 2
    output = capsys.readouterr().out
    assert output.count("Private reminder available") == 1 and output.count(MESSAGE) == 1


def test_interrupt_while_invited_to_reveal_quits_without_text(session, monkeypatch, capsys):
    def stop():
        raise KeyboardInterrupt

    _answer(monkeypatch, "START", stop)
    result = field.review_session(_args(), session[0])
    assert result["quit"] and result["saved_ids"] == []
    output = capsys.readouterr().out
    assert "Type SHOW" in output and MESSAGE not in output


@pytest.mark.parametrize("status", ["live_stop_unconfirmed", "live_stopped"])
def test_aria_has_no_notification_without_confirmed_stop(session, monkeypatch, capsys, status):
    vault, _, _ = session

    def collect(plan, **options):
        assert "on_draft" not in options
        return [_draft()], {
            "aria_source_status": status,
            "completed": 1,
            "slots": [{"status": "completed", "rgb_offset_ns": 0}],
        }

    monkeypatch.setattr(field, "collect", collect)
    _answer(monkeypatch, "START", "SHOW", "q")
    plan = field.SessionPlan(
        "paired", 3, 2, visual_memory=True, aria=field_aria.AriaSource(serial="test")
    )
    field._run_session(_args(), vault, plan, 1)
    output = capsys.readouterr().out
    if status == "live_stopped":
        assert output.index("streaming stopped") < output.index("Private reminder available")
        assert MESSAGE in output
    else:
        assert "Private reminder available" not in output and MESSAGE not in output


def test_aria_replay_source_checked_again_before_revealing_text(
    session, monkeypatch, capsys, tmp_path
):
    vault, _, _ = session
    recording = tmp_path / "recording.vrs"
    recording.write_bytes(b"synthetic")

    def collect(plan, **options):
        return [_draft()], {
            "completed": 1,
            "slots": [{"status": "completed", "rgb_offset_ns": 0}],
        }

    def change():
        recording.write_bytes(b"other recording")
        return "SHOW"

    monkeypatch.setattr(field, "collect", collect)
    _answer(monkeypatch, "START", change, "q")
    plan = field.SessionPlan(
        "paired", 3, 2, visual_memory=True, aria=field_aria.AriaSource(replay=recording)
    )
    with pytest.raises(ValueError, match="changed"):
        field._run_session(_args(), vault, plan, 1)
    output = capsys.readouterr().out
    assert (
        "Type SHOW" in output and MESSAGE not in output and "Observed image colors" not in output
    )
