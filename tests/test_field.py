import argparse
import io
import sys
import time
import wave
from contextlib import ExitStack
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from aitwin import capture, field
from aitwin.vault import Vault


def _synthetic_image():
    with io.BytesIO() as out:
        Image.new("RGB", (4, 4), "#236523").save(out, format="PNG")
        return out.getvalue()


class _Clock:
    def __init__(self):
        self.now = 47.0

    def __call__(self):
        return self.now

    def wait(self, delay):
        self.now += delay
        return False

    def is_set(self):
        return False


def _synthetic_worker(plan, sender, stop):
    class Devices:
        def sample(self, _stop, _deadline, start):
            return _synthetic_image(), None, {"camera_read_return_s": time.perf_counter() - start}

    reason = field._sample_slots(plan, Devices(), sender.send, stop)
    sender.send(("end", reason))
    sender.close()


def _blocked_worker(_plan, sender, _stop):
    sender.send(("ready", time.perf_counter()))
    sender.send(("slot", 0, {"status": "started"}))
    time.sleep(20)


def test_delayed_slots_are_reported_without_bursts():
    clock = _Clock()

    class Devices:
        calls = 0

        def sample(self, stop, deadline, start):
            self.calls += 1
            if self.calls == 1:
                clock.now += 2.5
            return _synthetic_image(), None, {}

    events = []
    reason = field._sample_slots(
        field.SessionPlan("image", 4, 1), Devices(), events.append, clock, clock
    )
    assert reason == "finished schedule"
    assert [(e[1], e[2]["status"]) for e in events if e[0] == "draft"] == [
        (0, "completed"),
        (2, "completed"),
        (3, "completed"),
    ]
    missed = [e for e in events if e[0] == "slot" and e[2]["status"] == "missed"]
    assert len(missed) == 1 and missed[0][1] == 1
    assert events[-1][3]["features"]["palette"] == ["#236523"]
    # A late frame remains reviewable without inheriting a live mark.
    windows = {
        event[1]: event[2].get("_reaction_window") for event in events if event[0] == "draft"
    }
    assert windows == {0: None, 2: (49.5, 50.0), 3: (50.0, 51.0)}


def test_supervisor_returns_only_descriptors_and_reaps_blocked_driver():
    windows = {}
    drafts, report = field.collect(
        field.SessionPlan("image", 0.35, 0.2), worker=_synthetic_worker, reaction_windows=windows
    )
    assert report["completed"] == 2 and report["worker_exit_code"] == 0
    assert set(windows) == {0, 1}
    assert all("_reaction_window" not in slot for slot in report["slots"])
    assert report["reason"] == "finished schedule"
    assert [draft["modality"] for draft in drafts] == ["image", "image"]
    assert all(draft["uses"] == [] for draft in drafts)
    drafts, report = field.collect(field.SessionPlan("image", 0.1, 1), worker=_blocked_worker)
    assert drafts == [] and report["reason"] == "session deadline"
    assert report["worker_exit_code"] != 0 and report["slots"][0]["status"] == "incomplete"


def test_owner_stop_rejects_a_draft_received_after_the_pipe_poll_begins(monkeypatch):
    stopped = Event()
    earlier = capture.observation("Accepted before Stop", modality="image")
    later = capture.observation("Arrived after Stop", modality="image")
    messages = [
        ("ready", time.perf_counter()),
        ("draft", 0, {"status": "completed"}, earlier),
        ("draft", 1, {"status": "completed"}, later),
    ]

    def poll(_timeout):
        if len(messages) == 1:
            stopped.set()
        return bool(messages)

    def close():
        pass

    receiver = SimpleNamespace(poll=poll, recv=lambda: messages.pop(0), close=close)
    process = SimpleNamespace(
        start=close, join=lambda _timeout: None, is_alive=lambda: False, exitcode=0, close=close
    )
    context = SimpleNamespace(
        Pipe=lambda **_: (receiver, SimpleNamespace(close=close)),
        Event=Event,
        Process=lambda **_: process,
    )
    monkeypatch.setattr(field.mp, "get_context", lambda _: context)

    drafts, report = field.collect(field.SessionPlan("image", 30, 5), stopped=stopped.is_set)

    assert stopped.is_set() and not messages
    assert drafts == [earlier] and report["completed"] == 1
    assert report["reason"] == "participant stopped"
    assert [slot["status"] for slot in report["slots"][:2]] == ["completed", "unattempted"]


def test_participant_interrupt_closes_worker(monkeypatch):
    real = field.time.perf_counter
    calls = 0

    def interrupted():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt
        return real()

    monkeypatch.setattr(field.time, "perf_counter", interrupted)
    drafts, report = field.collect(field.SessionPlan("image", 10, 1), worker=_blocked_worker)
    assert report["reason"] == "participant stopped" and report["worker_exit_code"] is not None
    assert not drafts


@pytest.mark.parametrize("mode", ["image", "audio", "paired"])
def test_selected_devices_open_once_per_session_and_return_expected_data(mode, monkeypatch):
    events = []

    class Camera:
        def __init__(self, index):
            assert index == 3
            events.append("camera open")

        def isOpened(self):
            return True

        def set(self, *_args):
            return False

        def read(self):
            return True, np.zeros((4, 4, 3), dtype=np.uint8)

        def release(self):
            events.append("camera release")

    class Microphone:
        def __init__(self, **kwargs):
            assert kwargs["device"] == 2
            self.callback = kwargs["callback"]
            events.append("mic open")

        def start(self):
            events.append("mic start")
            self.callback(bytes(1600), 800, None, SimpleNamespace(input_overflow=False))

        def abort(self):
            events.append("mic abort")

        def close(self):
            events.append("mic close")

    monkeypatch.setitem(
        sys.modules, "cv2", SimpleNamespace(VideoCapture=Camera, CAP_PROP_BUFFERSIZE=1)
    )
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(
            RawInputStream=Microphone, query_devices=lambda **kw: {"default_samplerate": 16000}
        ),
    )
    plan = field.SessionPlan(mode, 1, 0.2, 0.05, camera=3, microphone=2)
    with ExitStack() as stack:
        devices = field._Devices(plan, stack)
        for _ in range(2):
            image, audio, timing = devices.sample(
                Event(), time.perf_counter() + 1, time.perf_counter()
            )
            draft = field._encode(plan, image, audio)
            assert (
                draft["modality"]
                == {"image": "image", "audio": "audio", "paired": "episode"}[mode]
            )
            assert ("mic_clip_collected_s" in timing) == (mode != "image")
            assert ("camera_read_return_s" in timing) == (mode != "audio")
    assert events.count("camera open") == events.count("camera release") == int(mode != "audio")
    assert events.count("mic open") == events.count("mic close") == int(mode != "image")
    assert events.count("mic start") == events.count("mic abort") == 2 * int(mode != "image")


def test_audio_overflow_drops_slot_and_releases_stream(monkeypatch):
    events = []

    class Broken:
        def __init__(self, **kwargs):
            self.callback = kwargs["callback"]

        def start(self):
            self.callback(bytes(1600), 800, None, SimpleNamespace(input_overflow=True))

        def abort(self):
            events.append("abort")

        def close(self):
            events.append("close")

    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(
            RawInputStream=Broken, query_devices=lambda **kw: {"default_samplerate": 16000}
        ),
    )
    plan = field.SessionPlan("audio", 1, 1, 0.05)
    captured = []
    clock = _Clock()
    with ExitStack() as stack:
        devices = field._Devices(plan, stack)
        field._sample_slots(plan, devices, captured.append, clock, clock)
    assert events == ["abort", "close"]
    assert captured[-1][2]["status"] == "failed"
    assert "overflow" in captured[-1][2]["reason"]
    assert not any(e[0] == "draft" for e in captured)


def test_explicit_start_and_selected_review(tmp_path, monkeypatch):
    parser = argparse.ArgumentParser()
    field.add_arguments(parser)
    args = parser.parse_args(
        [
            "--mode",
            "image",
            "--duration-seconds",
            "3",
            "--interval-seconds",
            "1",
            "--use",
            "recall",
        ]
    )
    opened = []

    def synthetic(plan, **_kwargs):
        opened.append(plan)
        return [field._encode(plan, _synthetic_image(), None) for _ in range(3)], {
            "completed": 3,
            "slots": [{"status": "completed"} for _ in range(3)],
        }

    monkeypatch.setattr(field, "collect", synthetic)
    answers = iter(["", "START", "", "e", "remembered stream", "c", "s", "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    with Vault.create(tmp_path / "trial.db", "owner") as vault:
        assert field.review_session(args, vault)["reason"] == "start declined"
        assert not opened
        result = field.review_session(args, vault)
        (item,) = vault.records()
        assert result["saved_ids"] == [item["id"]] and len(opened) == 1
        assert item["description"] == "remembered stream"
        assert item["features"] == {} and item["uses"] == ["recall"]


@pytest.mark.parametrize(
    "plan",
    [
        field.SessionPlan("audio", 1, 1, 3),
        field.SessionPlan("image", 1, 0.001),
        field.SessionPlan("paired", float("inf"), 1),
        field.SessionPlan("audio", 2, 1, 0),
        field.SessionPlan("image", 1, 1, audio_memory=True),
    ],
)
def test_unbounded_or_overlapping_requests_fail_before_open(plan):
    with pytest.raises(ValueError):
        plan.offsets()


def test_review_groups_before_persistence_and_splits_across_missed_slots(tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    parser = argparse.ArgumentParser()
    field.add_arguments(parser)
    args = parser.parse_args(
        [
            "--mode",
            "image",
            "--duration-seconds",
            "4",
            "--interval-seconds",
            "1",
            "--episodes",
            "--visual-memory",
        ]
    )

    def collect(plan, **_kwargs):
        drafts = [field._encode(plan, _synthetic_image(), None) for _ in range(3)]
        for index, draft in zip((0, 1, 3), drafts, strict=True):
            draft["occurred_at"] = (
                datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=index)
            ).isoformat()
        return drafts, {
            "slots": [{"status": s} for s in ("completed", "completed", "failed", "completed")]
        }

    monkeypatch.setattr(field, "collect", collect)
    answers = iter(
        ["START", "e", "My forest", "r", "positive", "t", "birch, snow", "u", "create", "s", "n"]
    )
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    with Vault.create(tmp_path / "episodes.db", "owner") as vault:
        report = field.review_session(args, vault)
        (row,) = vault.records()
    assert row["description"] == "My forest" and row["reaction"] == "positive"
    assert row["tags"] == ["birch", "snow"] and row["uses"] == ["create"]
    assert row["features"]["visual_memory"]["version"] == 1
    assert report["episode_count"] == 2 and report["saved_ids"] == [row["id"]]
    assert [s.get("saved_id") for s in report["slots"]] == [row["id"], row["id"], None, None]


def test_field_audio_summary_survives_review_without_raw_sound(tmp_path, monkeypatch):
    parser = argparse.ArgumentParser()
    field.add_arguments(parser)
    args = parser.parse_args(
        "--mode audio --duration-seconds 1 --interval-seconds 1 --clip-seconds 0.25 "
        "--episodes --audio-memory --use recall".split()
    )
    rate = 16000
    waveform = (1800 * np.sin(2 * np.pi * 1250 * np.arange(rate // 4) / rate)).astype("<i2")
    with io.BytesIO() as audio:
        with wave.open(audio, "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", ""))
            stream.writeframes(waveform.tobytes())
        payload = audio.getvalue()

    def collect(plan, **_kwargs):
        draft = field._encode(plan, None, payload)
        return [draft], {"slots": [{"status": "completed"}]}

    monkeypatch.setattr(field, "collect", collect)
    answers = iter(["START", "s"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    path = tmp_path / "audio-session.vault"
    with Vault.create(path, "owner") as vault:
        report = field.review_session(args, vault)
        (record,) = vault.records()
    assert report["saved_ids"] == [record["id"]]
    assert record["uses"] == ["recall"]
    assert record["features"]["audio_memory"]["version"] == 1
    assert set(record["features"]) == {"audio_memory", "duration_seconds", "rms_dbfs", "episode"}
    assert payload[44:244] not in path.read_bytes()
