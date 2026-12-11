import sys
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from aitwin import field


class SlotClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def wait(self, duration):
        self.now += duration
        return False

    def is_set(self):
        return False


def test_partial_microphone_clip_cannot_consume_later_slots(monkeypatch):
    clock = SlotClock()
    monkeypatch.setattr(field.time, "perf_counter", clock)
    starts = []
    closed = []

    class Stream:
        active = True

        def __init__(self, **kwargs):
            self.callback = kwargs["callback"]

        def start(self):
            starts.append(clock())
            frames = 4 if len(starts) == 2 else 800
            value = len(starts).to_bytes(2, "little") * frames
            self.callback(value, frames, None, SimpleNamespace(input_overflow=False))

        def abort(self):
            pass

        def close(self):
            closed.append(True)

    sd = SimpleNamespace(
        RawInputStream=Stream, query_devices=lambda **_: {"default_samplerate": 16_000}
    )
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    plan = field.SessionPlan("audio", 3, 1, 0.05)
    events = []
    with ExitStack() as stack:
        devices = field._Devices(plan, stack)
        field._sample_slots(plan, devices, events.append, clock, clock)

    assert len(starts) == 3 and closed == [True]
    assert [(e[1], e[2]["status"]) for e in events if e[0] == "draft"] == [
        (0, "completed"),
        (2, "completed"),
    ]
    (failed,) = [e for e in events if e[0] == "slot" and e[2]["status"] == "failed"]
    assert failed[1] == 1 and "slot deadline" in failed[2]["reason"]


def test_inactive_microphone_stream_reports_loss_promptly(monkeypatch):
    clock = SlotClock()
    monkeypatch.setattr(field.time, "perf_counter", clock)
    sd = SimpleNamespace(
        RawInputStream=lambda **_: SimpleNamespace(active=False, close=lambda: None),
        query_devices=lambda **_: {"default_samplerate": 16_000},
    )
    with ExitStack() as stack:
        mic = field._Microphone(sd, None, 0.05, stack)
        start = clock()
        with pytest.raises(OSError, match="inactive"):
            mic.wav(clock, start + 10)
        assert clock() - start < 0.1


@pytest.fixture
def sensors(monkeypatch):
    clock = SlotClock()
    monkeypatch.setattr(field.time, "perf_counter", clock)
    monkeypatch.setattr(field.signal, "signal", lambda *_: None)
    state = SimpleNamespace(fault=None, events=[], clock=clock)

    class BackendError(Exception):
        pass

    def glitch(point):
        if state.fault == point:
            raise BackendError(point)

    class Camera:
        def __init__(self, index):
            state.events.append(("camera open", index))

        def isOpened(self):
            return state.fault != "camera closed"

        def set(self, *_):
            return False

        def read(self):
            glitch("camera native read")
            return state.fault != "camera no frame", np.zeros((4, 4, 3), dtype=np.uint8)

        def release(self):
            state.events.append(("camera release",))

    def query_devices(*, device, kind):
        glitch("mic query")
        return {"default_samplerate": 16000}

    class Microphone:
        def __init__(self, **options):
            glitch("mic open")
            state.events.append(("mic open", options["device"]))
            self.receive = options["callback"]

        def start(self):
            glitch("mic start")
            frames = 4 if state.fault in {"mic inactive", "mic status", "mic partial"} else 800
            overflow = state.fault == "mic overflow"
            self.receive(
                bytes(2 * frames), frames, None, SimpleNamespace(input_overflow=overflow)
            )

        @property
        def active(self):
            glitch("mic status")
            return state.fault != "mic inactive"

        def abort(self):
            state.events.append(("mic aborted",))

        def close(self):
            state.events.append(("mic closed",))

    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(VideoCapture=Camera, CAP_PROP_BUFFERSIZE=1, error=BackendError),
    )
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(
            query_devices=query_devices, RawInputStream=Microphone, PortAudioError=BackendError
        ),
    )
    state.pipe = SimpleNamespace(send=state.events.append, close=lambda: None)
    state.window = field.CaptureWindow(clock(), datetime(2026, 1, 1, tzinfo=UTC))
    state.plan = field.SessionPlan("paired", 3, 1, 0.05, camera=3, microphone=5, recover=True)
    return state


@pytest.mark.parametrize(
    "fault",
    [
        "camera closed",
        "camera no frame",
        "camera native read",
        "mic query",
        "mic open",
        "mic start",
        "mic inactive",
        "mic status",
    ],
)
def test_device_loss_reports_after_closing_and_resumes_original_slots(sensors, fault):
    sensors.fault = fault
    field._worker(sensors.plan, sensors.pipe, sensors.clock, sensors.window)
    first = sensors.events.copy()
    assert first[-1][0] == "end" and first[-1][2] == "device unavailable"
    assert ("camera open", 3) in first and ("camera release",) in first
    assert (("mic open", 5) in first) == (("mic closed",) in first)
    failures = [e for e in first if e[0] == "slot" and e[2]["status"] == "failed"]
    if fault in {"camera closed", "mic query", "mic open"}:
        assert failures == []
    else:
        assert len(failures) == 1 and failures[0][1] == 0 and failures[0][2]["device_lost"]
    assert not any(e[0] == "draft" for e in first)

    # Simulate an approved reopening after the second interval has also elapsed.
    sensors.events.clear()
    sensors.fault = None
    sensors.clock.now = sensors.window.start + 2
    resumed = field.CaptureWindow(sensors.window.start, sensors.window.origin, first_slot=1)
    field._worker(sensors.plan, sensors.pipe, sensors.clock, resumed)
    events = sensors.events
    assert ("ready", resumed.start, resumed.origin) in events
    assert [(e[1], e[2]["status"]) for e in events if e[0] in {"slot", "draft"}] == [
        (1, "missed"),
        (2, "started"),
        (2, "encoding"),
        (2, "completed"),
    ]
    assert events[-1] == ("end", "finished schedule")
    (draft,) = [e[3] for e in events if e[0] == "draft"]
    assert draft["occurred_at"] == (resumed.origin + timedelta(seconds=2)).isoformat()
    assert draft["uses"] == []


@pytest.mark.parametrize("fault", ["mic partial", "mic overflow", "encoder"])
def test_sample_quality_or_encoding_failure_never_requests_device_recovery(
    sensors, fault, monkeypatch
):
    sensors.fault = fault
    if fault == "encoder":

        def broken_model(*args):
            raise OSError("Local model file is unavailable.")

        monkeypatch.setattr(field, "_encode", broken_model)
    field._worker(sensors.plan, sensors.pipe, sensors.clock, sensors.window)
    assert sensors.events[-1] == ("end", "finished schedule")
    failures = [e[2] for e in sensors.events if e[0] == "slot" and e[2]["status"] == "failed"]
    assert len(failures) == 3 and all("device_lost" not in f for f in failures)


def test_expired_window_never_opens_hardware_and_accounts_for_remaining_slots(sensors):
    sensors.clock.now += 3.1
    field._worker(sensors.plan, sensors.pipe, sensors.clock, sensors.window)
    assert [(e[1], e[2]["status"]) for e in sensors.events if e[0] == "slot"] == [
        (0, "missed"),
        (1, "missed"),
        (2, "missed"),
    ]
    assert not any(e[0] in {"camera open", "mic open", "draft"} for e in sensors.events)


def test_missing_driver_dependency_does_not_offer_reconnect(sensors, monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    field._worker(sensors.plan, sensors.pipe, sensors.clock, sensors.window)
    (end,) = sensors.events
    assert end[0] == "end" and len(end) == 2 and "devices extra" in end[1]
