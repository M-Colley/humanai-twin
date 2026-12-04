import sys
from contextlib import ExitStack
from types import SimpleNamespace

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
