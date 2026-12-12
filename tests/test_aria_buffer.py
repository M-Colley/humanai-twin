from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from aitwin.aria_buffer import CallbackBuffer

_NS = 1_000_000_000
_PERIOD = 62_500


def rgb(buffer, stamp, color=15):
    pixels = np.full((2, 3, 3), color, dtype=np.uint8)
    image = SimpleNamespace(is_valid=lambda: True, to_numpy_array=lambda: pixels)
    buffer.on_rgb(image, SimpleNamespace(capture_timestamp_ns=stamp))
    return pixels


def audio(buffer, times, *, muted=False, amplitude=32767, count=None, channels=2):
    frames = len(times) if count is None else count
    samples = np.tile(np.arange(channels, dtype=np.int32), (frames, 1))
    samples[:, -1] = np.arange(frames) - 9000
    chunk = SimpleNamespace(data=samples.ravel(), max_amplitude=amplitude)
    record = SimpleNamespace(capture_timestamps_ns=times, audio_muted=muted)
    buffer.on_audio(chunk, record, channels)
    return samples


def sample(buffer, **options):
    return buffer.sample(Event(), perf_counter() + 0.2, **options)


def test_out_of_order_modalities_join_at_device_time_with_owned_rgb_and_pcm():
    buffer = CallbackBuffer(clip_seconds=0.004, channel=1, rate=16000)
    times = _NS + np.arange(80) * _PERIOD
    first = audio(buffer, times[:30])
    second = audio(buffer, times[30:])
    start = int(times[5] - 16_332)
    before = perf_counter()
    pixels = rgb(buffer, start)
    after = perf_counter()
    wall_start = datetime.now(UTC)
    anchor = buffer.first_rgb(Event(), perf_counter() + 1)
    assert anchor is not None and anchor[0] == start
    assert anchor[1] <= wall_start and anchor[1].tzinfo is UTC
    expected = np.concatenate((first[5:, 1], second[:39, 1])).astype("<i2").tobytes()
    pixels[:] = 99
    first[:] = second[:] = 0

    pair = sample(buffer, not_before=start)
    assert pair is not None
    assert np.all(pair.rgb == 15) and pair.pcm16 == expected
    assert pair.rgb_ns == start
    assert before <= buffer.first_rgb_host_s == pair.rgb_received_host_s <= after
    assert pair.audio_first_ns == times[5] and pair.audio_last_ns == times[68]


def test_first_anchor_survives_rgb_queue_overflow_and_device_floor_is_inclusive():
    buffer = CallbackBuffer(clip_seconds=0.001, channel=0, rate=16000)
    times = _NS + np.arange(180) * _PERIOD
    audio(buffer, times)
    for frame in range(8):
        rgb(buffer, int(times[frame * 20]), color=frame)
    rgb(buffer, int(times[5]), color=99)
    anchor = buffer.first_rgb(Event(), perf_counter() + 1)
    assert anchor is not None and anchor[0] == _NS
    pair = sample(buffer, not_before=int(times[120]))
    assert pair is not None
    assert pair.rgb_ns == times[120] and np.all(pair.rgb == 6)
    later = sample(buffer, not_before=int(times[140]))
    assert later is not None and later.rgb_ns == times[140]


@pytest.mark.parametrize("problem", ["muted", "missing clocks", "wrong amplitude", "bad rate"])
def test_invalid_coverage_never_emits_a_pair_and_later_capture_recovers(problem):
    buffer = CallbackBuffer(clip_seconds=0.001, channel=1, rate=16000)
    times = _NS + np.arange(22) * _PERIOD
    rgb(buffer, _NS)
    if problem == "muted":
        audio(buffer, times, muted=True)
    elif problem == "missing clocks":
        audio(buffer, times[:1], count=len(times))
    elif problem == "wrong amplitude":
        audio(buffer, times, amplitude=65535)
    else:
        audio(buffer, _NS + np.arange(22) * (_PERIOD // 4))
    assert sample(buffer, finished=lambda: True) is None

    recovered = _NS + 50 * _PERIOD
    rgb(buffer, recovered)
    audio(buffer, recovered + np.arange(22) * _PERIOD)
    pair = sample(buffer)
    assert pair is not None and pair.rgb_ns == recovered


@pytest.mark.parametrize("scale", [32767, 2**31 - 1])
def test_declared_signed_pcm_widths_produce_identical_selected_channel_bytes(scale):
    buffer = CallbackBuffer(clip_seconds=0.001, channel=1, rate=16000)
    rgb(buffer, _NS)
    expected = [-32768, -2, -1, 0, 147, 32767]
    if scale == 32767:
        channel = expected
    else:
        channel = [-(2**31), -65537, -1, 65535, 9_633_792, 2**31 - 1]
    mono = np.resize(np.array(channel, dtype=np.int32), 22)
    data = SimpleNamespace(
        data=np.column_stack((np.zeros(22, dtype=np.int32), mono)).ravel(),
        max_amplitude=float(scale),
    )
    times = _NS + np.arange(22) * _PERIOD
    buffer.on_audio(data, SimpleNamespace(capture_timestamps_ns=times, audio_muted=False), 2)
    pair = sample(buffer)
    assert pair is not None
    assert pair.pcm16 == np.resize(np.array(expected, dtype="<i2"), 16).tobytes()
    assert pair.audio_first_ns == times[0] and pair.audio_last_ns == times[15]


@pytest.mark.parametrize(
    ("scale", "outlier"),
    [
        (32767, 32768),
        (32767, -32769),
        (2**31 - 1, 2**31),
        (2**31 - 1, -(2**31) - 1),
        (float("nan"), 0),
        ("32767", 0),
        (32767 + 0j, 0),
    ],
)
def test_malformed_declared_width_or_out_of_range_samples_are_discarded(scale, outlier):
    buffer = CallbackBuffer(clip_seconds=0.001, channel=0, rate=16000)
    rgb(buffer, _NS)
    times = _NS + np.arange(22) * _PERIOD
    values = np.zeros(len(times), dtype=np.int64)
    values[5] = outlier
    data = SimpleNamespace(data=values, max_amplitude=scale)
    buffer.on_audio(data, SimpleNamespace(capture_timestamps_ns=times, audio_muted=False), 1)
    assert sample(buffer, finished=lambda: True) is None


def test_muted_packet_and_timestamp_gap_do_not_bridge_separate_audio_windows():
    for muted in (False, True):
        buffer = CallbackBuffer(clip_seconds=0.001, channel=1, rate=16000)
        times = _NS + np.arange(65) * _PERIOD
        rgb(buffer, _NS)
        rgb(buffer, int(times[32]), color=32)
        audio(buffer, times[:5])
        if muted:
            audio(buffer, times[5:8], muted=True)
        audio(buffer, times[8:])
        pair = sample(buffer)
        assert pair is not None and pair.rgb_ns == times[32]


@pytest.mark.parametrize(
    ("start_offset", "missing_index", "complete"),
    [(56_250, 1, False), (6_250, 16, False), (56_250, 0, True), (6_250, 17, True)],
    ids=["inside-start", "inside-end", "before-window", "after-window"],
)
def test_known_packet_gap_is_rejected_only_when_it_removes_a_requested_sample(
    start_offset, missing_index, complete
):
    buffer = CallbackBuffer(clip_seconds=0.001, channel=1, rate=16000)
    start = _NS + start_offset
    rgb(buffer, start)
    leading = _NS + np.arange(-1, missing_index) * _PERIOD
    trailing = _NS + np.arange(missing_index + 1, 20) * _PERIOD
    audio(buffer, leading)
    audio(buffer, trailing)
    pair = sample(buffer)
    if complete:
        assert pair is not None and len(pair.pcm16) == 32
    else:
        assert pair is None


@pytest.mark.parametrize(
    ("start_offset", "indices"),
    [(56_250, range(2, 20)), (6_250, range(16))],
    ids=["recording-start", "recording-end"],
)
def test_finite_source_keeps_boundary_tolerance_without_bracketing_samples(start_offset, indices):
    buffer = CallbackBuffer(clip_seconds=0.001, channel=1, rate=16000)
    rgb(buffer, _NS + start_offset)
    audio(buffer, _NS + np.array(indices) * _PERIOD)
    pair = sample(buffer, finished=lambda: True)
    assert pair is not None and len(pair.pcm16) == 30


def test_audio_eviction_drops_an_old_window_without_losing_a_current_window():
    rate = 8000
    period = _NS // rate
    buffer = CallbackBuffer(clip_seconds=0.001, channel=0, rate=rate)
    rgb(buffer, _NS)
    for packet in range(4):
        times = _NS + (packet * rate + np.arange(rate)) * period
        audio(buffer, times, channels=1)
    newest = int(times[-20])
    rgb(buffer, newest)
    pair = sample(buffer)
    assert pair is not None and pair.rgb_ns == newest
    assert len(pair.pcm16) == 16


def test_live_sample_waits_past_the_last_pre_end_packet_for_a_complete_cut():
    buffer = CallbackBuffer(clip_seconds=0.001, channel=1, rate=16000)
    rgb(buffer, _NS + 25_000)
    audio(buffer, _NS + np.arange(16) * _PERIOD)
    stop = Event()
    observed = Event()
    polls = 0

    def finished():
        nonlocal polls
        polls += 1
        if polls == 2:
            observed.set()
        return False

    with ThreadPoolExecutor() as executor:
        pending = executor.submit(buffer.sample, stop, perf_counter() + 1, finished=finished)
        assert observed.wait(0.5) and not pending.done()
        audio(buffer, _NS + np.arange(16, 20) * _PERIOD)
        pair = pending.result(timeout=1)
    assert pair is not None and pair.audio_last_ns == _NS + 16 * _PERIOD
    assert len(pair.pcm16) == 32


def test_cancellation_interrupts_waits_and_close_drops_retained_callbacks():
    buffer = CallbackBuffer(clip_seconds=0.001, channel=0, rate=16000)
    stop = Event()
    observed = Event()

    def running():
        observed.set()
        return False

    with ThreadPoolExecutor() as executor:
        pending = executor.submit(buffer.sample, stop, perf_counter() + 1, finished=running)
        assert observed.wait(0.5)
        stop.set()
        with pytest.raises(InterruptedError):
            pending.result(timeout=1)

    rgb(buffer, _NS)
    buffer.close()
    rgb(buffer, _NS + _PERIOD)
    audio(buffer, _NS + np.arange(32) * _PERIOD)
    assert buffer.first_rgb(Event(), perf_counter() + 1) is None
    assert sample(buffer) is None


def test_empty_source_and_expired_deadline_return_none():
    buffer = CallbackBuffer(clip_seconds=0.001, channel=0, rate=16000)
    assert buffer.first_rgb(Event(), perf_counter() + 1, finished=lambda: True) is None
    rgb(buffer, _NS)
    audio(buffer, _NS + np.arange(32) * _PERIOD)
    assert buffer.sample(Event(), perf_counter() - 1) is None
