"""Retain bounded, device-timestamped Aria callbacks for local paired capture."""

from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from math import ceil, floor
from threading import Condition
from time import perf_counter

import numpy as np

from .capture import MAX_PIXELS

_RGB_CAPACITY = 3
_PACKET_CAPACITY = 4096
_POLL_SECONDS = 0.02
_PCM16_MAX = 2**15 - 1
_PCM32_MAX = 2**31 - 1


@dataclass(frozen=True)
class CapturedPair:
    rgb: np.ndarray
    pcm16: bytes
    rgb_ns: int
    audio_first_ns: int
    audio_last_ns: int
    rgb_received_host_s: float | None = None


@dataclass(frozen=True)
class _AudioPacket:
    times: np.ndarray
    samples: np.ndarray | None


def _not_finished():
    return False


class CallbackBuffer:
    """Own the callback copies until a clip is consumed, evicted or closed."""

    def __init__(self, *, clip_seconds, channel, rate):
        if type(rate) is not int or not 8000 <= rate <= 48000:
            raise ValueError("Choose an Aria audio rate from 8 to 48 kHz.")
        if type(channel) is not int or not 0 <= channel < 255:
            raise ValueError("Choose a nonnegative Aria microphone channel.")
        if type(clip_seconds) not in (int, float) or not 0.001 <= clip_seconds <= 30:
            raise ValueError("Choose an Aria microphone window of 1 ms to 30 seconds.")
        self._rate = rate
        self._channel = channel
        self._clip_ns = round(clip_seconds * 1_000_000_000)
        self._clip_frames = round(clip_seconds * rate)
        self._period = 1_000_000_000 / rate
        self._small_gap = floor(0.5 * self._period)
        self._large_gap = ceil(1.5 * self._period)
        self._audio_capacity = self._clip_frames + 2 * rate
        self._ready = Condition()
        self._rgb = deque(maxlen=_RGB_CAPACITY)
        self._audio = deque()
        self._audio_frames = 0
        self._anchor = None
        self._anchor_host_s = None
        self._last_rgb = self._last_audio = self._lost_audio_through = -1
        self._closed = False

    def on_rgb(self, image_data, image_record):
        """Copy one decoded RGB callback and remember the first receipt in UTC."""
        host_s = perf_counter()
        received = datetime.now(UTC)
        with self._ready:
            if self._closed:
                return
        try:
            stamp = image_record.capture_timestamp_ns
            if type(stamp) is not int or stamp < 0 or not image_data.is_valid():
                return
            rgb = image_data.to_numpy_array()
            if (
                rgb.ndim != 3
                or rgb.shape[2] != 3
                or rgb.dtype != np.uint8
                or not 0 < rgb.shape[0] * rgb.shape[1] <= MAX_PIXELS
            ):
                return
            pixels = rgb.copy()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return
        with self._ready:
            if self._closed or stamp <= self._last_rgb:
                return
            if self._anchor is None:
                self._anchor = (stamp, received)
                self._anchor_host_s = host_s
            self._last_rgb = stamp
            self._rgb.append((stamp, pixels, host_s))
            self._ready.notify_all()

    def _decode_audio(self, audio_data, audio_record, num_channels):
        reported_times = audio_record.capture_timestamps_ns
        if (
            not 0 < len(reported_times) <= self._rate
            or type(num_channels) is not int
            or not self._channel < num_channels <= 255
        ):
            raise ValueError("Invalid Aria microphone packet.")
        times = np.asarray(reported_times)
        if times.ndim != 1 or times.dtype.kind != "i" or np.any(times < 0):
            raise ValueError("Invalid Aria microphone timestamps.")
        deltas = np.diff(times)
        if np.any((deltas < self._small_gap) | (deltas > self._large_gap)):
            raise ValueError("Discontinuous Aria microphone packet.")
        times = times.astype(np.int64, copy=True)
        if audio_record.audio_muted:
            return _AudioPacket(times, None)
        reported_samples = audio_data.data
        if len(reported_samples) != len(times) * num_channels:
            raise ValueError("Aria microphone samples lack matching device timestamps.")
        data = np.asarray(reported_samples)
        scale = audio_data.max_amplitude
        if (
            data.ndim != 1
            or data.dtype.kind != "i"
            or type(scale) not in (int, float)
            or scale not in (_PCM16_MAX, _PCM32_MAX)
            or int(data.min()) < -scale - 1
            or int(data.max()) > scale
        ):
            raise ValueError("Invalid decoded Aria microphone samples.")
        mono = data.reshape(-1, num_channels)[:, self._channel]
        if scale == _PCM32_MAX:
            mono = mono >> 16
        return _AudioPacket(times, mono.astype("<i2", copy=True))

    def on_audio(self, audio_data, audio_record, num_channels):
        """Copy a selected channel with one authoritative device timestamp per sample."""
        with self._ready:
            if self._closed:
                return
        try:
            packet = self._decode_audio(audio_data, audio_record, num_channels)
        except (AttributeError, OverflowError, RuntimeError, TypeError, ValueError):
            # An unlocatable packet cannot certify continuity across a missing interval.
            with self._ready:
                self._audio.clear()
                self._audio_frames = 0
                self._lost_audio_through = self._last_audio
                self._ready.notify_all()
            return
        with self._ready:
            if self._closed:
                return
            if packet.times[0] <= self._last_audio:
                # An overlapping packet makes the overlapping window ambiguous.
                self._audio.clear()
                self._audio_frames = 0
                self._last_audio = max(self._last_audio, int(packet.times[-1]))
                self._lost_audio_through = self._last_audio
                self._ready.notify_all()
                return
            self._last_audio = int(packet.times[-1])
            self._audio.append(packet)
            self._audio_frames += len(packet.times)
            while (
                self._audio_frames > self._audio_capacity or len(self._audio) > _PACKET_CAPACITY
            ):
                dropped = self._audio.popleft()
                self._audio_frames -= len(dropped.times)
                self._lost_audio_through = int(dropped.times[-1])
            self._ready.notify_all()

    def _clip(self, frame, end):
        start, rgb, received_host_s = frame
        before = first = previous = after = None
        pcm = bytearray()
        for packet in self._audio:
            if packet.times[0] >= end:
                after = int(packet.times[0])
                break
            left, right = packet.times.searchsorted((start, end))
            if left == right:
                before = int(packet.times[-1])
                continue
            if packet.samples is None:
                return None
            beginning = int(packet.times[left])
            if first is None:
                first = beginning
                if left:
                    before = int(packet.times[left - 1])
                if first - start > self._large_gap or (
                    before is not None
                    and first - before > self._large_gap
                    and first - start >= self._period
                ):
                    return None
            elif not self._small_gap <= beginning - previous <= self._large_gap:
                return None
            previous = int(packet.times[right - 1])
            pcm.extend(packet.samples[left:right].tobytes())
            if right < len(packet.times):
                after = int(packet.times[right])
                break
        if (
            previous is None
            or end - previous > self._large_gap
            or (
                after is not None
                and after - previous > self._large_gap
                and end - previous > self._period
            )
            or abs(len(pcm) // 2 - self._clip_frames) > 1
        ):
            return None
        return CapturedPair(rgb, bytes(pcm), start, first, previous, received_host_s)

    @property
    def first_rgb_host_s(self):
        """Return the first usable RGB receipt on the shared host performance clock."""
        with self._ready:
            return self._anchor_host_s

    def first_rgb(self, stop, deadline, *, finished=_not_finished):
        """Return the first observed device time and host UTC receipt without consuming it."""
        while True:
            source_done = finished()
            with self._ready:
                if stop.is_set():
                    raise InterruptedError("Participant stopped the Aria stream.")
                remaining = deadline - perf_counter()
                if self._closed or remaining <= 0:
                    return None
                if self._anchor is not None:
                    return self._anchor
                if source_done:
                    return None
                self._ready.wait(min(remaining, _POLL_SECONDS))

    def sample(self, stop, deadline, *, not_before=None, finished=_not_finished):
        """Return the first complete pair at or after the device time floor."""
        if not_before is not None and (type(not_before) is not int or not_before < 0):
            raise ValueError("The Aria device time floor must be a nonnegative integer.")
        frame = None
        while True:
            source_done = finished()
            with self._ready:
                if stop.is_set():
                    raise InterruptedError("Participant stopped the Aria stream.")
                remaining = deadline - perf_counter()
                if self._closed or remaining <= 0:
                    return None
                if frame is None and self._rgb:
                    frame = self._rgb.popleft()
                if frame is not None:
                    stamp = frame[0]
                    if stamp <= self._lost_audio_through or (
                        not_before is not None and stamp < not_before
                    ):
                        frame = None
                        continue
                    end = stamp + self._clip_ns
                    # A live packet can end just before the window while more samples are inbound.
                    if self._audio and (source_done or self._last_audio >= end):
                        pair = self._clip(frame, end)
                        if pair is not None:
                            if stop.is_set():
                                raise InterruptedError("Participant stopped the Aria stream.")
                            return pair if perf_counter() < deadline else None
                        frame = None
                        continue
                if source_done:
                    return None
                self._ready.wait(min(remaining, _POLL_SECONDS))

    def close(self):
        """Discard raw callbacks and ignore late arrivals during worker shutdown."""
        with self._ready:
            self._closed = True
            self._rgb.clear()
            self._audio.clear()
            self._audio_frames = 0
            self._anchor = None
            self._anchor_host_s = None
            self._ready.notify_all()
