"""Reduce a calibrated, time-matched Aria gaze estimate to appearance statistics."""

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from threading import Condition
from time import perf_counter

import numpy as np
from PIL import Image

from .visual_memory import encode_visual

LOOKAHEAD_NS = 40_000_000
_GAZE_CLOCK_ROUNDING_NS = 999
_GAZE_CALLBACK_WAIT = 0.04
_CALLBACKS_PER_SECOND = 120
_CALLBACK_HEADROOM = 64
_RGB_LABEL = "camera-rgb"


@dataclass(frozen=True)
class _Sample:
    timestamp_ns: int
    point: tuple[float, float, float] | None

    @classmethod
    def read(cls, gaze):
        try:
            stamp = gaze.tracking_timestamp
            if not isinstance(stamp, timedelta):
                return None
            time_ns = (
                (stamp.days * 86_400 + stamp.seconds) * 1_000_000 + stamp.microseconds
            ) * 1_000
            if not 0 <= time_ns < 2**63:
                return None
            point = None
            if gaze.combined_gaze_valid and gaze.spatial_gaze_point_valid:
                values = np.asarray(gaze.spatial_gaze_point_in_cpf, dtype=float)
                if values.shape == (3,) and np.isfinite(values).all():
                    point = tuple(values.tolist())
            return cls(time_ns, point)
        except (AttributeError, OverflowError, RuntimeError, TypeError, ValueError):
            return None

    def covered(self, start_ns, end_ns):
        return start_ns <= self.timestamp_ns <= end_ns - _GAZE_CLOCK_ROUNDING_NS


class _Projection:
    """Project into the same unrotated pixel grid as the decoded camera frame."""

    def __init__(self, device_calibration):
        camera = device_calibration.get_camera_calib(_RGB_LABEL)
        transform = device_calibration.get_transform_cpf_sensor(_RGB_LABEL)
        self.camera = camera
        self.to_camera = transform.inverse()
        self.size = tuple(camera.get_image_size())

    @classmethod
    def read(cls, calibration):
        try:
            return cls(calibration)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None

    def describe(self, pixels, sample):
        if sample is None or sample.point is None or pixels.shape[:2][::-1] != self.size:
            return None
        try:
            in_camera = np.asarray(self.to_camera @ np.array(sample.point)).reshape(-1)
            if in_camera.shape != (3,) or not np.isfinite(in_camera).all() or in_camera[2] <= 0:
                return None
            pixel = np.asarray(self.camera.project(in_camera), dtype=float)
            if pixel.shape != (2,) or not np.isfinite(pixel).all():
                return None
            x, y = pixel
            width, height = self.size
            if not 0 <= x < width or not 0 <= y < height:
                return None
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return None
        # The crop is local to this call. Retain only the ordinary appearance summary.
        radius = max(1, min(width, height) // 8)
        x, y = int(x), int(y)
        window = pixels[max(0, y - radius) : y + radius, max(0, x - radius) : x + radius]
        with Image.fromarray(window) as image:
            return encode_visual(image)


class RecordedGaze:
    """Use only a VRS recording's own eye gaze and RGB calibration."""

    def __init__(self, provider, device_time, after):
        self._provider, self._device_time, self._after = provider, device_time, after
        self._stream = provider.get_stream_id_from_label("eyegaze")
        self._projection = (
            _Projection.read(provider.get_device_calibration())
            if self._stream is not None and provider.get_num_data(self._stream)
            else None
        )

    def describe(self, pixels, start_ns, end_ns):
        if self._projection is None:
            return None
        try:
            sample = _Sample.read(
                self._provider.get_eye_gaze_data_by_time_ns(
                    self._stream, start_ns, self._device_time, self._after
                )
            )
        except (IndexError, RuntimeError, ValueError):
            return None
        if sample is not None and sample.covered(start_ns, end_ns):
            return self._projection.describe(pixels, sample)
        return None


class CallbackGaze:
    """Pair bounded, session-local gaze callbacks with an already accepted RGB/audio pair."""

    def __init__(self, clip_seconds):
        self._ready = Condition()
        self._samples = deque(
            maxlen=round(clip_seconds * _CALLBACKS_PER_SECOND) + _CALLBACK_HEADROOM
        )
        self._projection = None
        self._closed = False

    def calibration(self, calibration):
        projection = _Projection.read(calibration)
        with self._ready:
            if not self._closed:
                if self._projection is not None:
                    self._samples.clear()
                self._projection = projection
                self._ready.notify_all()

    def gaze(self, gaze):
        sample = _Sample.read(gaze)
        with self._ready:
            if not self._closed and sample is not None:
                self._samples.append(sample)
                self._ready.notify_all()

    def describe(self, rgb, start_ns, end_ns, stop, deadline):
        end_ns = min(end_ns, start_ns + LOOKAHEAD_NS)
        if end_ns - start_ns < _GAZE_CLOCK_ROUNDING_NS:
            return None
        deadline = min(deadline, perf_counter() + _GAZE_CALLBACK_WAIT)
        with self._ready:
            while not self._closed and not stop.is_set():
                projection = self._projection
                sample = min(
                    (value for value in self._samples if value.timestamp_ns >= start_ns),
                    key=lambda value: value.timestamp_ns,
                    default=None,
                )
                if projection is not None and sample is not None:
                    break
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    return None
                self._ready.wait(remaining)
            else:
                return None
        if sample.covered(start_ns, end_ns):
            return projection.describe(rgb, sample)
        return None

    def close(self):
        with self._ready:
            self._closed = True
            self._samples.clear()
            self._projection = None
            self._ready.notify_all()
