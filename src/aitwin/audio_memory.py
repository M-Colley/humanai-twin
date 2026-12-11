"""Orderless summaries of broad acoustic energy bands from local PCM."""

from collections.abc import Mapping

import numpy as np

BAND_EDGES_HZ = (80, 160, 320, 640, 1000, 2000, 3800)
VECTOR_SIZE = len(BAND_EDGES_HZ) - 1
DISTINCT_DISTANCE = 0.18
_MASS = 20
_MIN_POWER = 1e-8
_MIN_IN_BAND_FRACTION = 0.1


def encode_audio_memory(samples, rate) -> dict | None:
    """Summarize at least 100 ms of mono PCM scaled to the full-scale unit interval."""
    if type(rate) is not int or not 8000 <= rate <= 48000:
        raise ValueError("Use an audio sample rate from 8 to 48 kHz.")
    samples = np.asarray(samples)
    if samples.ndim != 1 or samples.dtype.kind not in "fiu":
        raise ValueError("Expected one channel of numeric audio samples.")
    if not np.isfinite(samples).all() or np.any((samples < -1) | (samples > 1)):
        raise ValueError("Expected finite audio samples between -1 and 1.")
    if len(samples) * 10 < rate:
        return None
    from scipy.signal import welch

    segment = rate // 20
    frequencies, power = welch(
        samples.astype(np.float32, copy=False),
        fs=rate,
        window="hann",
        nperseg=segment,
        noverlap=segment // 2,
        detrend="constant",
        scaling="density",
    )
    power = power.astype(np.float64)
    bands = np.histogram(frequencies, bins=BAND_EDGES_HZ, weights=power)[0]
    in_band = bands.sum()
    # Require a measurable signal in the shared frequency range before scaling it.
    if in_band * (rate / segment) < _MIN_POWER or in_band < _MIN_IN_BAND_FRACTION * power.sum():
        return None
    scaled = _MASS * bands / in_band
    quantized = np.floor(scaled).astype(int)
    remaining = _MASS - quantized.sum()
    order = np.argsort(quantized - scaled, kind="stable")
    quantized[order[:remaining]] += 1
    return {"version": 1, "bands": quantized.tolist()}


def _is_valid(descriptor):
    if (
        not isinstance(descriptor, dict)
        or descriptor.keys() != {"version", "bands"}
        or type(descriptor["version"]) is not int
        or descriptor["version"] != 1
    ):
        return False
    bands = descriptor["bands"]
    return (
        isinstance(bands, list)
        and len(bands) == VECTOR_SIZE
        and all(type(value) is int and 0 <= value <= _MASS for value in bands)
        and sum(bands) == _MASS
    )


def descriptor_from(record) -> dict | None:
    """Read a supported audio descriptor and ignore invalid or absent feature data."""
    features = record.get("features") if isinstance(record, Mapping) else None
    descriptor = features.get("audio_memory") if isinstance(features, Mapping) else None
    return descriptor if _is_valid(descriptor) else None


def audio_vector(descriptor) -> np.ndarray:
    """Represent the quantized band mix as a six-dimensional unit vector."""
    if not _is_valid(descriptor):
        raise ValueError("Invalid audio memory descriptor.")
    return np.sqrt(np.asarray(descriptor["bands"], dtype=float) / _MASS)


def describe_audio(descriptor) -> str:
    """List the relative energy of each retained band for owner review."""
    if not _is_valid(descriptor):
        raise ValueError("Invalid audio memory descriptor.")
    return ", ".join(
        f"{low} to {high} Hz {mass * 100 // _MASS}%"
        for (low, high), mass in zip(
            zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:], strict=True),
            descriptor["bands"],
            strict=True,
        )
        if mass
    )
