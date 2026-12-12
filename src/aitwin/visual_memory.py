"""Local image synthesis from a purpose-filtered distribution of visual statistics."""

from __future__ import annotations

from collections.abc import Mapping
from colorsys import rgb_to_hls
from functools import lru_cache
from numbers import Real

import numpy as np
from PIL import Image, ImageOps

from .images import save_generated_png

_GRID = 128
_MASS = 1024
_ANGLES = 8
_EDGES = (1.5, 3, 6, 12, 24, 48)
_BINS = (len(_EDGES) + 1) * _ANGLES
VECTOR_SIZE = 64 + _BINS + 2
_MAX_COLORS = 6
_TREND_STEPS = 32
_MODEL = "directional-color-field-v1"
GAZE_VISUAL_MEMORY = "gaze_visual_memory"
_DESCRIPTOR_KEYS = {"version", "colors", "spectrum", "trend"}


@lru_cache(maxsize=1)
def _coordinates():
    axis = np.arange(_GRID, dtype=float) - (_GRID - 1) / 2
    return axis / axis.std()


@lru_cache(maxsize=1)
def _frequency_bins():
    frequency = np.fft.fftfreq(_GRID) * _GRID
    x, y = np.meshgrid(frequency, frequency)
    # A half-turn represents one orientation of an undirected frequency axis.
    angle = np.floor(np.arctan2(y, x) * _ANGLES / np.pi + 0.5).astype(int) % _ANGLES
    return np.digitize(np.hypot(x, y), _EDGES) * _ANGLES + angle


def _quantize_mass(values):
    if values.sum() == 0:
        return np.zeros(len(values), dtype=int)
    scaled = _MASS * values / values.sum()
    masses = np.floor(scaled).astype(int)
    indices = np.argsort(masses - scaled, kind="stable")
    masses[indices[: _MASS - int(masses.sum())]] += 1
    return masses


def _color_order(rgb):
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722])
    return np.lexsort((rgb[:, 2], rgb[:, 1], rgb[:, 0], luminance))


def encode_visual(image: Image.Image) -> dict:
    """Summarize color, orientation, scale and broad brightness placement without pixel positions."""
    sample = (
        ImageOps.exif_transpose(image).convert("RGB").resize((_GRID, _GRID), Image.Resampling.BOX)
    )
    indexed = sample.quantize(colors=_MAX_COLORS, dither=Image.Dither.NONE)
    palette = np.asarray(indexed.getpalette(), dtype=int).reshape(-1, 3)
    # Four bits per channel. Merge quantizer entries that collapse to the same color.
    rgb = ((palette + 8) // 17)[np.asarray(indexed)]
    colors, inverse, counts = np.unique(
        rgb.reshape(-1, 3), axis=0, return_inverse=True, return_counts=True
    )
    order = _color_order(colors)
    probabilities = counts[order] / counts.sum()
    ranks = np.empty(len(counts))
    ranks[order] = np.cumsum(probabilities) - 0.5 * probabilities
    field = ranks[inverse].reshape(_GRID, _GRID)
    field -= field.mean()
    if field.std() > 0:
        field /= field.std()
    axis = _coordinates()
    slopes = np.array([(field * axis).mean(), (field * axis[:, None]).mean()])
    residual = field - slopes[0] * axis - slopes[1] * axis[:, None]
    power = np.abs(np.fft.fft2(residual)) ** 2
    power[0, 0] = 0
    bands = np.bincount(_frequency_bins().ravel(), weights=power.ravel(), minlength=_BINS)
    mass = _quantize_mass(counts[order])
    return {
        "version": 1,
        "colors": [[*colors[i].tolist(), int(w)] for i, w in zip(order, mass) if w],
        "trend": np.rint(slopes * _TREND_STEPS).astype(int).tolist(),
        "spectrum": _quantize_mass(bands).tolist(),
    }


def _integers(value, size, lower, upper):
    return (
        isinstance(value, list)
        and len(value) == size
        and all(type(x) is int and lower <= x <= upper for x in value)
    )


def _check(descriptor):
    if (
        not isinstance(descriptor, dict)
        or type(descriptor.get("version")) is not int
        or descriptor["version"] != 1
    ):
        raise ValueError("Unsupported visual memory descriptor.")
    colors = descriptor.get("colors")
    if not isinstance(colors, list) or not 1 <= len(colors) <= _MAX_COLORS:
        raise ValueError("Invalid visual color table.")
    for row in colors:
        if (
            not isinstance(row, list)
            or len(row) != 4
            or not _integers(row[:3], 3, 0, 15)
            or type(row[3]) is not int
            or not 1 <= row[3] <= _MASS
        ):
            raise ValueError("Invalid visual color entry.")
    if sum(r[3] for r in colors) != _MASS or len({tuple(r[:3]) for r in colors}) != len(colors):
        raise ValueError("Invalid visual color distribution.")
    bands = descriptor.get("spectrum")
    if not _integers(bands, _BINS, 0, _MASS) or sum(bands) not in (0, _MASS):
        raise ValueError("Invalid directional frequency distribution.")
    if not _integers(descriptor.get("trend"), 2, -_TREND_STEPS, _TREND_STEPS):
        raise ValueError("Invalid visual trend.")


def descriptor_from(record, *, key="visual_memory"):
    """Read a supported appearance descriptor from a record with extensible feature metadata."""
    features = record.get("features") if isinstance(record, Mapping) else None
    descriptor = features.get(key) if isinstance(features, Mapping) else None
    if key == GAZE_VISUAL_MEMORY and (
        not isinstance(descriptor, dict) or descriptor.keys() != _DESCRIPTOR_KEYS
    ):
        return None
    if descriptor is not None:
        try:
            _check(descriptor)
            return descriptor
        except ValueError:
            pass
    return None


def appearance_from(record):
    """Return the effective appearance descriptor and the feature that supplied it."""
    gaze = descriptor_from(record, key=GAZE_VISUAL_MEMORY)
    if gaze is not None:
        return gaze, GAZE_VISUAL_MEMORY
    return descriptor_from(record), "visual_memory"


def visual_vector(descriptor: dict) -> np.ndarray:
    """Return a 122-dimensional unit vector for appearance comparisons across episodes."""
    _check(descriptor)
    color_histogram = np.zeros(64)
    for red, green, blue, weight in descriptor["colors"]:
        index = (red // 4) * 16 + (green // 4) * 4 + blue // 4
        color_histogram[index] += weight / _MASS
    bands = np.array(descriptor["spectrum"]) / _MASS
    trend = np.array(descriptor["trend"]) / _TREND_STEPS
    vector = np.concatenate(
        (np.sqrt(0.35 * color_histogram), np.sqrt(0.55 * bands), np.sqrt(0.10) * trend)
    )
    return vector / np.linalg.norm(vector)


def _color_name(rgb):
    hue, light, sat = rgb_to_hls(*(value / 15 for value in rgb))
    if light < 0.09:
        return "black"
    if light > 0.95:
        return "white"
    if sat < 0.13 or max(rgb) - min(rgb) <= 1:
        return "gray"
    degrees = hue * 360
    if 12 <= degrees < 48 and light <= 0.5:
        return "brown"
    limits = (12, 42, 66, 163, 190, 255, 293, 345)
    names = ("red", "orange", "yellow", "green", "teal", "blue", "purple", "pink", "red")
    return names[int(np.searchsorted(limits, degrees, side="right"))]


def describe_visual(descriptor: dict) -> str:
    """Describe the dominant texture direction and colors for a nonvisual comparison."""
    _check(descriptor)
    named = {}
    for *rgb, mass in descriptor["colors"]:
        color = _color_name(rgb)
        named[color] = named.get(color, 0) + mass
    colors = sorted(named, key=lambda name: (-named[name], name))[:2]
    color_text = ("Main color is " if len(colors) == 1 else "Main colors are ") + " and ".join(
        colors
    )
    bands = np.array(descriptor["spectrum"]).reshape(-1, _ANGLES).sum(axis=0)
    if len(descriptor["colors"]) == 1:
        texture = "Solid color"
    else:
        # Doubled angles identify antiparallel axes. Visible bands run across the frequency axis.
        axis = bands @ np.exp(2j * np.arange(_ANGLES) * np.pi / _ANGLES) / _MASS
        if abs(axis) < 0.35:
            texture = "Mixed texture directions"
        else:
            index = int(np.floor(np.angle(axis) / (np.pi / 2) + 0.5)) % 4
            texture = (
                "Vertical bands",
                "Diagonal bands rising to the right",
                "Horizontal bands",
                "Diagonal bands falling to the right",
            )[index]
    return f"{texture}. {color_text}."


def creation_sources(records, evidence_ids, weights=None):
    """Resolve selected positive-weight sources against current creation permissions."""
    if isinstance(evidence_ids, (str, bytes)):
        raise ValueError("Provide a sequence of evidence IDs.")
    ids = list(evidence_ids)
    if any(not isinstance(uid, str) or not uid for uid in ids) or len(ids) != len(set(ids)):
        raise ValueError("Evidence IDs must be unique nonempty strings.")
    if weights is not None and not isinstance(weights, Mapping):
        raise ValueError("Weights must map evidence IDs to nonnegative numbers.")
    wanted = set(ids)
    selected = {}
    seen = set()
    for record in records:
        uid = record["id"]
        if uid not in wanted:
            continue
        if uid in seen:
            raise ValueError("Duplicate record ID in visual memory.")
        seen.add(uid)
        uses = record.get("uses", [])
        if (
            not isinstance(uses, (list, tuple))
            or "create" not in uses
            or any(use not in ("recall", "create") for use in uses)
        ):
            continue
        if record.get("reaction", "unspecified") not in {"positive", "neutral", "unspecified"}:
            continue
        weight = weights.get(uid, 0.0) if weights is not None else 1.0
        if isinstance(weight, bool) or not isinstance(weight, Real):
            raise ValueError("Visual evidence weights must be finite and nonnegative.")
        try:
            weight = float(weight)
        except OverflowError as exc:
            raise ValueError("Visual evidence weights must be finite and nonnegative.") from exc
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("Visual evidence weights must be finite and nonnegative.")
        if weight:
            selected[uid] = record, weight
    return [selected[uid] for uid in ids if uid in selected]


def _eligible(records, evidence_ids, weights):
    features = {}
    for record, weight in creation_sources(records, evidence_ids, weights):
        values = record.get("features", {})
        if not isinstance(values, dict):
            raise ValueError("Expected a mapping of experience features.")
        descriptor, _ = appearance_from(record)
        if descriptor is not None:
            features[record["id"]] = descriptor, weight
        elif values.get("visual_memory") is not None:
            _check(values["visual_memory"])
    if not features:
        raise ValueError("No eligible, weighted visual experience supports this image.")
    active = list(features)
    relative = np.array([features[uid][1] for uid in active])
    relative /= relative.max()
    relative /= relative.sum()
    return active, [features[uid][0] for uid in active], relative


def _sample_field(spectrum, trend, rng, size):
    field = rng.standard_normal((_GRID, _GRID))
    bins = _frequency_bins()
    if np.any(spectrum):
        noise = np.fft.fft2(field)
        noise[0, 0] = 0
        energy = np.bincount(bins.ravel(), weights=(np.abs(noise) ** 2).ravel(), minlength=_BINS)
        gain = np.sqrt(np.divide(spectrum, energy, out=np.zeros(_BINS), where=energy > 0))
        field = np.fft.ifft2(noise * gain[bins]).real
    field -= field.mean()
    field /= max(field.std(), np.finfo(float).eps)
    axis = _coordinates()
    field *= np.sqrt(max(0.0, 1.0 - float(trend @ trend)))
    field += trend[0] * axis + trend[1] * axis[:, None]
    return np.asarray(
        Image.fromarray(field.astype(np.float32)).resize((size, size), Image.Resampling.BICUBIC)
    )


def render_visual(records, evidence_ids, *, seed=0, size=384, weights=None):
    """Fit current eligible observations, then sample a texture and its provenance in RAM."""
    if type(size) is not int or not 32 <= size <= 1024:
        raise ValueError("Choose a visual synthesis size from 32 to 1024 pixels.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Choose a nonnegative integer seed.")
    active, descriptors, mass = _eligible(records, evidence_ids, weights)
    spectrum = mass @ np.array([d["spectrum"] for d in descriptors]) / _MASS
    trend = mass @ np.array([d["trend"] for d in descriptors]) / _TREND_STEPS
    color_mass = {}
    for descriptor, weight in zip(descriptors, mass):
        for red, green, blue, count in descriptor["colors"]:
            color = (red, green, blue)
            color_mass[color] = color_mass.get(color, 0.0) + weight * count / _MASS
    rgb = np.array(list(color_mass), dtype=np.uint8) * 17
    order = _color_order(rgb)
    probabilities = np.array(list(color_mass.values()))[order]
    field = _sample_field(spectrum, trend, np.random.default_rng(seed), size)
    # Empirical quantiles match the approved color mixture while assigning fresh pixel positions.
    boundaries = np.rint(np.cumsum(probabilities) * field.size).astype(int)
    boundaries[-1] = field.size
    counts = np.diff(boundaries, prepend=0)
    pixels = np.empty((field.size, 3), dtype=np.uint8)
    pixels[np.argsort(field.ravel(), kind="stable")] = np.repeat(rgb[order], counts, axis=0)
    report = {
        "model": _MODEL,
        "evidence_ids": active,
        "weights": dict(zip(active, mass.tolist())),
        "size": size,
        "seed": seed,
        "statistics": {
            "frequency_mass": spectrum.reshape(-1, _ANGLES).sum(axis=1).tolist(),
            "orientation_mass": spectrum.reshape(-1, _ANGLES).sum(axis=0).tolist(),
            "trend": trend.tolist(),
            "color_count": len(rgb),
        },
    }
    return Image.fromarray(pixels.reshape(size, size, 3)), report


def synthesize(records, evidence_ids, path, *, seed=0, size=384, weights=None):
    """Create a new PNG and return the trace separately to the owner."""
    image, report = render_visual(records, evidence_ids, seed=seed, size=size, weights=weights)
    save_generated_png(image, path)
    return report
