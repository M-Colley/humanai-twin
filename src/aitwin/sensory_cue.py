"""Private image and sound summaries for matching approved observations."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from wave import Error as WaveError

import numpy as np
from PIL import Image

from . import audio_memory, visual_memory
from .capture import encode_audio, encode_image

# These are the appearance-change and sound-change distances used for episode grouping.
# They are conservative similarity gates for summaries, rather than identity thresholds.
_MIN_SIMILARITY = {"image": 0.88, "audio": 1.0 - audio_memory.DISTINCT_DISTANCE}
_VECTORS = {"image": visual_memory.visual_vector, "audio": audio_memory.audio_vector}


def _descriptors(record):
    features = record.get("features") if isinstance(record, Mapping) else None
    if not isinstance(features, Mapping) or not features:
        return {}
    return {
        channel: descriptor
        for channel, descriptor in (
            ("image", visual_memory.appearance_from(record)[0]),
            ("audio", audio_memory.descriptor_from(record)),
        )
        if descriptor is not None
    }


def _copy_summary(channel, descriptor):
    # Validation guarantees that all nested values are integers. Copy only the approved fields.
    if channel == "image":
        return {
            "version": descriptor["version"],
            "colors": [color.copy() for color in descriptor["colors"]],
            "trend": descriptor["trend"].copy(),
            "spectrum": descriptor["spectrum"].copy(),
        }
    return {"version": descriptor["version"], "bands": descriptor["bands"].copy()}


def _snapshot_descriptors(record):
    """Detach bounded primitive fields. First sensory use validates their values fully."""
    features = record.get("features")
    if not isinstance(features, Mapping) or not features:
        return {}
    summaries = {}
    images = tuple(
        image
        for key in (visual_memory.GAZE_VISUAL_MEMORY, "visual_memory")
        if (image := _snapshot_image(features, key)) is not None
    )
    if images:
        summaries["image"] = images
    audio = features.get("audio_memory")
    if (
        isinstance(audio, dict)
        and audio.keys() == {"version", "bands"}
        and type(audio["version"]) is int
        and _int_list(audio["bands"], audio_memory.VECTOR_SIZE)
    ):
        summaries["audio"] = _copy_summary("audio", audio)
    return summaries


def _snapshot_image(features, key):
    image = features.get(key)
    if not isinstance(image, dict) or type(image.get("version")) is not int:
        return None
    if key == visual_memory.GAZE_VISUAL_MEMORY and image.keys() != visual_memory._DESCRIPTOR_KEYS:
        return None
    colors = image.get("colors")
    if (
        isinstance(colors, list)
        and 1 <= len(colors) <= visual_memory._MAX_COLORS
        and all(_int_list(row, 4) for row in colors)
        and _int_list(image.get("trend"), 2)
        and _int_list(image.get("spectrum"), visual_memory._BINS)
    ):
        return _copy_summary("image", image)
    return None


def _snapshot_vector(channel, snapshot):
    candidates = snapshot if channel == "image" else (snapshot,)
    for descriptor in candidates:
        try:
            return _VECTORS[channel](descriptor)
        except ValueError:
            continue
    return None


def _int_list(values, size):
    return isinstance(values, list) and len(values) == size and set(map(type, values)) == {int}


@dataclass(frozen=True, init=False)
class SensoryCue:
    """Hold a short-lived visual summary, sound summary, or both in memory."""

    _image: dict | None = field(repr=False)
    _audio: dict | None = field(repr=False)
    _vectors: dict[str, np.ndarray] = field(repr=False, compare=False)

    def __init__(self, *, image=None, audio=None):
        descriptors = {
            name: value
            for name, value in (("image", image), ("audio", audio))
            if value is not None
        }
        if not descriptors:
            raise ValueError("Choose an image or sound cue.")
        vectors = {name: _VECTORS[name](value) for name, value in descriptors.items()}
        object.__setattr__(
            self, "_image", _copy_summary("image", image) if image is not None else None
        )
        object.__setattr__(
            self, "_audio", _copy_summary("audio", audio) if audio is not None else None
        )
        object.__setattr__(self, "_vectors", vectors)

    @classmethod
    def from_files(cls, *, image=None, audio=None):
        """Read local media once. Keep summaries without filenames or raw input."""
        visual = acoustic = None
        if image is not None:
            try:
                visual = encode_image(image, visual_memory=True)["features"]["visual_memory"]
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                raise ValueError("Choose a readable image of at most 32 megapixels.") from None
        if audio is not None:
            try:
                acoustic = encode_audio(audio, audio_memory=True)["features"].get("audio_memory")
            except (OSError, ValueError, EOFError, WaveError):
                raise ValueError(
                    "Choose a readable mono PCM16 WAV at 8 to 48 kHz, up to 120 seconds."
                ) from None
            if acoustic is None:
                raise ValueError("Choose at least 100 ms of sound with measurable band energy.")
        return cls(image=visual, audio=acoustic)

    @property
    def image(self):
        return _copy_summary("image", self._image) if self._image is not None else None

    @property
    def audio(self):
        return _copy_summary("audio", self._audio) if self._audio is not None else None

    @property
    def modalities(self):
        return tuple(self._vectors)

    def similarities(self, record):
        """Return scalar similarities only when every supplied sensory cue matches."""
        descriptors = _descriptors(record)
        return self._match(
            lambda channel: (
                _VECTORS[channel](descriptors[channel]) if channel in descriptors else None
            )
        )

    def requirements(self, example):
        """Explain the contribution of each required summary for a private rehearsal."""
        report = {}
        for channel, query in example._vectors.items():
            vector = self._vectors.get(channel)
            similarity = None if vector is None else min(1.0, float(query @ vector))
            floor = _MIN_SIMILARITY[channel]
            report[channel] = {
                "similarity": similarity,
                "threshold": floor,
                "passed": similarity is not None and similarity >= floor,
            }
        return report

    def agreement(self, example):
        """Score the weakest required channel in a reminder example, or abstain."""
        scores = example._match(self._vectors.get)
        if scores is None:
            return None
        return min(
            (score - _MIN_SIMILARITY[channel]) / (1.0 - _MIN_SIMILARITY[channel])
            for channel, score in scores.items()
        )

    def _match(self, lookup):
        scores = {}
        for channel, query in self._vectors.items():
            vector = lookup(channel)
            if vector is None:
                return None
            similarity = min(1.0, float(query @ vector))
            if similarity < _MIN_SIMILARITY[channel]:
                return None
            scores[channel] = similarity
        return scores


def _strength(similarities):
    """Sum the similarities after rebasing each passing range to [0, 1]."""
    return sum(
        (score - _MIN_SIMILARITY[channel]) / (1.0 - _MIN_SIMILARITY[channel])
        for channel, score in similarities.items()
    )
