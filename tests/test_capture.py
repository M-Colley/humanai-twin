import io
import json
import wave

import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from aitwin.capture import encode_audio, encode_episode, encode_image, observation


def picture():
    raw = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    info.add_text("location", "private address")
    Image.new("RGB", (8, 8), "#337755").save(raw, format="PNG", pnginfo=info)
    raw.seek(0)
    return raw


def recording(rate=16000, channels=1):
    raw = io.BytesIO()
    with wave.open(raw, "wb") as clip:
        clip.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        clip.writeframes(np.zeros(rate * channels, dtype="<i2").tobytes())
    raw.seek(0)
    return raw


def test_reduced_image_features():
    draft = encode_image(picture())
    assert draft["features"] == {"palette": ["#337755"]}
    assert "private" not in json.dumps(draft)
    assert draft["reaction"] == "unspecified"


def test_silent_pcm_is_finite():
    draft = encode_audio(recording())
    assert draft["features"] == {"duration_seconds": 1.0, "rms_dbfs": None}
    json.dumps(draft, allow_nan=False)


def test_paired_episode():
    draft = encode_episode(picture(), recording())
    assert draft["modality"] == "episode"
    assert draft["features"]["duration_seconds"] == 1
    assert draft["features"]["palette"] == ["#337755"]
    assert "Image" not in draft["features"]


def test_reject_unusable_audio():
    with pytest.raises(ValueError, match="mono"):
        encode_audio(recording(channels=2))
    with pytest.raises(ValueError, match="kHz"):
        encode_audio(recording(rate=4000))
    with pytest.raises(ValueError, match="declared duration"):
        encode_audio(io.BytesIO(recording().getvalue()[:-2]))


def test_timestamp_and_consent():
    record = observation(
        "I liked the forest.",
        tags=["pine", "pine"],
        occurred_at="2025-12-30T14:00:00+02:00",
        uses=[],
    )
    assert record["occurred_at"] == "2025-12-30T12:00:00+00:00"
    assert record["tags"] == ["pine"]
    assert record["uses"] == []
    with pytest.raises(ValueError, match="zone"):
        observation("event", occurred_at="2025-12-30T14:00:00")
    with pytest.raises(ValueError, match="permission"):
        observation("event", uses=["share"])
