import io
import wave

import numpy as np
import pytest
from PIL import Image

from aitwin.audio_memory import VECTOR_SIZE, audio_vector, describe_audio, descriptor_from
from aitwin.audio_memory import encode_audio_memory as encode
from aitwin.capture import encode_audio, encode_episode


def tone(frequency, *, rate=16000, duration=0.5, amplitude=0.08, phase=0):
    time = np.arange(round(duration * rate)) / rate
    return amplitude * np.sin(2 * np.pi * frequency * time + phase)


def pcm_wav(samples, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(np.rint(samples * 32767).astype("<i2").tobytes())
    buffer.seek(0)
    return buffer


def image_stream():
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "green").save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 48000])
def test_fixed_bands_survive_rate_phase_amplitude_and_within_band_shift(rate):
    low = encode(tone(250, rate=rate), rate)
    high = encode(tone(1250, rate=rate), rate)
    assert low == encode(tone(290, rate=rate, amplitude=0.2, phase=1.3), rate)
    assert high == encode(tone(1380, rate=rate, amplitude=0.125, phase=0.9), rate)
    assert low == {"version": 1, "bands": [0, 20, 0, 0, 0, 0]}
    assert high == {"version": 1, "bands": [0, 0, 0, 0, 20, 0]}
    assert np.linalg.norm(audio_vector(high)) == pytest.approx(1)
    assert np.dot(audio_vector(low), audio_vector(high)) == pytest.approx(0)
    assert describe_audio(low) == "160 to 320 Hz 100%"


def test_quantized_mixed_spectrum_describes_owner_visible_energy():
    samples = tone(260, amplitude=0.08) + tone(1300, amplitude=0.08)
    descriptor = encode(samples, 16000)
    assert descriptor == {"version": 1, "bands": [0, 10, 0, 0, 10, 0]}
    assert np.square(audio_vector(descriptor)) == pytest.approx([0, 0.5, 0, 0, 0.5, 0])
    assert describe_audio(descriptor) == "160 to 320 Hz 50%, 1000 to 2000 Hz 50%"


def test_broadband_sound_keeps_a_summary_at_the_highest_supported_rate():
    samples = np.random.default_rng(9).uniform(-0.07, 0.07, 48000)
    descriptor = encode(samples, 48000)
    assert descriptor is not None
    assert sum(descriptor["bands"]) == 20
    assert descriptor["bands"][-1] > descriptor["bands"][0]


def test_silence_short_clips_dc_and_out_of_band_audio_omit_the_descriptor():
    for samples in (
        np.zeros(8000),
        np.full(8000, 0.5),
        tone(250, duration=0.09),
        tone(250, amplitude=1e-6),
        tone(20),
        tone(6000),
    ):
        assert encode(samples, 16000) is None
    assert encode(tone(250, duration=0.1), 16000) is not None
    assert (
        "audio_memory"
        not in encode_audio(pcm_wav(tone(250, duration=0.09)), audio_memory=True)["features"]
    )


@pytest.mark.parametrize(
    "samples,rate",
    [
        (np.zeros((1, 1000)), 16000),
        ([None], 16000),
        ([True], 16000),
        ([np.nan], 16000),
        ([0, 1.1], 16000),
        ([0], 4000),
    ],
)
def test_invalid_samples_and_rates_refuse_encoding(samples, rate):
    with pytest.raises(ValueError):
        encode(samples, rate)


@pytest.mark.parametrize(
    "bad",
    [
        {"version": True, "bands": [0, 20, 0, 0, 0, 0]},
        {"version": 2, "bands": [0, 20, 0, 0, 0, 0]},
        {"version": 1, "bands": [0, 20, 0, 0, 0]},
        {"version": 1, "bands": [0, 10, 0, 0, 0, 0]},
        {"version": 1, "bands": [0, 20, 0, 0, False, 0]},
        {"version": 1, "bands": [0, 20, 0, 0, 0, 0.0]},
        {"version": 1, "bands": [0, 20, 0, 0, 0, 0], "samples": [0.1]},
        None,
    ],
)
def test_invalid_persisted_descriptors_are_treated_as_absent(bad):
    assert descriptor_from({"features": {"audio_memory": bad}}) is None
    assert descriptor_from({"features": []}) is None
    assert descriptor_from(None) is None
    with pytest.raises(ValueError):
        describe_audio(bad)
    with pytest.raises(ValueError):
        audio_vector(bad)


def test_capture_keeps_audio_memory_opt_in_and_leaves_grants_unchanged():
    samples = tone(250)
    ordinary = encode_audio(pcm_wav(samples))
    acoustic = encode_audio(pcm_wav(samples), audio_memory=True)
    paired = encode_episode(image_stream(), pcm_wav(samples), audio_memory=True)
    paired_default = encode_episode(image_stream(), pcm_wav(samples))
    assert descriptor_from(ordinary) is None and descriptor_from(paired_default) is None
    descriptor = descriptor_from(acoustic)
    assert descriptor is not None and len(descriptor["bands"]) == VECTOR_SIZE
    assert descriptor_from(paired) == descriptor
    assert acoustic["description"] == ordinary["description"]
    assert acoustic["uses"] == paired["uses"] == []
    assert acoustic["features"] == {**ordinary["features"], "audio_memory": descriptor}
    assert acoustic["encoder"] == ordinary["encoder"] + "+audio-memory-v1"
