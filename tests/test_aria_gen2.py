import wave
from types import SimpleNamespace

import numpy as np
import pytest

from aitwin import aria


class DecodedAudio:
    """Model the SDK's decoded interleaved int32 values and independent timestamps."""

    def __init__(self, rate, sample_format=5):
        self.rate = rate
        self.sample_format = sample_format
        self.amplitude = 32767
        samples = np.arange(3 * rate // 1000)
        self.times = 1_000_000_000 + samples * 10**9 // rate
        self.split = rate // 1000
        self.data = np.column_stack((np.arange(samples.size), -np.arange(samples.size)))
        self.muted = [False, False]
        self.reads = []

    def get_stream_id_from_label(self, label):
        assert label == "mic"
        return "mic"

    def get_num_data(self, stream):
        return 2

    def get_audio_configuration(self, stream):
        return SimpleNamespace(
            num_channels=2, sample_rate=self.rate, sample_format=self.sample_format
        )

    def get_index_by_time_ns(self, stream, start, domain, option):
        return int(np.searchsorted(self.times[[self.split - 1, -1]], start))

    def get_audio_data_by_index(self, stream, index):
        self.reads.append(index)
        group = slice(0, self.split) if index == 0 else slice(self.split, None)
        return (
            SimpleNamespace(data=self.data[group].ravel(), max_amplitude=self.amplitude),
            SimpleNamespace(
                capture_timestamps_ns=self.times[group], audio_muted=self.muted[index]
            ),
        )


@pytest.mark.parametrize("rate", [16000, 48000])
def test_decoded_signed_16_bit_audio_uses_exact_device_time_and_preserves_amplitudes(rate):
    source = DecodedAudio(rate)
    start = source.split // 2
    source.data[start : start + 2, 1] = (-32768, 32767)
    mic = aria._Microphone(source, "device", "after", 1)
    assert source.reads == [0]
    clip, coverage = mic.clip(int(source.times[start]), 0.001, int(source.times[0]))
    assert clip is not None
    with clip, wave.open(clip) as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, rate)
        assert wav.getnframes() == source.split
        expected = source.data[start : start + source.split, 1].astype("<i2").tobytes()
        assert wav.readframes(wav.getnframes()) == expected
    assert coverage == {
        "audio_status": "complete",
        "audio_channel": 1,
        "audio_offset_ns": int(source.times[start] - source.times[0]),
        "audio_last_offset_ns": int(source.times[start + source.split - 1] - source.times[0]),
    }


def test_missing_per_sample_timestamps_cannot_extend_gen2_record_coverage():
    source = DecodedAudio(16000)
    get_block = source.get_audio_data_by_index

    def sparse_clock(stream, index):
        chunk, record = get_block(stream, index)
        if index == 1:
            record.capture_timestamps_ns = record.capture_timestamps_ns[[-1]]
        return chunk, record

    source.get_audio_data_by_index = sparse_clock
    mic = aria._Microphone(source, "device", "after", 0)
    clip, coverage = mic.clip(int(source.times[8]), 0.001, int(source.times[0]))
    assert clip is None
    assert coverage == {"audio_status": "discontinuous", "audio_channel": 0}


@pytest.mark.parametrize("status", ["muted", "discontinuous"])
def test_gen2_clip_rejects_mute_or_sample_gap(status):
    source = DecodedAudio(16000)
    if status == "muted":
        source.muted[1] = True
    else:
        source.times[source.split :] += 125_000
    mic = aria._Microphone(source, "device", "after", 0)
    clip, coverage = mic.clip(int(source.times[8]), 0.001, int(source.times[0]))
    assert clip is None
    assert coverage == {"audio_status": status, "audio_channel": 0}


@pytest.mark.parametrize(
    ("amplitude", "sample", "error"),
    [
        (2**31 - 1, 0, "did not return decoded 16-bit"),
        (32767, 32768, "Invalid interleaved"),
    ],
)
def test_gen2_rejects_sample_values_outside_the_sdk_decode_contract(amplitude, sample, error):
    source = DecodedAudio(16000)
    source.amplitude = amplitude
    source.data[8, 0] = sample
    mic = aria._Microphone(source, "device", "after", 0)
    with pytest.raises(ValueError, match=error):
        mic.clip(int(source.times[8]), 0.001, int(source.times[0]))


def test_gen1_keeps_signed_shift_at_full_scale_and_for_fractional_pcm16_values():
    source = DecodedAudio(16000, sample_format=13)
    source.amplitude = 2**31 - 1
    source.data[:5, 0] = [-(2**31), -65537, -1, 65535, 2**31 - 1]
    mic = aria._Microphone(source, "device", "after", 0)
    assert source.reads == []
    clip, _ = mic.clip(int(source.times[0]), 0.001, int(source.times[0]))
    assert clip is not None
    with clip, wave.open(clip) as wav:
        assert wav.readframes(5) == np.array([-32768, -2, -1, 0, 32767], dtype="<i2").tobytes()


def test_incompatible_reader_error_retains_sdk_diagnostic(tmp_path, monkeypatch):
    recording = tmp_path / "recording.vrs"
    recording.touch()
    failure = RuntimeError("Unrecognized camera label for Aria: slam-front-left")

    def open_recording(_path):
        raise failure

    monkeypatch.setattr(aria, "_sdk", lambda: (open_recording, "device", "after"))
    with pytest.raises(ValueError, match="reader compatibility.*slam-front-left") as raised:
        list(
            aria.frame_drafts(
                recording, first_frame_at="2026-01-01T00:00:00Z", interval_seconds=1.0
            )
        )
    assert raised.value.__cause__ is failure
