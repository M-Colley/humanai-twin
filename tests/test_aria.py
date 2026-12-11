import argparse
import hashlib
import os
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aitwin import aria
from aitwin.vault import Vault


class Provider:
    def __init__(self):
        self.times = [1700000000, 1720000879, 1755000321]
        self.queries = []

    def get_stream_id_from_label(self, label):
        assert label == "camera-rgb"
        return "stream"

    def get_num_data(self, stream):
        return len(self.times)

    def get_first_time_ns(self, stream, domain):
        return self.times[0]

    def get_last_time_ns(self, stream, domain):
        return self.times[-1]

    def get_image_data_by_time_ns(self, stream, target, domain, option):
        assert (stream, domain, option) == ("stream", "device", "after")
        self.queries.append(target)
        actual = next(t for t in self.times if t >= target)
        image = SimpleNamespace(
            is_valid=lambda: True,
            to_numpy_array=lambda: np.zeros((4, 3, 3), dtype=np.uint8),
        )
        return image, SimpleNamespace(capture_timestamp_ns=actual)


@pytest.fixture
def recording(tmp_path, monkeypatch):
    path = tmp_path / "private-recording.vrs"
    path.touch()
    provider = Provider()
    monkeypatch.setattr(aria, "_sdk", lambda: (lambda _path: provider, "device", "after"))
    return path, provider


def test_sampling_uses_returned_capture_time_and_discards_raw_data(recording):
    path, provider = recording
    drafts = list(
        aria.frame_drafts(
            path,
            first_frame_at="2026-01-02T01:00:00+01:00",
            interval_seconds=0.02,
            offset_seconds=0.001,
            max_frames=10,
        )
    )
    assert provider.queries == [1701000000, 1740000879]
    assert [d["occurred_at"] for d in drafts] == [
        "2026-01-02T00:00:00.020000+00:00",
        "2026-01-02T00:00:00.055000+00:00",
    ]
    assert [d["features"]["rgb_offset_ns"] for d in drafts] == [20000879, 55000321]
    assert all(d["features"]["palette"] == ["#000000"] and d["uses"] == [] for d in drafts)
    assert str(path) not in str(drafts)
    assert (
        len(
            list(
                aria.frame_drafts(
                    path,
                    first_frame_at="2026-01-02T00:00:00Z",
                    interval_seconds=0.01,
                    max_frames=1,
                )
            )
        )
        == 1
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"first_frame_at": "2026-01-02T00:00:00"},
        {"interval_seconds": 0},
        {"offset_seconds": -1},
        {"max_frames": 121},
        {"interval_seconds": float("nan")},
    ],
)
def test_refuses_unanchored_or_unbounded_requests(recording, changes):
    path, provider = recording
    options = dict(first_frame_at="2026-01-02T00:00:00Z", interval_seconds=1)
    with pytest.raises(ValueError):
        list(aria.frame_drafts(path, **(options | changes)))
    assert not provider.queries


def test_interactive_import_saves_only_explicitly_accepted_drafts(
    recording, tmp_path, monkeypatch
):
    path, _ = recording
    parser = argparse.ArgumentParser()
    aria.add_arguments(parser)
    args = parser.parse_args(
        [
            str(path),
            "--first-frame-at",
            "2026-01-02T00:00:00Z",
            "--interval-seconds",
            "0.01",
            "--use",
            "recall",
        ]
    )
    answers = iter(["", "e", "My edited observation", "c", "s", "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        result = aria.review_import(args, vault)
        assert result["reviewed"] == 3 and len(result["saved_ids"]) == 1
        (item,) = vault.records()
        assert item["id"] == result["saved_ids"][0]
        assert item["description"] == "My edited observation"
        assert item["features"] == {} and item["uses"] == ["recall"]


def test_upstream_synthetic_vrs_fixture():
    path = os.environ.get("AITWIN_ARIA_TEST_VRS")
    if not path:
        pytest.skip("Set AITWIN_ARIA_TEST_VRS to the pinned upstream synthetic_video.vrs.")
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == (
        "78b4ea7cbd6566247170c6b35bbb78d5bdfe8d96702a54ccf4a96a02c6fce4b8"
    )
    drafts = list(
        aria.frame_drafts(
            path,
            first_frame_at="2026-01-01T12:00:00Z",
            interval_seconds=0.04,
            max_frames=4,
        )
    )
    assert len(drafts) >= 2
    assert drafts[0]["occurred_at"] == "2026-01-01T12:00:00+00:00"
    assert all(0 < len(draft["features"]["palette"]) <= 4 for draft in drafts)
    offsets = [draft["features"]["rgb_offset_ns"] for draft in drafts]
    assert offsets[0] == 0
    assert all(b - a >= 40000000 for a, b in zip(offsets, offsets[1:]))


def test_native_pcm_reader_selects_channel_and_preserves_coverage():
    times = np.arange(13) * 125000
    channels = np.column_stack((np.arange(13), -np.arange(13))) * 65536
    muted = [0, 0]

    def chunk(stream, index):
        subset = slice(0, 5) if index == 0 else slice(5, None)
        return (
            SimpleNamespace(data=channels[subset].ravel()),
            SimpleNamespace(capture_timestamps_ns=times[subset], audio_muted=muted[index]),
        )

    provider = SimpleNamespace(
        get_stream_id_from_label=lambda name: "mic",
        get_num_data=lambda s: 2,
        get_audio_configuration=lambda s: SimpleNamespace(
            num_channels=2, sample_rate=8000, sample_format=13
        ),
        get_index_by_time_ns=lambda *args: 0,
        get_audio_data_by_index=chunk,
    )
    mic = aria._Microphone(provider, "device", "after", 1)
    clip, coverage = mic.clip(125000, 0.001, 125000)
    with clip, wave.open(clip) as wav:
        assert wav.getframerate() == 8000 and wav.getnframes() == 8
        assert np.frombuffer(wav.readframes(8), "<i2").tolist() == list(range(-1, -9, -1))
    assert coverage == {
        "audio_status": "complete",
        "audio_channel": 1,
        "audio_offset_ns": 0,
        "audio_last_offset_ns": 875000,
    }
    muted[1] = 1
    assert mic.clip(125000, 0.001, 0)[1]["audio_status"] == "muted"
    muted[1] = 0
    times[5:] += 250000
    assert mic.clip(125000, 0.001, 0)[1]["audio_status"] == "discontinuous"
    assert mic.clip(2500000, 0.001, 0)[1]["audio_status"] == "uncovered"
    with pytest.raises(ValueError, match="microphone channel"):
        aria._Microphone(provider, "device", "after", 2)


def test_reviewed_rgb_and_mic_episodes_from_physical_calibration_fixture(tmp_path, monkeypatch):
    path = os.environ.get("AITWIN_ARIA_CALIBRATION_VRS")
    if not path:
        pytest.skip(
            "Set AITWIN_ARIA_CALIBRATION_VRS to pinned aria_unit_test_sequence_calib.vrs."
        )
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == (
        "c92c30697b07833728bcfb64f9a5f4c735125f6d3f05232e0e380148c470b5c4"
    )
    parser = argparse.ArgumentParser()
    aria.add_arguments(parser)
    args = parser.parse_args(
        [
            path,
            "--first-frame-at",
            "2026-01-01T12:00:00Z",
            "--interval-seconds",
            "0.04",
            "--max-frames",
            "7",
            "--audio-seconds",
            "0.03",
            "--visual-memory",
            "--episodes",
            "--use",
            "recall",
        ]
    )
    # First group precedes microphone coverage. Save the next group and skip further proposals.
    answers = iter(["n", "s"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers, "n"))
    destination = tmp_path / "owner.db"
    with Vault.create(destination, "owner") as vault:
        outcome = aria.review_import(args, vault)
    with Vault.open(destination, "owner") as vault:
        (event,) = vault.records()
    assert event["id"] == outcome["saved_ids"][0] and event["uses"] == ["recall"]
    features = event["features"]
    assert "aria-rgb-mic+" in features["episode"]["representative_encoder"]
    assert features["visual_memory"]["version"] == 1 and features["audio_status"] == "complete"
    assert (
        features["episode"]["first_rgb_offset_ns"] == 100000625 and features["audio_channel"] == 0
    )
    assert 0 <= features["audio_offset_ns"] - features["rgb_offset_ns"] < 22000
    assert 29970000 <= features["audio_last_offset_ns"] - features["audio_offset_ns"] < 30000000
    assert features["duration_seconds"] == 0.03 and -65 < features["rms_dbfs"] < -35
    assert str(path) not in str(event) and 0 not in outcome["slot_ids"]


def test_native_sound_summary_is_opt_in_and_replay_preserves_approval(tmp_path, monkeypatch):
    path = os.environ.get("AITWIN_ARIA_CALIBRATION_VRS")
    if not path:
        pytest.skip("Set AITWIN_ARIA_CALIBRATION_VRS to the pinned calibration recording.")
    parser = argparse.ArgumentParser()
    aria.add_arguments(parser)
    args = parser.parse_args(
        [
            path,
            *"--first-frame-at 2026-01-01T12:00:00Z --offset-seconds 0.1 --interval-seconds 0.2 "
            "--audio-seconds 0.15 --max-frames 1 --audio-memory --use recall".split(),
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _: "s")
    with Vault.create(tmp_path / "native-audio.vault", "owner") as vault:
        saved = aria.review_import(args, vault)
        assert saved["added"] == 1
        (record,) = vault.records()
        summary = record["features"]["audio_memory"]
        assert summary["version"] == 1 and sum(summary["bands"]) == 20
        args.audio_memory = False
        args.use = ["create"]
        replayed = aria.review_import(args, vault)
        assert replayed["already_present"] == 1
        assert replayed["saved_ids"] == saved["saved_ids"]
        assert vault.records() == [record]
