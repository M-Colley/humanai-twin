import argparse
import hashlib
import os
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
