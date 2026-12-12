"""Check gaze projection, time coverage and the owner-reviewed Aria import."""

import argparse
import json
from datetime import timedelta
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from aitwin import aria, aria_stream, field
from aitwin.aria_gaze import CallbackGaze, RecordedGaze
from aitwin.vault import Vault
from aitwin.visual_memory import GAZE_VISUAL_MEMORY, encode_visual

_START = 12_000_000_000
_END = _START + 40_000_000


def _gaze(offset_ns=2_000_000, point=(40, 32, 1)):
    return SimpleNamespace(
        tracking_timestamp=timedelta(microseconds=(_START + offset_ns) // 1_000),
        combined_gaze_valid=True,
        spatial_gaze_point_valid=True,
        spatial_gaze_point_in_cpf=np.array(point),
    )


def _calibration(width=128, height=64):
    camera = SimpleNamespace(
        project=lambda point: point[:2],
        get_image_size=lambda: (width, height),
    )
    transform = SimpleNamespace(inverse=lambda: np.eye(3))
    return SimpleNamespace(
        get_camera_calib=lambda label: camera,
        get_transform_cpf_sensor=lambda label: transform,
    )


@pytest.fixture
def pixels():
    y, x = np.indices((64, 128))
    axis = np.where(x < 64, x, y)
    return np.repeat(((axis // 4 % 2) * 255).astype(np.uint8)[..., None], 3, axis=2)


class _Provider:
    def __init__(self, pixels, gaze=None, calibration=None):
        self.pixels = pixels
        self.gaze = _gaze() if gaze is None else gaze
        self.calibration = _calibration() if calibration is None else calibration
        self.gaze_reads = 0

    def get_stream_id_from_label(self, label):
        assert label in {"camera-rgb", "eyegaze"}
        return label

    def get_num_data(self, stream):
        return 1

    def get_first_time_ns(self, stream, domain):
        return _START

    def get_last_time_ns(self, stream, domain):
        return _START

    def get_device_calibration(self):
        return self.calibration

    def get_image_data_by_time_ns(self, stream, start_ns, domain, after):
        assert (stream, start_ns, domain, after) == ("camera-rgb", _START, "device", "after")
        image = SimpleNamespace(is_valid=lambda: True, to_numpy_array=lambda: self.pixels)
        return image, SimpleNamespace(capture_timestamp_ns=_START)

    def get_eye_gaze_data_by_time_ns(self, stream, start_ns, domain, after):
        assert (stream, start_ns, domain, after) == ("eyegaze", _START, "device", "after")
        self.gaze_reads += 1
        return self.gaze


def test_recorded_gaze_uses_rgb_calibration_and_a_bounded_crop(pixels):
    provider = _Provider(pixels)
    first = RecordedGaze(provider, "device", "after").describe(pixels, _START, _END)
    with Image.fromarray(pixels[24:40, 32:48]) as expected:
        assert first == encode_visual(expected)
    provider.gaze = _gaze(point=(88, 32, 1))
    second = RecordedGaze(provider, "device", "after").describe(pixels, _START, _END)
    assert first["colors"] == second["colors"]
    assert first["spectrum"] != second["spectrum"]
    assert set(first) == {"version", "colors", "trend", "spectrum"}


@pytest.mark.parametrize(
    "change",
    [
        {"combined_gaze_valid": False},
        {"spatial_gaze_point_valid": False},
        {"spatial_gaze_point_in_cpf": (30, 20, -1)},
        {"spatial_gaze_point_in_cpf": (128, 20, 1)},
        {"spatial_gaze_point_in_cpf": (float("nan"), 20, 1)},
        {"tracking_timestamp": timedelta(microseconds=_START // 1000 - 1)},
        {"tracking_timestamp": timedelta(microseconds=_END // 1000)},
    ],
)
def test_invalid_or_out_of_window_gaze_contributes_no_descriptor(pixels, change):
    gaze = _gaze()
    vars(gaze).update(change)
    provider = _Provider(pixels, gaze)
    assert RecordedGaze(provider, "device", "after").describe(pixels, _START, _END) is None
    provider = _Provider(pixels, calibration=_calibration(width=130))
    assert RecordedGaze(provider, "device", "after").describe(pixels, _START, _END) is None


def test_direct_import_checks_protected_gaze_coverage_before_reading(
    tmp_path, monkeypatch, pixels, capsys
):
    path = tmp_path / "private.vrs"
    path.write_bytes(b"synthetic source for authenticated range")
    provider = _Provider(pixels)
    monkeypatch.setattr(aria, "_sdk", lambda: (lambda _: provider, "device", "after"))
    parser = argparse.ArgumentParser()
    aria.add_arguments(parser)
    base = [str(path), "--first-frame-at", "2026-01-01T00:00:00Z", "--interval-seconds", ".05"]
    assert (
        GAZE_VISUAL_MEMORY
        not in next(
            aria.frame_drafts(path, first_frame_at="2026-01-01T00:00:00Z", interval_seconds=0.05)
        )["features"]
    )
    assert provider.gaze_reads == 0
    (ordinary,) = aria.frame_drafts(
        path,
        first_frame_at="2026-01-01T00:00:00Z",
        interval_seconds=0.05,
        gaze_memory=True,
        _replay_blocks=((2_000_000, 3_000_000),),
    )
    assert ordinary["features"]["rgb_offset_ns"] == 0
    assert GAZE_VISUAL_MEMORY not in ordinary["features"]
    assert provider.gaze_reads == 0

    with Vault.create(tmp_path / "owner.vault", "synthetic") as vault:
        options = parser.parse_args([*base, "--gaze-memory", "--use", "recall"])
        monkeypatch.setattr("builtins.input", lambda _: "s")
        result = aria.review_import(options, vault)
        assert result["gaze_proposed"] == 1
        (record,) = vault.records()
        assert record["uses"] == ["recall"]
        assert set(record["features"][GAZE_VISUAL_MEMORY]) == {
            "version",
            "colors",
            "trend",
            "spectrum",
        }
        assert record["features"]["aria_coverage_us"] == 40_000
        receipt = json.dumps(record)
        assert "tracking_timestamp" not in receipt and "spatial_gaze_point" not in receipt
        assert str(path) not in receipt
        vault.withdraw([record["id"]], revision=vault.revision(), block_replay=True)
        monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Protected review was shown"))
        result = aria.review_import(options, vault)
        assert result["replay_blocked"] == 1 and result["gaze_proposed"] == 0
        assert provider.gaze_reads == 1
        assert str(path) not in capsys.readouterr().out


def test_native_transport_routes_only_matching_live_gaze_and_drops_it_at_close(pixels):
    session_stop = Event()
    gaze = CallbackGaze(0.2)
    callbacks = aria_stream._Callbacks(session_stop, None, None, "selected", gaze)
    callbacks.calibration(_calibration(), "different")
    callbacks.calibration(_calibration(), "selected")
    callbacks.gaze(_gaze(point=(88, 32, 1)), "selected")
    callbacks.enabled.set()
    callbacks.gaze(_gaze(point=(88, 32, 1)), "different")
    callbacks.gaze(_gaze(), "selected")
    expected = RecordedGaze(_Provider(pixels), "device", "after").describe(pixels, _START, _END)
    assert gaze.describe(pixels, _START, _END, session_stop, perf_counter() + 1) == expected
    session_stop.set()
    assert gaze.describe(pixels, _START, _END, session_stop, perf_counter() + 1) is None
    gaze.close()
    session_stop.clear()
    callbacks.gaze(_gaze(), "selected")
    assert gaze.describe(pixels, _START, _END, session_stop, perf_counter() + 1) is None


def test_public_capture_mode_discloses_gaze_only_if_selected():
    parser = argparse.ArgumentParser()
    field.add_arguments(parser)
    base = [
        "--mode",
        "paired",
        "--duration-seconds",
        "1",
        "--interval-seconds",
        "1",
        "--clip-seconds",
        ".15",
    ]
    hardware = [
        "--aria-serial",
        "owner",
        "--aria-profile",
        "profile",
        "--aria-cert-name",
        "certificate",
        "--aria-rate",
        "16000",
    ]
    assert (
        field.public_sensor_mode(field.session_plan(parser.parse_args(base + hardware))) == "aria"
    )
    plan = field.session_plan(parser.parse_args(base + hardware + ["--aria-gaze-memory"]))
    assert plan.aria.gaze_memory and field.public_sensor_mode(plan) == "aria_gaze"
    with pytest.raises(ValueError, match="--aria-serial or --aria-replay"):
        field.session_plan(parser.parse_args(base + ["--aria-gaze-memory"]))
