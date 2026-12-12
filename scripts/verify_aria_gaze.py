"""Verify the native Aria Gen 2 gaze import, replay, and owner review paths."""

import argparse
import json
import os
import tempfile
from datetime import datetime, timedelta
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image
from verify_aria_callbacks import (
    ANCHOR,
    ARIA_TOOLS,
    CHANNEL,
    CLIENT_SDK,
    PASSWORD,
    RATE,
    _owner_command,
    _snapshot,
)
from verify_aria_gen2 import FIXTURE_SHA256

from aitwin.vault import Vault
from aitwin.visual_memory import GAZE_VISUAL_MEMORY, descriptor_from, encode_visual, visual_vector


def native_reference(fixture):
    """Derive the matching time and image region with the pinned native provider."""
    from projectaria_tools.core.calibration import CpfType
    from projectaria_tools.core.data_provider import create_vrs_data_provider

    provider = create_vrs_data_provider(str(fixture))
    assert provider is not None
    rgb = provider.get_stream_id_from_label("camera-rgb")
    gaze = provider.get_stream_id_from_label("eyegaze")
    assert provider.get_num_data(rgb) == 3 and provider.get_num_data(gaze) == 9
    image, record = provider.get_image_data_by_index(rgb, 0)
    sample = provider.get_eye_gaze_data_by_index(gaze, 0)
    assert sample.combined_gaze_valid and sample.spatial_gaze_point_valid
    sample_ns = sample.tracking_timestamp // timedelta(microseconds=1) * 1000
    offset_ns = sample_ns - record.capture_timestamp_ns
    assert offset_ns == 1_037_937, offset_ns

    calibration = provider.get_device_calibration()
    camera = calibration.get_camera_calib("camera-rgb")
    to_camera = calibration.get_transform_cpf_sensor(
        "camera-rgb", False, CpfType.SvdBased
    ).inverse()
    pixel = camera.project(to_camera @ sample.spatial_gaze_point_in_cpf)
    assert pixel is not None and np.allclose(pixel, (737.951, 972.394), atol=0.02), pixel
    pixels = image.to_numpy_array()
    assert pixels.shape == (1512, 2016, 3) and pixels.dtype == np.uint8
    x, y = map(int, pixel)
    radius = min(pixels.shape[:2]) // 8
    with Image.fromarray(pixels[y - radius : y + radius, x - radius : x + radius]) as crop:
        descriptor = encode_visual(crop)
    return descriptor, offset_ns


def _review(vault, recording, *, source, gaze, answers):
    if source == "import":
        args = [
            "aria",
            str(recording),
            "--first-frame-at",
            ANCHOR,
            "--interval-seconds",
            "0.2",
            "--max-frames",
            "1",
        ]
        if gaze:
            args.append("--gaze-memory")
    else:
        args = [
            "session",
            "--aria-replay",
            str(recording),
            "--aria-first-frame-at",
            ANCHOR,
            "--aria-replay-speed",
            "0",
            "--mode",
            "paired",
            "--duration-seconds",
            "1.0",
            "--interval-seconds",
            "1.0",
            "--clip-seconds",
            "0.15",
            "--aria-channel",
            str(CHANNEL),
            "--aria-rate",
            str(RATE),
        ]
        if gaze:
            args.append("--aria-gaze-memory")
    return _owner_command(
        vault,
        [*args, "--visual-memory", "--use", "recall"],
        "saved_ids",
        answers=answers,
        cwd=vault.parent,
    )


def _approved(vault, record_ids):
    (record,) = _snapshot(vault)[1]
    assert record_ids == [record["id"]] and record["uses"] == ["recall"]
    assert datetime.fromisoformat(record["occurred_at"]) == datetime.fromisoformat(ANCHOR)
    assert record["features"]["rgb_offset_ns"] == 0
    assert descriptor_from(record) is not None
    return record


def _withdraw(vault, record, offset_ns):
    anchor = datetime.fromisoformat(ANCHOR)
    sample_start = anchor + timedelta(microseconds=offset_ns // 1000)
    sample_end = anchor + timedelta(microseconds=(offset_ns + 999) // 1000 + 1)
    args = [
        "withdraw",
        "--since",
        sample_start.isoformat(),
        "--before",
        sample_end.isoformat(),
        "--forget",
        "--block-replay",
    ]
    before = _snapshot(vault)
    preview = _owner_command(vault, args, "confirmation", cwd=vault.parent)
    assert [target["id"] for target in preview["targets"]] == [record["id"]], preview
    assert _snapshot(vault) == before
    receipt = _owner_command(
        vault,
        [*args, "--confirm", preview["confirmation"]],
        "blocked_replay_ids",
        cwd=vault.parent,
    )
    assert receipt["changed_ids"] == receipt["blocked_replay_ids"] == [record["id"]]
    assert not _snapshot(vault)[1]


def verify(fixture, folder, reference, offset_ns):
    ordinary, redacted, direct, callback = (
        folder / f"{name}.vault" for name in ("ordinary", "redacted", "direct", "callback")
    )
    for vault in (ordinary, redacted, direct, callback):
        with Vault.create(vault, PASSWORD):
            pass

    receipt = _review(ordinary, fixture, source="import", gaze=False, answers=("s",))
    assert "gaze_proposed" not in receipt
    ordinary_record = _approved(ordinary, receipt["saved_ids"])
    assert GAZE_VISUAL_MEMORY not in ordinary_record["features"]

    receipt = _review(redacted, fixture, source="import", gaze=True, answers=("g", "s"))
    assert receipt["gaze_proposed"] == 1
    redacted_record = _approved(redacted, receipt["saved_ids"])
    assert GAZE_VISUAL_MEMORY not in redacted_record["features"]

    for vault, source, prefix in ((direct, "import", ()), (callback, "replay", ("START",))):
        empty = _snapshot(vault)
        declined = _review(vault, fixture, source=source, gaze=True, answers=(*prefix, "n"))
        assert declined["reviewed"] == 1 and not declined["saved_ids"], declined
        assert _snapshot(vault) == empty
        approved = _review(vault, fixture, source=source, gaze=True, answers=(*prefix, "s"))
        assert approved["reviewed"] == 1, approved
        if source == "import":
            assert approved["gaze_proposed"] == 1, approved
        else:
            assert (
                approved["completed"] == 1 and approved["aria_source_status"] == "replay_stopped"
            )
        record = _approved(vault, approved["saved_ids"])
        region = descriptor_from(record, key=GAZE_VISUAL_MEMORY)
        assert region is not None and set(region) == {"version", "colors", "trend", "spectrum"}
        assert region != record["features"]["visual_memory"]
        if source == "import":
            assert reference == region
        else:
            # The streaming SDK and Tools may use different RGB decoders.
            assert visual_vector(reference) @ visual_vector(region) > 0.98

    (direct_record,) = _snapshot(direct)[1]
    _withdraw(direct, direct_record, offset_ns)
    protected = _snapshot(direct)
    renamed = folder / "renamed.vrs"
    copyfile(fixture, renamed)
    for source, answers in (("import", ()), ("replay", ("START",))):
        replayed = _review(direct, renamed, source=source, gaze=True, answers=answers)
        assert replayed["replay_blocked"] == 1 and replayed["reviewed"] == 0, replayed
        assert not replayed["saved_ids"] and _snapshot(direct) == protected

    assert set(folder.iterdir()) == {ordinary, redacted, direct, callback, renamed}
    return {
        "ordinary_import_omitted_gaze": True,
        "reviewer_removed_only_the_gaze_region_before_save": True,
        "declined_reviews_left_both_vaults_unchanged": True,
        "approved_import_and_replay_retained_calibrated_region_statistics": True,
        "withdrawal_after_rgb_blocked_both_import_and_replay": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=os.environ.get("AITWIN_ARIA_GEN2_VRS"))
    args = parser.parse_args()
    if args.fixture is None:
        parser.error("Supply the pinned Gen 2 recording with --fixture or AITWIN_ARIA_GEN2_VRS.")
    fixture = args.fixture.resolve(strict=True)
    with fixture.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != FIXTURE_SHA256:
            parser.error("The Gen 2 recording does not match its pinned SHA-256 digest.")
    for package, expected in (
        ("projectaria-tools", ARIA_TOOLS),
        ("projectaria-client-sdk", CLIENT_SDK),
    ):
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = None
        if installed != expected:
            parser.error(f"Install {package}=={expected} to verify this fixture.")

    reference, offset_ns = native_reference(fixture)
    with tempfile.TemporaryDirectory(prefix="aitwin-aria-gaze-") as directory:
        checks = verify(fixture, Path(directory), reference, offset_ns)
    print(json.dumps({"fixture_sha256": FIXTURE_SHA256, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
