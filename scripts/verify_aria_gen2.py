"""Verify native Aria Gen 2 RGB and Opus import through independent CLI processes."""

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timedelta
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile

import numpy as np

from aitwin.audio_memory import descriptor_from
from aitwin.vault import Vault

SDK_VERSION = "2.4.1"
FIXTURE_SHA256 = "85f7cf1253e693d7ce3d936c405a4475d1e14f643463d13b52634773cdaafcf7"
PASSWORD = "synthetic Aria Gen 2 verifier"
ANCHOR = "2026-01-01T12:00:00Z"
ALTERNATE_ANCHOR = "2026-01-02T17:00:00+03:00"
NS = 1_000_000_000
CLIP_NS = 150_000_000
CHANNEL = 7


def native_window(fixture):
    """Choose the first gapless RGB-aligned window with independently read sample times."""
    from projectaria_tools.core.data_provider import create_vrs_data_provider
    from projectaria_tools.core.sensor_data import TimeDomain

    provider = create_vrs_data_provider(str(fixture.resolve()))
    if provider is None:
        raise ValueError("The pinned recording did not open with Project Aria Tools.")
    rgb = provider.get_stream_id_from_label("camera-rgb")
    mic = provider.get_stream_id_from_label("mic")
    if rgb is None or mic is None:
        raise ValueError("The pinned recording must contain camera-rgb and mic streams.")
    config = provider.get_audio_configuration(mic)
    rate = int(config.sample_rate)
    channels = int(config.num_channels)
    sample_format = int(config.sample_format)
    assert (rate, channels, sample_format) == (16000, 8, 5), (
        "Unexpected native audio configuration.",
        rate,
        channels,
        sample_format,
    )
    captures = provider.get_timestamps_ns(rgb, TimeDomain.DEVICE_TIME)
    packets = provider.get_num_data(mic)
    if not captures or packets < 1:
        raise ValueError("The pinned recording has an empty camera or microphone stream.")

    layout = Counter()
    timestamps, channel_samples, packet_ids, muted_flags = [], [], [], []
    for index in range(packets):
        audio, metadata = provider.get_audio_data_by_index(mic, index)
        times = np.asarray(metadata.capture_timestamps_ns, dtype=np.int64)
        values = np.asarray(audio.data)
        samples, remaining = divmod(values.size, channels)
        layout[(int(times.size), samples, bool(metadata.audio_muted))] += 1
        if (
            not samples
            or remaining
            or values.ndim != 1
            or values.dtype.kind != "i"
            or times.shape != (samples,)
            or np.any(np.diff(times) <= 0)
            or audio.max_amplitude != 32767
        ):
            continue
        timestamps.append(times)
        channel_samples.append(values.reshape(samples, channels)[:, CHANNEL])
        packet_ids.extend([index] * samples)
        muted_flags.extend([bool(metadata.audio_muted)] * samples)

    if timestamps:
        times = np.concatenate(timestamps)
        mono = np.concatenate(channel_samples)
        max_gap = 1.5 * NS / rate
        for capture in captures:
            in_window = (capture <= times) & (times < capture + CLIP_NS)
            indices = np.flatnonzero(in_window)
            if not indices.size:
                continue
            selected = times[indices]
            first, last = int(selected[0]), int(selected[-1])
            gaps = np.diff(selected)
            first_packet, last_packet = packet_ids[indices[0]], packet_ids[indices[-1]]
            if (
                first - capture > max_gap
                or capture + CLIP_NS - last > max_gap
                or len(selected) < round(CLIP_NS * rate / NS) - 2
                or len(selected) > round(CLIP_NS * rate / NS) + 2
                or np.any((gaps <= 0) | (gaps > max_gap))
                or first_packet >= last_packet
                or any(muted_flags[i] for i in indices)
            ):
                continue
            rms = float(np.sqrt(np.mean((mono[indices].astype(float) / 32768) ** 2)))
            if not rms:
                continue
            return {
                "sample_rate_hz": rate,
                "channel_count": channels,
                "sample_format": sample_format,
                "audio_channel": CHANNEL,
                "rgb_offset_ns": capture - captures[0],
                "audio_offset_ns": first - captures[0],
                "audio_last_offset_ns": last - captures[0],
                "sample_count": len(selected),
                "first_packet_index": first_packet,
                "last_packet_index": last_packet,
                "native_channel_rms_dbfs": round(20 * math.log10(rms), 1),
            }
    raise ValueError(
        f"No continuous audible {CLIP_NS // 1_000_000} ms RGB-aligned window with per-sample "
        f"timestamps was found. RGB frames={len(captures)}, audio packets={packets}, "
        f"(timestamps, decoded frames, muted) counts={dict(layout)}."
    )


def seek_diagnostic(fixture):
    """Compare decoder histories for one packet from the pinned public recording."""
    from projectaria_tools.core.data_provider import create_vrs_data_provider

    target = 8
    orders = {"cold": [target], "primed": [0, 2, target], "sequential": list(range(target + 1))}
    decoded = {}
    for label, order in orders.items():
        provider = create_vrs_data_provider(str(fixture.resolve()))
        assert provider is not None
        mic = provider.get_stream_id_from_label("mic")
        assert mic is not None and provider.get_num_data(mic) > target
        for index in order:
            chunk, metadata = provider.get_audio_data_by_index(mic, index)
        pcm = np.asarray(chunk.data, dtype=np.int64)
        times = np.asarray(metadata.capture_timestamps_ns, dtype=np.int64)
        assert pcm.shape == (2560,) and times.shape == (320,) and chunk.max_amplitude == 32767
        assert not metadata.audio_muted and np.all(np.diff(times) > 0)
        decoded[label] = pcm, times

    comparisons = {}
    for left, right in (("cold", "primed"), ("cold", "sequential"), ("primed", "sequential")):
        left_pcm, left_times = decoded[left]
        right_pcm, right_times = decoded[right]
        assert np.array_equal(left_times, right_times), "Read order changed capture timestamps."
        delta = left_pcm - right_pcm
        comparisons[f"{left}_vs_{right}"] = {
            "pcm_values_changed": int(np.count_nonzero(delta)),
            "max_absolute_delta_pcm16": int(np.abs(delta).max()),
            "rms_delta_pcm16": float(np.sqrt(np.mean(np.square(delta)))),
        }
    return {"packet_index": target, "read_orders": orders, "comparisons": comparisons}


def cli_review(vault, fixture, window, *, answers, uses, anchor=ANCHOR, summary=True):
    whole, fraction = divmod(window["rgb_offset_ns"], NS)
    command = [
        sys.executable,
        "-m",
        "aitwin.cli",
        "--vault",
        str(vault),
        "--password-stdin",
        "aria",
        str(fixture),
        "--first-frame-at",
        anchor,
        "--offset-seconds",
        f"{whole}.{fraction:09}",
        "--interval-seconds",
        "0.2",
        "--max-frames",
        "1",
        "--audio-seconds",
        str(CLIP_NS / NS),
        "--audio-channel",
        str(window["audio_channel"]),
        "--visual-memory",
        "--use",
        uses,
    ]
    if summary:
        command.append("--audio-memory")
    try:
        result = subprocess.run(
            command,
            input="\n".join((PASSWORD, *answers, "")),
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("The Aria review process timed out.") from None
    if result.returncode:
        raise ValueError(f"The Aria review process exited with status {result.returncode}.")
    decoder = json.JSONDecoder()
    for match in reversed(list(re.finditer(r"\{", result.stdout))):
        try:
            value, _ = decoder.raw_decode(result.stdout, match.start())
        except json.JSONDecodeError:
            continue
        if {"added", "already_present", "overlap_skipped", "saved_ids"} <= value.keys():
            return value
    raise ValueError("The Aria review process did not emit its receipt.")


def snapshot(path):
    with Vault.open(path, PASSWORD) as vault:
        return vault.records_with_revision()


def check_saved(record, window):
    assert record["modality"] == "episode" and record["encoder"].startswith("aria-rgb-mic+")
    assert record["description"] == "Owner-approved Gen 2 field sample"
    assert record["uses"] == ["recall"]
    assert set(record) == {
        "id",
        "schema_version",
        "occurred_at",
        "modality",
        "description",
        "reaction",
        "tags",
        "uses",
        "features",
        "encoder",
    }, "Unexpected fields in the vaulted Gen 2 observation."
    features = record["features"]
    assert set(features) - {"audio_memory"} == {
        "palette",
        "visual_memory",
        "duration_seconds",
        "rms_dbfs",
        "audio_status",
        "audio_channel",
        "audio_offset_ns",
        "audio_last_offset_ns",
        "rgb_offset_ns",
        "aria_coverage_us",
    }, "Unexpected Gen 2 feature keys."
    assert features["audio_status"] == "complete"
    assert features["visual_memory"]["version"] == 1
    samples_per_second = window["sample_rate_hz"]
    assert features["duration_seconds"] == round(window["sample_count"] / samples_per_second, 3)
    rms = features["rms_dbfs"]
    # Opus decode state depends on packet preroll. Allow level changes while rejecting silence
    # or the mistaken use of the Gen 1 32-bit scale on these 16-bit samples.
    assert rms is not None and abs(rms - window["native_channel_rms_dbfs"]) <= 12, (
        "Decoded Gen 2 microphone level differs from the native channel.",
        rms,
        window["native_channel_rms_dbfs"],
    )
    for name in ("audio_channel", "rgb_offset_ns", "audio_offset_ns", "audio_last_offset_ns"):
        assert features[name] == window[name], (name, features[name], window[name])
    expected = datetime.fromisoformat(ANCHOR) + timedelta(
        microseconds=window["rgb_offset_ns"] // 1000
    )
    assert datetime.fromisoformat(record["occurred_at"]) == expected
    assert features["aria_coverage_us"] == (
        (window["audio_last_offset_ns"] + 999) // 1000 - window["rgb_offset_ns"] // 1000
    )
    descriptor = descriptor_from(record)
    assert descriptor is not None or "audio_memory" not in features
    return descriptor is not None


def verify(folder, fixture, window):
    path = folder / "owner.vault"
    with Vault.create(path, PASSWORD):
        pass
    empty = snapshot(path)
    skipped = cli_review(path, fixture, window, answers=("n",), uses="recall")
    assert skipped["reviewed"] == 1 and skipped["saved_ids"] == [] and snapshot(path) == empty
    accepted = cli_review(
        path,
        fixture,
        window,
        answers=("e", "Owner-approved Gen 2 field sample", "s"),
        uses="recall",
    )
    assert (
        accepted["added"] == 1 and accepted["already_present"] == accepted["overlap_skipped"] == 0
    )
    (identifier,) = accepted["saved_ids"]
    saved = snapshot(path)
    (record,) = saved[1]
    assert record["id"] == identifier
    has_summary = check_saved(record, window)
    renamed = folder / "duplicate-source.vrs"
    copyfile(fixture, renamed)
    reused = cli_review(
        path,
        renamed,
        window,
        answers=("e", "Replay must preserve the earlier approval", "s"),
        uses="create",
        anchor=ALTERNATE_ANCHOR,
        summary=False,
    )
    assert reused["saved_ids"] == [identifier]
    assert reused["already_present"] == 1 and reused["added"] == reused["overlap_skipped"] == 0
    assert snapshot(path) == saved
    assert set(folder.iterdir()) == {path, renamed}, "Unexpected file retained by the importer."
    return {
        "declining_review_did_not_write": True,
        "approved_paired_observation": True,
        "sample_boundaries_verified": True,
        "coarse_sound_summary_retained": has_summary,
        "renamed_replay_kept_id_revision_description_and_grants": True,
        "only_descriptor_fields_persisted": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=os.environ.get("AITWIN_ARIA_GEN2_VRS"))
    parser.add_argument("--output", type=Path, help="write metadata-only findings to JSON")
    args = parser.parse_args()
    if args.fixture is None:
        parser.error("Supply the pinned Gen 2 fixture via --fixture or AITWIN_ARIA_GEN2_VRS.")
    with args.fixture.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != FIXTURE_SHA256:
            parser.error("The Gen 2 recording does not match its pinned SHA-256 digest.")
    sdk_version = version("projectaria-tools")
    if sdk_version != SDK_VERSION:
        parser.error(f"Install Project Aria Tools {SDK_VERSION} to verify this fixture.")
    window = native_window(args.fixture)
    with tempfile.TemporaryDirectory(prefix="aitwin-aria-gen2-") as directory:
        checks = verify(Path(directory), args.fixture, window)
    report = {
        "runtime": {
            "os": platform.system(),
            "python": platform.python_version(),
            "projectaria_tools": sdk_version,
        },
        "fixture_sha256": FIXTURE_SHA256,
        "native_window": window,
        "seek_diagnostic": seek_diagnostic(args.fixture),
        "checks": checks,
    }
    receipt = json.dumps(report, indent=2)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(receipt + "\n")
    print(receipt)


if __name__ == "__main__":
    main()
