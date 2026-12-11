"""Verify pinned Aria Gen 2 SDK callback replay through the real field workflow."""

import argparse
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timedelta
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from threading import Event
from zipfile import ZipFile

import numpy as np
from PIL import Image
from verify_aria_gen2 import FIXTURE_SHA256

from aitwin.audio_memory import descriptor_from
from aitwin.vault import Vault

CLIENT_SDK = "2.6.0"
ARIA_TOOLS = "2.4.1"
PASSWORD = "synthetic Aria callback verifier"
ANCHOR = "2026-01-01T12:00:00Z"
DESCRIPTION = "Owner-approved callback sample"
CHANNEL = 7
RATE = 16000
CLIP_NS = 150_000_000
FIRST_RGB_NS = 7385797614063
FIRST_AUDIO_NS = 7385797630395
LAST_AUDIO_NS = 7385947567935
PCM16_MAX = 2**15 - 1
PCM32_MAX = 2**31 - 1


def _selected_audio(packets):
    times_in_window, values_in_window = [], []
    for channels, times, values, _scale, muted in packets:
        if (
            channels != 8
            or muted
            or values.shape != (8 * times.size,)
            or values.dtype.kind != "i"
        ):
            continue
        inside = (FIRST_RGB_NS <= times) & (times < FIRST_RGB_NS + CLIP_NS)
        times_in_window.append(times[inside])
        values_in_window.append(values.reshape(-1, channels)[inside, CHANNEL])
    if not times_in_window:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(times_in_window), np.concatenate(values_in_window).astype(np.int64)


def _offline_audio(fixture):
    from projectaria_tools.core.data_provider import create_vrs_data_provider

    provider = create_vrs_data_provider(str(fixture))
    if provider is None:
        raise ValueError("Aria Tools could not open the pinned callback fixture.")
    mic = provider.get_stream_id_from_label("mic")
    config = provider.get_audio_configuration(mic)
    assert (config.num_channels, config.sample_rate, config.sample_format) == (8, RATE, 5)
    packets = []
    for index in range(provider.get_num_data(mic)):
        audio, record = provider.get_audio_data_by_index(mic, index)
        assert audio.max_amplitude == PCM16_MAX
        packets.append(
            (
                int(config.num_channels),
                np.array(record.capture_timestamps_ns, dtype=np.int64, copy=True),
                np.array(audio.data, copy=True),
                int(audio.max_amplitude),
                record.audio_muted,
            )
        )
    return _selected_audio(packets)


def _rms_dbfs_pcm16(samples):
    rms = float(np.sqrt(np.mean((samples.astype(float) / 32768) ** 2)))
    return round(20 * math.log10(rms), 1) if rms else None


def _sample_comparison(candidate, reference):
    delta = candidate - reference
    return {
        "rms_dbfs": _rms_dbfs_pcm16(candidate),
        "matches_offline_exactly": bool(np.array_equal(candidate, reference)),
        "samples_different": int(np.count_nonzero(delta)),
        "max_delta_lsb": int(np.max(np.abs(delta))),
        "rms_delta_lsb": round(float(np.sqrt(np.mean(delta.astype(float) ** 2))), 4),
    }


def _declared_conversion(scales):
    if scales == [PCM16_MAX]:
        return "identity"
    if scales == [PCM32_MAX]:
        return "shift_right_16"
    return None


def _matches_declared_scale(native):
    diagnostic = native["audio_scale_diagnostic"]
    conversion = diagnostic["declared_conversion"]
    if conversion is None:
        return False
    comparison = diagnostic[conversion]
    return (
        comparison["max_delta_lsb"] <= 1
        and comparison["rms_dbfs"] == diagnostic["offline_rms_dbfs"]
    )


def _probe_sdk(fixture):
    """Observe the exact native callback payloads without using the field adapter."""
    from aria import sdk_gen2

    frames, packets = [], []

    def rgb_callback(image, record):
        stamp = record.capture_timestamp_ns
        metadata = {
            "device_timestamp_ns": int(stamp),
            "timestamp_type": f"{type(stamp).__module__}.{type(stamp).__qualname__}",
            "is_valid": bool(image.is_valid()),
            "shape": None,
            "dtype": None,
        }
        if metadata["is_valid"]:
            try:
                pixels = image.to_numpy_array()
                metadata.update(shape=list(pixels.shape), dtype=str(pixels.dtype))
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                metadata["array_error_type"] = type(exc).__name__
        frames.append(metadata)

    def audio_callback(audio, record, channels):
        values = np.array(audio.data, copy=True)
        times = np.array(record.capture_timestamps_ns, dtype=np.int64, copy=True)
        packets.append((int(channels), times, values, audio.max_amplitude, record.audio_muted))

    handler = sdk_gen2.StreamDataInterface(enable_image_decoding=True)
    handler.set_rgb_queue_size(8)
    handler.register_rgb_callback(rgb_callback)
    handler.register_audio_callback(audio_callback)
    config = sdk_gen2.ReplaySourceConfig()
    config.filename = str(fixture)
    config.speed_multiplier = 0.0
    session = sdk_gen2.create_replay_source(config, handler)
    if session is None:
        raise ValueError("Client SDK could not open the pinned callback fixture.")
    try:
        deadline = time.monotonic() + 15
        while not session.is_finished():
            if time.monotonic() >= deadline:
                raise ValueError("Client SDK replay did not finish within 15 seconds.")
            time.sleep(0.01)
        rgb_at_finished = len(frames)
    finally:
        session.stop()

    shapes = Counter(
        (channels, times.size, values.size, scale, bool(muted))
        for channels, times, values, scale, muted in packets
    )
    actual, samples = _selected_audio(packets)
    valid_frames = [frame["device_timestamp_ns"] for frame in frames if frame["is_valid"]]
    if (
        not valid_frames
        or valid_frames[0] != FIRST_RGB_NS
        or actual.size != 2400
        or actual[0] != FIRST_AUDIO_NS
        or actual[-1] != LAST_AUDIO_NS
        or np.any(np.diff(actual) <= 0)
    ):
        raise ValueError(
            "Unexpected pinned native callbacks. "
            f"RGB={frames}, selected audio samples={actual.size}, "
            f"(channels, timestamps, decoded values, amplitude scale, muted) counts={dict(shapes)}."
        )
    offline_times, offline_samples = _offline_audio(fixture)
    if not np.array_equal(actual, offline_times):
        raise ValueError(
            "Native replay and the offline reader returned different clip timestamps."
        )
    if not np.any(samples) or not np.any(offline_samples):
        raise ValueError("A pinned audio decoder returned silence for the microphone window.")
    scales = sorted({scale for _, _, _, scale, _ in packets})
    conversion = _declared_conversion(scales)
    comparisons = {
        "identity": _sample_comparison(samples, offline_samples),
        "shift_right_16": _sample_comparison(samples >> 16, offline_samples),
    }
    return {
        "rgb_callbacks": len(frames),
        "rgb_callbacks_at_finished": rgb_at_finished,
        "rgb_shapes": frames,
        "audio_callbacks": len(packets),
        "rgb_first_device_ns": valid_frames[0],
        "audio_first_device_ns": int(actual[0]),
        "audio_last_device_ns": int(actual[-1]),
        "audio_samples": int(actual.size),
        "reported_amplitude_scales": scales,
        "native_channel_rms_dbfs": comparisons[conversion]["rms_dbfs"] if conversion else None,
        "audio_scale_diagnostic": {
            "declared_conversion": conversion,
            "max_abs_callback_all_packets": max(
                int(np.max(np.abs(values.astype(np.int64))))
                for _, _, values, _, _ in packets
                if values.size
            ),
            "max_abs_callback_channel_window": int(np.max(np.abs(samples))),
            "max_abs_offline_channel_window": int(np.max(np.abs(offline_samples))),
            "offline_rms_dbfs": _rms_dbfs_pcm16(offline_samples),
            **comparisons,
        },
    }


def _json_result(command, marker, label, *, cwd, input_text=None):
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            input=input_text,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise ValueError(f"{label} timed out.") from None
    if result.returncode:
        # The children only receive the checksum-verified fixture and synthetic input.
        last_line = result.stderr.rstrip().rsplit("\n", 1)[-1]
        for prefix in ("ValueError: ", "aitwin: "):
            if last_line.startswith(prefix):
                raise ValueError(last_line.removeprefix(prefix)) from None
        raise ValueError(f"{label} returned exit code {result.returncode}.")
    decoder = json.JSONDecoder()
    for match in reversed(list(re.finditer(r"\{", result.stdout))):
        try:
            value, _ = decoder.raw_decode(result.stdout, match.start())
        except json.JSONDecodeError:
            continue
        if marker in value:
            return value
    raise ValueError(f"{label} did not return its verification receipt.")


def _probe_transport(fixture):
    """Confirm that the actual source supplies decoded RGB before field review."""
    from aitwin.aria_stream import open_source
    from aitwin.field_aria import AriaSource

    decoded, audio_packets, statuses = [], [], []

    def on_rgb(image, record):
        rgb = image.to_numpy_array()
        decoded.append((record.capture_timestamp_ns, list(rgb.shape), str(rgb.dtype)))

    def on_audio(_samples, record, _channels):
        audio_packets.append(len(record.capture_timestamps_ns))

    with open_source(
        AriaSource(replay=fixture, speed=0),
        on_rgb=on_rgb,
        on_audio=on_audio,
        stop=Event(),
        status=statuses.append,
    ) as stream:
        deadline = time.monotonic() + 10
        while not stream.finished():
            if time.monotonic() >= deadline:
                raise ValueError("Callback transport did not quiesce within ten seconds.")
            time.sleep(0.01)
    return {"decoded": decoded, "audio_packets": len(audio_packets), "source_status": statuses}


def _owner_command(vault, args, marker, *, cwd, answers=()):
    return _json_result(
        [
            sys.executable,
            "-m",
            "aitwin.cli",
            "--vault",
            str(vault),
            "--password-stdin",
            *args,
        ],
        marker,
        f"The owner {args[0]} command",
        cwd=cwd,
        input_text="\n".join((PASSWORD, *answers, "")),
    )


def _field(fixture, vault, answers, *, speed, cwd, uses="recall", alignment=None):
    timing = (
        ["--aria-first-frame-at", ANCHOR]
        if alignment is None
        else ["--aria-clock-alignment", str(alignment)]
    )
    return _owner_command(
        vault,
        [
            "session",
            "--aria-replay",
            str(fixture),
            "--aria-replay-speed",
            str(speed),
            "--mode",
            "paired",
            "--duration-seconds",
            "1.0",
            "--interval-seconds",
            "1.0",
            "--clip-seconds",
            str(CLIP_NS / 1_000_000_000),
            "--aria-channel",
            str(CHANNEL),
            "--aria-rate",
            str(RATE),
            *timing,
            "--audio-memory",
            "--visual-memory",
            "--use",
            uses,
        ],
        "saved_ids",
        cwd=cwd,
        answers=answers,
    )


def _snapshot(path):
    with Vault.open(path, PASSWORD) as vault:
        return vault.records_with_revision()


def _record_features(record, native):
    assert record["modality"] == "episode" and record["uses"] == ["recall"]
    assert record["description"] == DESCRIPTION
    assert datetime.fromisoformat(record["occurred_at"]) == datetime.fromisoformat(ANCHOR)
    features = record["features"]
    assert features["audio_status"] == "complete"
    assert features["audio_channel"] == CHANNEL
    assert features["rgb_offset_ns"] == 0
    assert features["aria_wall_time_basis"] == "recording_rgb_anchor"
    for feature, reference in (
        ("audio_offset_ns", "audio_first_device_ns"),
        ("audio_last_offset_ns", "audio_last_device_ns"),
    ):
        expected = native[reference] - native["rgb_first_device_ns"]
        assert features[feature] == expected, (feature, features[feature], expected)
    assert features["aria_coverage_us"] == (features["audio_last_offset_ns"] + 999) // 1000
    assert features["duration_seconds"] == native["audio_samples"] / RATE
    assert features["visual_memory"]["version"] == 1
    assert features["rms_dbfs"] == native["native_channel_rms_dbfs"]
    assert descriptor_from(record) is not None
    # The raw mono window alone is 4800 bytes before Base64 encoding.
    assert len(json.dumps(record)) < 4096, "The vaulted observation exceeded descriptor size."
    assert not {
        "audio",
        "frame",
        "image",
        "pcm",
        "pcm16",
        "pixels",
        "raw",
        "samples",
        "vrs",
        "waveform",
        "wav",
    }.intersection(record.keys() | features.keys())
    return features


def _verify_owner_workflow(vault, saved_id, native, cwd):
    journey_args = [
        "journey",
        DESCRIPTION,
        "--context",
        "Compare capture patterns",
        "--limit",
        "2",
    ]
    recall_args = [*journey_args, "--purpose", "recall"]
    render_args = ["--size", "64", "--seed", "41"]
    assert _owner_command(vault, recall_args, "assistance", cwd=cwd)["assistance"][
        "evidence_ids"
    ] == [saved_id]
    denied_png = cwd / "recall-only.png"
    try:
        _owner_command(
            vault,
            [*journey_args, *render_args, "--output", str(denied_png)],
            "generation",
            cwd=cwd,
        )
    except ValueError as error:
        assert "No eligible, weighted visual experience" in str(error), error
    else:
        raise AssertionError("A recall-only observation authorized image creation.")
    assert not denied_png.exists()

    _owner_command(
        vault, ["edit", saved_id, "--use", "recall", "--use", "create"], "updated", cwd=cwd
    )
    comparator = cwd / "synthetic-comparator.png"
    with Image.new("RGB", (64, 64), (255, 0, 255)) as image:
        image.save(comparator)
    anchor = datetime.fromisoformat(ANCHOR)
    comparator_id = _owner_command(
        vault,
        [
            "capture",
            "--image",
            str(comparator),
            "--description",
            DESCRIPTION,
            "--at",
            (anchor + timedelta(minutes=1)).isoformat(),
            "--visual-memory",
            "--use",
            "recall",
            "--use",
            "create",
            "--accept",
        ],
        "id",
        cwd=cwd,
    )["id"]
    comparator_record = _owner_command(vault, ["show", comparator_id], "id", cwd=cwd)
    both_ids = {saved_id, comparator_id}
    offer = _owner_command(vault, journey_args, "assistance", cwd=cwd)["assistance"]
    pair_ids = [item["source"]["id"] for item in offer["alternatives"]]
    assert set(pair_ids) == both_ids
    taught = _owner_command(
        vault,
        [*journey_args, "--teach"],
        "comparison",
        cwd=cwd,
        answers=(str(pair_ids.index(saved_id) + 1),),
    )
    comparison_id = taught["comparison"]

    packet_path = cwd / "matched-pair.zip"
    pair = _owner_command(
        vault,
        ["contrast", *journey_args[1:], *render_args, "--output", str(packet_path)],
        "images",
        cwd=cwd,
    )["images"]
    variants = {row["condition"]: row for row in pair.values()}
    assert set(variants) == {"baseline", "personal"}
    baseline, personal = variants["baseline"], variants["personal"]
    assert set(baseline["generation"]["evidence_ids"]) == both_ids
    assert set(personal["generation"]["evidence_ids"]) == both_ids
    assert (
        personal["generation"]["weights"][saved_id] > baseline["generation"]["weights"][saved_id]
    )
    assert comparison_id in {
        item["comparison_id"] for row in personal["ranking"] for item in row["feedback"]
    }
    patterns = {}
    with ZipFile(packet_path) as packet:
        assert set(packet.namelist()) == set(pair)
        for name, variant in pair.items():
            with packet.open(name) as image_file:
                assert file_digest(image_file, "sha256").hexdigest() == variant["sha256"]
            with packet.open(name) as image_file, Image.open(image_file) as image:
                assert image.format == "PNG" and image.size == (64, 64)
                patterns[variant["condition"]] = np.array(image)
    assert personal["sha256"] != baseline["sha256"]
    assert not np.array_equal(patterns["personal"], patterns["baseline"])

    end_ns = native["audio_last_device_ns"] - native["rgb_first_device_ns"]
    last = anchor + timedelta(microseconds=(end_ns + 999) // 1000)
    tail_start = anchor + timedelta(microseconds=end_ns // 1000)
    assert tail_start > anchor
    withdraw_args = [
        "withdraw",
        "--since",
        tail_start.isoformat(),
        "--before",
        (last + timedelta(microseconds=1)).isoformat(),
        "--revoke",
        "create",
    ]
    before_preview = _snapshot(vault)
    preview = _owner_command(vault, withdraw_args, "confirmation", cwd=cwd)
    (target,) = preview["targets"]
    assert target["id"] == saved_id and target["last_sample_at"] == last.isoformat()
    assert preview["status"] == "preview" and preview["uncertain"] == []
    assert preview["dependent_comparison_ids"] == [comparison_id]
    assert _snapshot(vault) == before_preview
    receipt = _owner_command(
        vault, [*withdraw_args, "--confirm", preview["confirmation"]], "changed_ids", cwd=cwd
    )
    assert receipt["status"] == "applied" and receipt["changed_ids"] == [saved_id]
    assert (
        receipt["removed_comparison_ids"] == [comparison_id] and receipt["unresolved_ids"] == []
    )
    assert (
        set(
            _owner_command(vault, recall_args, "assistance", cwd=cwd)["assistance"][
                "evidence_ids"
            ]
        )
        == both_ids
    )
    remaining = {row["id"]: row for row in _snapshot(vault)[1]}
    assert set(remaining) == both_ids and remaining[saved_id]["uses"] == ["recall"]
    assert remaining[comparator_id] == comparator_record

    after_png = cwd / "after-withdrawal.png"
    after = _owner_command(
        vault,
        [*journey_args, *render_args, "--output", str(after_png)],
        "generation",
        cwd=cwd,
    )
    assert after["generation"]["evidence_ids"] == [comparator_id]
    assert after["assistance"]["evidence_ids"] == [comparator_id]
    assert not any(row["feedback"] for row in after["assistance"]["ranking"])
    with Image.open(after_png) as image:
        assert image.format == "PNG" and image.size == (64, 64)
        assert image.getextrema() == ((255, 255), (0, 0), (255, 255))
    return {
        "recall_only_capture_denied_creation": True,
        "owner_choice_increased_capture_weight_and_changed_matched_png": True,
        "audio_tail_withdrawal_removed_capture_grant_and_dependent_choice": True,
        "withdrawn_capture_remained_recallable_and_unrelated_creation_survived": True,
    }


def _verify_clock_alignment(fixture, folder, native):
    anchor = datetime.fromisoformat(ANCHOR)
    references = folder / "reference-events.json"
    references.write_text(
        json.dumps(
            [
                {
                    "offset_ns": at * 1000,
                    "earliest": (anchor + timedelta(microseconds=at)).isoformat(),
                    "latest": (anchor + timedelta(microseconds=at + 20)).isoformat(),
                }
                for at in (0, 300_000)
            ]
        ),
        encoding="utf-8",
    )
    alignment = folder / "alignment.json"
    fit = _json_result(
        [
            sys.executable,
            "-m",
            "aitwin.cli",
            "aria-clock",
            "fit",
            str(fixture),
            "--anchors",
            str(references),
            "--max-drift-ppm",
            "0",
            "--output",
            str(alignment),
        ],
        "anchor_count",
        "The clock fit command",
        cwd=folder,
    )
    assert fit == {"status": "fitted", "anchor_count": 2}
    vault = folder / "calibrated.vault"
    with Vault.create(vault, PASSWORD):
        pass
    approved = _field(
        fixture,
        vault,
        ("START", "e", DESCRIPTION, "c", "s"),
        speed=0,
        cwd=folder,
        alignment=alignment,
    )
    (uid,) = approved["saved_ids"]
    state = _snapshot(vault)
    (record,) = state[1]
    end_ns = native["audio_last_device_ns"] - native["rgb_first_device_ns"]
    end_us = (end_ns + 999) // 1000 + 10
    uncertainty = 10 + int(end_ns % 1000 != 0)
    assert record["occurred_at"] == (anchor + timedelta(microseconds=10)).isoformat()
    assert record["features"] == {
        "aria_wall_time_basis": "calibrated_device_anchor",
        "aria_coverage_us": end_us - 10,
        "aria_wall_time_uncertainty_us": uncertainty,
    }

    # A historical query must exclude the entire possible tail at the boundary.
    latest = anchor + timedelta(microseconds=end_us + uncertainty)
    base = ["journey", DESCRIPTION, "--context", "calibrated recall", "--purpose", "recall"]
    cutoff = _owner_command(
        vault, [*base, "--before", latest.isoformat()], "assistance", cwd=folder
    )
    after = _owner_command(
        vault,
        [*base, "--before", (latest + timedelta(microseconds=1)).isoformat()],
        "assistance",
        cwd=folder,
    )
    assert cutoff["assistance"]["evidence_ids"] == []
    assert after["assistance"]["evidence_ids"] == [uid]

    reimported = _owner_command(
        vault,
        [
            "aria",
            str(fixture),
            "--clock-alignment",
            str(alignment),
            "--interval-seconds",
            "0.2",
            "--max-frames",
            "1",
            "--audio-seconds",
            "0.15",
            "--audio-channel",
            str(CHANNEL),
            "--use",
            "create",
        ],
        "saved_ids",
        cwd=folder,
        answers=("s",),
    )
    assert reimported["saved_ids"] == [uid] and _snapshot(vault) == state
    return {
        "clock_alignment_survived_feature_clear": True,
        "prospective_query_waited_for_latest_possible_microphone_sample": True,
        "aligned_offline_import_preserved_callback_approval": True,
    }


def _verify_replay_block(recording, vault, uid, folder, native):
    anchor = datetime.fromisoformat(ANCHOR)
    end = (native["audio_last_device_ns"] - native["rgb_first_device_ns"] + 999) // 1000
    withdraw = [
        "withdraw",
        "--since",
        (anchor + timedelta(microseconds=end - 1)).isoformat(),
        "--before",
        (anchor + timedelta(microseconds=end + 1)).isoformat(),
        "--forget",
        "--block-replay",
    ]
    preview = _owner_command(vault, withdraw, "confirmation", cwd=folder)
    assert [target["id"] for target in preview["targets"]] == [uid]
    assert preview["planned_replay_blocks"][0]["id"] == uid
    assert preview["unprotected_replay_ids"] == []
    applied = _owner_command(
        vault,
        [*withdraw, "--confirm", preview["confirmation"]],
        "blocked_replay_ids",
        cwd=folder,
    )
    assert applied["changed_ids"] == applied["blocked_replay_ids"] == [uid]
    protected = _snapshot(vault)
    assert all(row["id"] != uid for row in protected[1])
    replayed = _field(recording, vault, ("START",), speed=0, cwd=folder, uses="create")
    assert not replayed["saved_ids"] and replayed["reviewed"] == 0
    assert replayed["replay_blocked"] == 1
    assert _snapshot(vault) == protected

    copied = folder / "protected-copy.vault"
    _owner_command(
        vault, ["rekey", str(copied)], "rekeyed_vault", cwd=folder, answers=(PASSWORD, PASSWORD)
    )
    (block,) = _owner_command(copied, ["replay-blocks", "list"], "blocks", cwd=folder)["blocks"]
    assert block["id"] == uid
    direct = _owner_command(
        copied,
        [
            "aria",
            str(recording),
            "--first-frame-at",
            ANCHOR,
            "--interval-seconds",
            "0.2",
            "--max-frames",
            "1",
            "--audio-seconds",
            "0.17",
            "--audio-channel",
            str(CHANNEL),
            "--use",
            "create",
        ],
        "saved_ids",
        cwd=folder,
    )
    assert not direct["saved_ids"] and direct["reviewed"] == 0
    assert direct["replay_blocked"] == 1
    assert _snapshot(copied)[1] == protected[1]
    return {
        "audio_tail_withdrawal_retained_replay_protection": True,
        "renamed_callback_replay_skipped_forgotten_material_before_review": True,
        "rekeyed_vault_protected_the_same_range_during_direct_import": True,
    }


def verify(fixture, folder, native):
    path = folder / "replay.vault"
    with Vault.create(path, PASSWORD):
        pass
    empty = _snapshot(path)
    declined_start = _field(fixture, path, ("NO",), speed=0, cwd=folder)
    assert declined_start["reason"] == "start declined" and _snapshot(path) == empty
    declined_review = _field(fixture, path, ("START", "n"), speed=0, cwd=folder)
    assert declined_review["reviewed"] == 1 and declined_review["completed"] == 1, declined_review
    assert declined_review["aria_source_status"] == "replay_stopped", declined_review
    assert not declined_review["saved_ids"] and _snapshot(path) == empty

    approved = _field(fixture, path, ("START", "e", DESCRIPTION, "s"), speed=0, cwd=folder)
    assert approved["completed"] == approved["reviewed"] == 1, approved
    assert approved["aria_source_status"] == "replay_stopped", approved
    assert approved["slots"][0]["status"] == "completed"
    (id_saved,) = approved["saved_ids"]
    saved_state = _snapshot(path)
    (record,) = saved_state[1]
    assert record["id"] == id_saved == approved["slots"][0]["saved_id"]
    features = _record_features(record, native)

    paced_path = folder / "paced.vault"
    with Vault.create(paced_path, PASSWORD):
        pass
    paced = _field(fixture, paced_path, ("START", "e", DESCRIPTION, "s"), speed=1, cwd=folder)
    assert paced["completed"] == paced["reviewed"] == 1, paced
    (paced_record,) = _snapshot(paced_path)[1]
    assert _record_features(paced_record, native) == features
    renamed = folder / "renamed.vrs"
    copyfile(fixture, renamed)
    replayed = _field(
        renamed,
        path,
        ("START", "e", "Second description", "s"),
        speed=0,
        cwd=folder,
        uses="create",
    )
    assert replayed["saved_ids"] == [id_saved] and _snapshot(path) == saved_state
    assert set(folder.iterdir()) == {path, paced_path, renamed}, (
        "Unexpected output file in replay workspace."
    )
    with tempfile.TemporaryDirectory(dir=folder, prefix="assistance-") as temp:
        assistance = _verify_owner_workflow(path, id_saved, native, Path(temp))
    withdrawn_state = _snapshot(path)
    replayed = _field(renamed, path, ("START", "s"), speed=0, cwd=folder, uses="create")
    assert replayed["saved_ids"] == [id_saved] and _snapshot(path) == withdrawn_state
    with tempfile.TemporaryDirectory(dir=folder, prefix="clock-") as temp:
        calibrated = _verify_clock_alignment(fixture, Path(temp), native)
    with tempfile.TemporaryDirectory(dir=folder, prefix="protection-") as temp:
        protection = _verify_replay_block(renamed, path, id_saved, Path(temp), native)
    return {
        "start_declined_without_save": True,
        "review_declined_without_save": True,
        "approved_descriptor_sample": True,
        "device_time_fields_match_sdk_callbacks": True,
        "paced_and_unpaced_descriptors_match": True,
        "renamed_source_preserved_owner_approval": True,
        "renamed_source_could_not_restore_withdrawn_grant": True,
        "no_raw_media_retained": True,
        **assistance,
        **calibrated,
        **protection,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=os.environ.get("AITWIN_ARIA_GEN2_VRS"))
    parser.add_argument("--output", type=Path, help="write the metadata-only JSON receipt")
    parser.add_argument(
        "--probe", action="store_true", help="compare SDK callback and offline PCM without saving"
    )
    parser.add_argument("--probe-sdk", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fixture is None:
        parser.error("Supply the pinned Gen 2 fixture with --fixture or AITWIN_ARIA_GEN2_VRS.")
    fixture = args.fixture.resolve(strict=True)
    with fixture.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != FIXTURE_SHA256:
            parser.error("The Gen 2 callback recording does not match its pinned SHA-256 digest.")
    sdk, tools = version("projectaria-client-sdk"), version("projectaria-tools")
    if (sdk, tools) != (CLIENT_SDK, ARIA_TOOLS):
        parser.error(
            f"Use Client SDK {CLIENT_SDK} and Aria Tools {ARIA_TOOLS} to verify callbacks."
        )
    if args.probe_sdk:
        print(json.dumps(_probe_sdk(fixture) | {"field_transport": _probe_transport(fixture)}))
        return

    with tempfile.TemporaryDirectory(prefix="aitwin-aria-callbacks-") as temp:
        folder = Path(temp)
        native = _json_result(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--fixture",
                str(fixture),
                "--probe-sdk",
            ],
            "audio_samples",
            "The pinned SDK callback probe",
            cwd=folder,
        )
        scale_verified = _matches_declared_scale(native)
        if not args.probe:
            print(json.dumps({"native_callbacks": native}), file=sys.stderr, flush=True)
            transport = native["field_transport"]
            expected_rgb_times = [frame["device_timestamp_ns"] for frame in native["rgb_shapes"]]
            assert [frame[0] for frame in transport["decoded"]] == expected_rgb_times, transport
            assert transport["audio_packets"] == 15, transport
        checks = (
            {
                "declared_pcm_scale_matches_offline_within_one_lsb": True,
                **verify(fixture, folder, native),
            }
            if scale_verified and not args.probe
            else {}
        )
    report = {
        "runtime": {
            "os": platform.system(),
            "python": platform.python_version(),
            "projectaria_client_sdk": sdk,
            "projectaria_tools": tools,
        },
        "fixture_sha256": FIXTURE_SHA256,
        "native_callbacks": native,
        "checks": checks,
    }
    result = json.dumps(report, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
    print(result)
    if not args.probe and not scale_verified:
        raise ValueError("The declared callback PCM conversion did not match the offline decode.")


if __name__ == "__main__":
    main()
