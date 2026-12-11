"""Verify native Aria replay across process restarts with two pinned VRS fixtures."""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile

from PIL import Image

from aitwin.vault import Vault

PASSWORD = "synthetic Aria replay verifier"
ANCHOR = "2026-01-01T12:00:00Z"
LATER_ANCHOR = "2026-01-02T17:00:00+03:00"
FIXTURE_SHA256 = {
    "synthetic_rgb": "78b4ea7cbd6566247170c6b35bbb78d5bdfe8d96702a54ccf4a96a02c6fce4b8",
    "rgb_mic_calibration": "c92c30697b07833728bcfb64f9a5f4c735125f6d3f05232e0e380148c470b5c4",
}


def command(vault, args, *, answers=(), reject=None):
    """Open and close the real CLI in a separate process for each command."""
    result = subprocess.run(
        [sys.executable, "-m", "aitwin.cli", "--vault", str(vault), "--password-stdin", *args],
        input="\n".join((PASSWORD, *answers, "")),
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        capture_output=True,
        timeout=60,
        check=False,
    )
    if reject is not None:
        assert result.returncode == 1 and reject in result.stderr, (args[0], result.stderr)
        return None
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited {result.returncode}: {result.stderr.strip()}")
    # The interactive importer prints draft JSON and prompts before its final receipt.
    output = result.stdout.rstrip()
    for match in reversed(list(re.finditer(r"[{\[]", output))):
        try:
            return json.loads(output[match.start() :])
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Missing JSON result from {args[0]}")


def review(vault, fixture, *, answers, count, interval, options=(), anchor=ANCHOR):
    return command(
        vault,
        [
            "aria",
            str(fixture),
            "--first-frame-at",
            anchor,
            "--interval-seconds",
            interval,
            "--max-frames",
            str(count),
            "--visual-memory",
            "--use",
            "recall",
            "--use",
            "create",
            *options,
        ],
        answers=answers,
    )


def snapshot(path):
    with Vault.open(path, PASSWORD) as vault:
        revision, records = vault.records_with_revision()
    return revision, {record["id"]: record for record in records}


def assert_review(receipt, *, added, reused, skipped=0):
    assert (receipt["added"], receipt["already_present"], receipt["overlap_skipped"]) == (
        added,
        reused,
        skipped,
    ), receipt
    assert len(receipt["saved_ids"]) == added + reused, receipt


def export(vault, cue, target, identifier):
    receipt = command(vault, ["draw", cue, "--output", str(target)])
    assert receipt["evidence_ids"] == [identifier]
    assert receipt["scene"]["sources"]["palette"] == identifier
    with Image.open(target) as image:
        assert image.format == "PNG" and image.size == (768, 512)
        image.verify()


def verify_rgb(folder, rgb, calibration):
    path = folder / "rgb.vault"
    with Vault.create(path, PASSWORD):
        pass

    prefix = review(
        path,
        rgb,
        answers=("e", "Birch beside the first stream", "s", "q"),
        count=2,
        interval="0.04",
    )
    assert_review(prefix, added=1, reused=0)
    assert prefix["quit"] and set(prefix["slot_ids"]) == {"0"}
    (original_id,) = prefix["saved_ids"]
    _, original_rows = snapshot(path)
    assert list(original_rows) == [original_id]
    original = original_rows[original_id]
    assert original["features"]["rgb_offset_ns"] == 0
    assert original["features"]["visual_memory"]["version"] == 1
    export(path, "birch stream", folder / "before-withdrawal.png", original_id)

    correction = "Bracken beside the corrected stream"
    command(path, ["edit", original_id, "--description", correction, "--clear-features"])
    withdrawal = [
        "withdraw",
        "--since",
        ANCHOR,
        "--before",
        "2026-01-01T12:00:01Z",
        "--revoke",
        "create",
    ]
    plan = command(path, withdrawal)
    assert [target["id"] for target in plan["targets"]] == [original_id]
    receipt = command(path, [*withdrawal, "--confirm", plan["confirmation"]])
    assert receipt["changed_ids"] == [original_id]
    _, withdrawn_rows = snapshot(path)
    withdrawn = withdrawn_rows[original_id]
    assert withdrawn["description"] == correction
    assert withdrawn["features"] == {} and withdrawn["uses"] == ["recall"]

    renamed = folder / "renamed-copy.vrs"
    copyfile(rgb, renamed)
    resume = review(
        path,
        renamed,
        answers=("s", "e", "Discard this attempted re-edit", "s", "e", "Willow grove", "s"),
        count=2,
        interval="0.05",
        options=("--episodes",),
        anchor=LATER_ANCHOR,
    )
    assert_review(resume, added=1, reused=1)
    assert resume["reviewed"] == 3
    first, second = resume["saved_ids"]
    assert first == original_id and second != original_id
    assert resume["slot_ids"] == {"0": original_id, "1": second}
    state = snapshot(path)
    assert list(state[1]) == [original_id, second]
    assert state[1][original_id] == withdrawn
    assert state[1][second]["uses"] == ["recall", "create"]
    assert state[1][second]["features"]["rgb_offset_ns"] == 66_667_000

    # VRS can read the same byte stream from numbered parts.
    payload = rgb.read_bytes()
    midpoint = len(payload) // 2
    chunked = folder / "split.vrs_0"
    chunked.write_bytes(payload[:midpoint])
    chunked.with_name("split.vrs_1").write_bytes(payload[midpoint:])
    del payload
    chunk_replay = review(path, chunked, answers=("s",), count=1, interval="0.04")
    assert_review(chunk_replay, added=0, reused=1)
    assert chunk_replay["saved_ids"] == [original_id] and snapshot(path) == state

    recalled = command(path, ["recall", "bracken stream"])
    assert [row["id"] for row in recalled] == [original_id]
    assert recalled[0]["description"] == correction
    assert command(path, ["brief", "bracken stream"])["evidence_ids"] == []
    blocked = folder / "withdrawn.png"
    command(
        path,
        ["draw", "bracken stream", "--output", str(blocked)],
        reject="requires eligible personal evidence",
    )
    assert not blocked.exists()
    export(path, "willow forest", folder / "new-approval.png", second)

    isolated = review(path, calibration, answers=("s",), count=1, interval="0.04")
    assert_review(isolated, added=1, reused=0)
    (different_id,) = isolated["saved_ids"]
    _, both_sources = snapshot(path)
    assert different_id not in state[1] and len(both_sources) == 3
    assert both_sources[different_id]["features"]["rgb_offset_ns"] == 0
    assert both_sources[original_id] == withdrawn

    return {
        "accepted_prefix": 1,
        "rgb_offsets_ns": [0, 66_667_000],
        "renamed_regrouped_replay": {"reused": 1, "added_after_split": 1},
        "chunked_byte_stream_reused": 1,
        "correction_and_feature_clear_preserved": True,
        "withdrawn_record_recalled_and_excluded_from_creation": True,
        "retained_creation_verified_as_png": True,
        "distinct_recording_accepted_at_same_rgb_offset": True,
    }


def verify_calibration_group(folder, calibration):
    path = folder / "calibration-group.vault"
    with Vault.create(path, PASSWORD):
        pass
    initial = review(
        path,
        calibration,
        answers=("n", "u", "recall", "e", "Microphone calibration grove", "s", "q"),
        count=7,
        interval="0.04",
        options=("--episodes", "--audio-seconds", "0.03"),
    )
    assert_review(initial, added=1, reused=0)
    (episode_id,) = initial["saved_ids"]
    state = snapshot(path)
    group = state[1][episode_id]
    assert group["uses"] == ["recall"]
    features = group["features"]
    episode = features["episode"]
    span = [episode["first_rgb_offset_ns"], episode["last_rgb_offset_ns"]]
    assert span == [100_000_625, 249_994_588]
    assert features["audio_status"] == "complete" and features["audio_channel"] == 0

    sparse = review(
        path,
        calibration,
        answers=("s",),
        count=2,
        interval="0.06",
        options=("--episodes", "--audio-seconds", "0.03", "--offset-seconds", "0.11"),
        anchor=LATER_ANCHOR,
    )
    assert_review(sparse, added=0, reused=1)
    assert sparse["slot_ids"] == {"0": episode_id, "1": episode_id}
    assert snapshot(path) == state

    # The episode starts before the cutoff, while its last microphone clip ends after it.
    audio_tail = "2026-01-01T12:00:00.260000Z"
    after_audio = "2026-01-01T12:00:00.290000Z"
    cue = "calibration grove"
    assert command(path, ["recall", cue, "--before", audio_tail]) == []
    recalled = command(path, ["recall", cue, "--before", after_audio])
    assert [row["id"] for row in recalled] == [episode_id]
    withdrawal = [
        "withdraw",
        "--since",
        audio_tail,
        "--before",
        "2026-01-01T12:00:00.265000Z",
        "--revoke",
        "recall",
    ]
    preview = command(path, withdrawal)
    assert not preview["uncertain"]
    (target,) = preview["targets"]
    assert target["id"] == episode_id
    assert target["last_sample_at"] == "2026-01-01T12:00:00.279995+00:00"
    assert snapshot(path) == state
    applied = command(path, [*withdrawal, "--confirm", preview["confirmation"]])
    assert applied["changed_ids"] == [episode_id]
    assert command(path, ["recall", cue]) == []
    _, after = snapshot(path)
    assert after == {episode_id: {**group, "uses": []}}
    return {
        "rgb_span_ns": span,
        "sparse_replay_reused": 1,
        "replay_left_revision_unchanged": True,
        "audio_tail_withdrawal_matched_and_revoked": True,
        "held_out_cutoff_respected_audio_tail": True,
    }


def verify_microphone_overlap(folder, calibration):
    path = folder / "microphone-overlap.vault"
    with Vault.create(path, PASSWORD):
        pass
    seed = review(
        path,
        calibration,
        answers=("u", "recall", "s"),
        count=1,
        interval="0.10",
        options=("--offset-seconds", "0.10", "--audio-seconds", "0.09"),
    )
    assert_review(seed, added=1, reused=0)
    (identifier,) = seed["saved_ids"]
    state = snapshot(path)
    original = state[1][identifier]
    features = original["features"]
    assert features["rgb_offset_ns"] == 100_000_625 and features["audio_status"] == "complete"
    audio = [features["audio_offset_ns"], features["audio_last_offset_ns"]]
    assert audio == [100_014_971, 189_994_138]
    assert original["uses"] == ["recall"]

    crossing = review(
        path,
        calibration,
        answers=("s",),
        count=1,
        interval="0.07",
        options=("--offset-seconds", "0.145", "--audio-seconds", "0.06"),
    )
    assert_review(crossing, added=0, reused=0, skipped=1)
    assert not crossing["slot_ids"] and snapshot(path) == state

    contained = review(
        path,
        calibration,
        answers=("s",),
        count=1,
        interval="0.07",
        options=("--offset-seconds", "0.145", "--audio-seconds", "0.03"),
    )
    assert_review(contained, added=0, reused=1)
    assert contained["saved_ids"] == [identifier] and snapshot(path) == state

    disjoint = review(
        path,
        calibration,
        answers=("s",),
        count=1,
        interval="0.04",
        options=("--offset-seconds", "0.19"),
    )
    assert_review(disjoint, added=1, reused=0)
    (new_id,) = disjoint["saved_ids"]
    _, final = snapshot(path)
    assert len(final) == 2 and final[identifier] == original
    assert final[new_id]["features"]["rgb_offset_ns"] == 199_992_550
    assert "audio_status" not in final[new_id]["features"]
    return {
        "saved_clip_ns": audio,
        "crossing_attempt_skipped": 1,
        "contained_attempt_reused": 1,
        "disjoint_rgb_offset_ns": 199_992_550,
        "partial_overlap_left_grants_unchanged": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, default=os.environ.get("AITWIN_ARIA_TEST_VRS"))
    parser.add_argument(
        "--calibration", type=Path, default=os.environ.get("AITWIN_ARIA_CALIBRATION_VRS")
    )
    parser.add_argument("--output", type=Path, help="write the verification receipt as JSON")
    args = parser.parse_args()
    if args.rgb is None or args.calibration is None:
        parser.error(
            "Supply both pinned recordings through the options or environment variables."
        )
    for fixture, expected in zip(
        (args.rgb, args.calibration), FIXTURE_SHA256.values(), strict=True
    ):
        with fixture.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != expected:
                parser.error("A recording does not match its pinned SHA-256 digest.")
    with tempfile.TemporaryDirectory(prefix="aitwin-native-replay-") as temp:
        folder = Path(temp)
        report = {
            "runtime": {
                "os": platform.system(),
                "python": platform.python_version(),
                "projectaria_tools": version("projectaria-tools"),
            },
            "fixture_sha256": FIXTURE_SHA256,
            "rgb_restart": verify_rgb(folder, args.rgb, args.calibration),
            "rgb_mic_group": verify_calibration_group(folder, args.calibration),
            "microphone_overlap": verify_microphone_overlap(folder, args.calibration),
        }
    serialized = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
