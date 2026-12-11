import gzip
import io
import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aitwin import aria
from aitwin.capture import observation
from aitwin.cli import main
from aitwin.vault import Vault


@pytest.fixture
def video(tmp_path, monkeypatch):
    source = tmp_path / "source.vrs"
    source.write_bytes(b"synthetic recording identity")
    origin = 1_000_000_000
    times = [origin + ms * 1_000_000 for ms in (0, 12, 24, 36, 52, 67, 79, 93, 107, 123)]
    image = SimpleNamespace(
        is_valid=lambda: True,
        to_numpy_array=lambda: np.zeros((4, 4, 3), dtype=np.uint8),
    )
    provider = SimpleNamespace(
        get_stream_id_from_label=lambda _: "rgb",
        get_num_data=lambda _: len(times),
        get_first_time_ns=lambda *_: times[0],
        get_last_time_ns=lambda *_: times[-1],
        get_image_data_by_time_ns=lambda _, target, *_args: (
            image,
            SimpleNamespace(capture_timestamp_ns=next(t for t in times if t >= target)),
        ),
    )
    monkeypatch.setattr(aria, "_sdk", lambda: (lambda _: provider, "device", "after"))
    return source


def cli(monkeypatch, capsys, vault, command, *args, responses=(), password="owner"):
    pending = iter(responses)

    def answer(_):
        response = next(pending)
        return response() if callable(response) else response

    monkeypatch.setattr("builtins.input", answer)
    monkeypatch.setattr("sys.stdin", io.StringIO(password + "\n"))
    status = main(["--vault", str(vault), "--password-stdin", command, *map(str, args)])
    return status, capsys.readouterr()


def import_video(monkeypatch, capsys, vault, video, *args, responses=(), **kwargs):
    return cli(monkeypatch, capsys, vault, "aria", video, *args, responses=responses, **kwargs)


def receipt(response):
    status, output = response
    assert status == 0 and not output.err, output.err
    return json.loads(output.out[output.out.rfind("\n{") + 1 :])


def _clock_file(video, end_ms=200):
    start = datetime(2026, 2, 9, 12, tzinfo=UTC)
    anchors = []
    for offset_ms in (0, end_ms):
        earliest = start + timedelta(milliseconds=offset_ms)
        anchors.append(
            {
                "offset_ns": offset_ms * 1_000_000,
                "earliest": earliest.isoformat(),
                "latest": (earliest + timedelta(microseconds=20)).isoformat(),
            }
        )
    path = video.with_suffix(".clock.json")
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "recording_fingerprint": aria._source_identity(video)[0].hex(),
                "max_drift_ppm": 0,
                "anchors": anchors,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_calibrated_offline_group_preserves_clock_bounds_after_clear(
    tmp_path, monkeypatch, capsys, video
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner"):
        pass
    clock = _clock_file(video)
    response = import_video(
        monkeypatch,
        capsys,
        path,
        video,
        "--clock-alignment",
        clock,
        "--interval-seconds=.020",
        "--max-frames=3",
        "--episodes",
        "--use=recall",
        responses=("c", "s"),
    )
    imported = receipt(response)
    (uid,) = imported["saved_ids"]
    assert imported["slot_ids"] == {str(index): uid for index in range(3)}
    with Vault.open(path, "owner") as vault:
        record = vault.get(uid)
    assert record["occurred_at"] == "2026-02-09T12:00:00.000010+00:00"
    assert record["features"] == {
        "aria_wall_time_basis": "calibrated_device_anchor",
        "aria_wall_time_uncertainty_us": 10,
        "aria_coverage_us": 52_000,
    }
    for name, value in record["features"].items():
        assert response[1].out.count(f'"{name}": {json.dumps(value)}') == 2
    assert (
        response[1].out.count(
            "Calibrated UTC capture end 2026-02-09T12:00:00.052010+00:00 ±10 µs"
        )
        == 2
    )


def _protect_aria_span(vault, recording, first, last):
    stored, created = aria._save_capture_span(
        vault,
        recording,
        *aria._source_identity(recording),
        observation("An approved observation to withdraw"),
        first,
        last,
    )
    assert created
    vault.withdraw([stored], revision=vault.revision(), block_replay=True)
    assert vault.records() == []


@pytest.mark.parametrize(
    ("interval", "maximum", "groups", "skipped"),
    [(0.01, 5, (("0", "1"), ("3", "4")), 1), (0.03, 3, (("0",), ("1", "2")), 0)],
    ids=["retained-slot-numbers", "sparse-protected-gap"],
)
def test_protected_aria_replay_approves_both_safe_sides_without_bridging(
    tmp_path, monkeypatch, capsys, video, interval, maximum, groups, skipped
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner") as vault:
        _protect_aria_span(vault, video, 24_000_000, 24_000_000)
    renamed = video.with_name("byte-identical-copy.vrs")
    renamed.write_bytes(video.read_bytes())
    observed = []
    encode_image = aria.encode_image

    def record_encoding(*args, **kwargs):
        observed.append(True)
        return encode_image(*args, **kwargs)

    monkeypatch.setattr(aria, "encode_image", record_encoding)
    report = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            renamed,
            "--first-frame-at=2026-01-02T09:00:00Z",
            f"--interval-seconds={interval}",
            f"--max-frames={maximum}",
            "--episodes",
            responses=("s", "s"),
        )
    )
    safe = report["saved_ids"]
    assert len(observed) == maximum - skipped
    assert report["replay_blocked"] == skipped and report["reviewed"] == 2
    assert report["slot_ids"] == {
        slot: uid for slots, uid in zip(groups, safe, strict=True) for slot in slots
    }


def test_protected_aria_microphone_tail_skips_encoding_and_review(
    tmp_path, monkeypatch, capsys, video
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner") as vault:
        _protect_aria_span(vault, video, 32_000_000, 32_000_000)
    clip = io.BytesIO(b"test audio window")

    class Microphone:
        def __init__(self, *_args):
            pass

        def clip(self, actual, _duration, first_rgb):
            assert actual - first_rgb == 12_000_000
            return clip, {"audio_status": "complete", "audio_last_offset_ns": 32_000_000}

    def forbidden(*_args, **_kwargs):
        pytest.fail("A protected microphone tail cannot reach an encoder")

    monkeypatch.setattr(aria, "_Microphone", Microphone)
    monkeypatch.setattr(aria, "encode_episode", forbidden)
    monkeypatch.setattr(aria, "encode_image", forbidden)
    report = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            video,
            "--first-frame-at=2026-01-02T09:00:00Z",
            "--interval-seconds=.03",
            "--offset-seconds=.012",
            "--audio-seconds=.02",
            "--max-frames=1",
        )
    )
    assert clip.closed and report["replay_blocked"] == 1
    assert not report["reviewed"] and not report["saved_ids"]


def test_calibrated_offline_split_updates_preview_for_each_cleared_piece(
    tmp_path, monkeypatch, capsys, video
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner"):
        pass
    response = import_video(
        monkeypatch,
        capsys,
        path,
        video,
        "--clock-alignment",
        _clock_file(video),
        "--interval-seconds=.020",
        "--max-frames=3",
        "--episodes",
        responses=("c", "x", "1", "s", "s"),
    )
    imported = receipt(response)
    assert imported["reviewed"] == 3
    with Vault.open(path, "owner") as vault:
        first, second = [vault.get(uid)["features"] for uid in imported["saved_ids"]]
    assert first == {
        "aria_wall_time_basis": "calibrated_device_anchor",
        "aria_wall_time_uncertainty_us": 10,
        "aria_coverage_us": 0,
    }
    assert second == {**first, "aria_coverage_us": 28_000}
    output = response[1].out
    assert '"aria_coverage_us": 28000' in output
    assert output.count("Calibrated UTC capture end 2026-02-09T12:00:00.052010+00:00 ±10 µs") == 3
    assert "Calibrated UTC capture end 2026-02-09T12:00:00.000010+00:00 ±10 µs" in output


def test_calibrated_offline_import_preflights_full_selection_before_review(
    tmp_path, monkeypatch, capsys, video
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner") as vault:
        prior = vault.records_with_revision()
    clock = _clock_file(video, end_ms=70)
    code, output = import_video(
        monkeypatch,
        capsys,
        path,
        video,
        "--clock-alignment",
        clock,
        "--interval-seconds=.030",
        "--max-frames=4",
        "--episodes",
    )
    assert code == 1 and "bracket the full capture span" in output.err
    with Vault.open(path, "owner") as vault:
        assert vault.records_with_revision() == prior

    reused = video.with_name("different.vrs")
    reused.write_bytes(b"unmeasured recording")
    monkeypatch.setattr(aria, "_sdk", lambda: pytest.fail("Must authenticate before decoding."))
    code, output = import_video(
        monkeypatch,
        capsys,
        path,
        reused,
        "--clock-alignment",
        clock,
        "--interval-seconds=.030",
    )
    assert code == 1 and "different Aria recording" in output.err


def test_resume_after_rename_and_resampling_preserves_revised_owner_state(
    tmp_path, monkeypatch, capsys, video
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner"):
        pass
    initial = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            video,
            "--first-frame-at=2026-01-02T09:00:00Z",
            "--interval-seconds=0.03",
            "--max-frames=3",
            "--use=recall",
            "--use=create",
            responses=("e", "Initial owner notes", "c", "s", "q"),
        )
    )
    assert initial["quit"] and initial["added"] == 1 and initial["already_present"] == 0
    (first,) = initial["saved_ids"]
    with Vault.open(path, "owner") as vault:
        body = vault.get(first)
        del body["id"]
        assert body["features"] == {}
        assert vault.withdraw([first], revision=vault.revision(), use="create")[
            "changed_ids"
        ] == [first]
        vault.replace(
            first, body | {"description": "A corrected mossy creek", "uses": ["recall"]}
        )
        corrected = vault.get(first)

    moved = video.with_name("renamed.vrs")
    video.rename(moved)
    changed_query = [
        "--first-frame-at=2026-02-03T14:00:00+02:00",
        "--interval-seconds=0.012",
        "--use=create",
    ]
    resumed = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            moved,
            *changed_query,
            "--max-frames=4",
            responses=("s", "n", "n", "s"),
        )
    )
    assert resumed["added"] == resumed["already_present"] == 1
    assert list(resumed["slot_ids"]) == ["0", "3"]
    existing, new = resumed["saved_ids"]
    assert existing == first and new != first
    with Vault.open(path, "owner") as vault:
        original, later = vault.records()
        assert original == corrected
        assert later["id"] == new and later["features"]["rgb_offset_ns"] == 36_000_000
        revision = vault.revision()

    repeat = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            moved,
            *changed_query,
            "--max-frames=1",
            responses=("s",),
        )
    )
    assert repeat["saved_ids"] == [first] and repeat["added"] == 0
    with Vault.open(path, "owner") as vault:
        assert vault.revision() == revision and vault.get(first) == corrected

    status, output = cli(monkeypatch, capsys, path, "recall", "mossy creek")
    assert status == 0 and [row["id"] for row in json.loads(output.out)] == [first]
    status, output = cli(monkeypatch, capsys, path, "brief", "mossy creek")
    assert status == 0 and first not in output.out

    distinct = moved.with_name("another-recording.vrs")
    distinct.write_bytes(b"a different recording with the same capture times")
    second_recording = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            distinct,
            *changed_query,
            "--max-frames=1",
            responses=("s",),
        )
    )
    assert second_recording["added"] == 1 and second_recording["already_present"] == 0
    assert second_recording["saved_ids"][0] not in {first, new}


def test_sparse_sampling_splits_a_crossing_group_at_the_next_review_slots(
    tmp_path, monkeypatch, capsys, video
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner"):
        pass
    grouped = ["--first-frame-at=2026-01-02T09:00:00Z", "--episodes"]
    first = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            video,
            *grouped,
            "--offset-seconds=0.049",
            "--interval-seconds=0.014",
            "--max-frames=3",
            responses=("e", "Keep these notes private", "c", "s"),
        )
    )
    (existing,) = first["saved_ids"]
    assert first["slot_ids"] == {str(index): existing for index in range(3)}

    # Existing span is 52–93 ms. At 30 ms spacing the current samples are 0, 36, 67,
    # and 107 ms. Neither prior boundary coincides with a current sample.
    arguments = [*grouped, "--interval-seconds=0.03", "--use=create"]
    split = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            video,
            *arguments,
            "--max-frames=4",
            responses=("s", "s", "s", "n"),
        )
    )
    before, old = split["saved_ids"]
    assert split["added"] == 1 and split["already_present"] == 1
    assert old == existing and split["slot_ids"] == {"0": before, "1": before, "2": existing}
    with Vault.open(path, "owner") as vault:
        private, preceding = vault.records()
        assert private["description"] == "Keep these notes private"
        assert private["features"] == {"aria_coverage_us": 41_000}
        assert private["uses"] == []
        assert preceding["uses"] == ["create"]

    last = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            video,
            *arguments,
            "--offset-seconds=0.1",
            "--max-frames=1",
            responses=("s",),
        )
    )
    assert last["added"] == 1 and last["saved_ids"][0] not in {before, existing}


def test_withdrawal_recovers_legacy_aria_tail_from_authenticated_replay_span(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "owner.vault"
    # Match the encrypted catalog evidence and cleared record produced by the v0.15 importer.
    stream = bytes(range(32))
    first, last = 40_000_399, 70_000_999
    legacy_key = sha256(
        b"aitwin/aria-vrs/replay-span/v1\x00"
        + stream
        + first.to_bytes(8, "big")
        + last.to_bytes(8, "big")
    ).hexdigest()
    cleared = observation(
        "Approved group with older cleared descriptors",
        occurred_at="2026-01-02T09:00:00.040000Z",
        modality="episode",
        encoder="episode-segment-v1",
        uses=["recall", "create"],
    )
    with Vault.create(path, "owner") as vault:
        aria_group, _ = vault.add_once(
            cleared, ingest_key=legacy_key, source_span=(stream.hex(), first, last)
        )
        unknown, _ = vault.add_once(
            cleared, ingest_key="d1" * 32, source_span=("e1" * 32, first, last)
        )
        original_revision = vault.revision()

    action = (
        "--since=2026-01-02T09:00:00.070001Z",
        "--before=2026-01-02T09:00:00.08Z",
        "--revoke=create",
    )
    preview = receipt(cli(monkeypatch, capsys, path, "withdraw", *action))
    assert preview["revision"] == original_revision
    assert [(row["id"], row["last_sample_at"]) for row in preview["targets"]] == [
        (aria_group, "2026-01-02T09:00:00.070001+00:00")
    ]
    assert [row["id"] for row in preview["uncertain"]] == [unknown]
    with Vault.open(path, "owner") as vault:
        assert vault.revision() == original_revision
        assert vault.get(aria_group) == {**cleared, "id": aria_group}

    applied = receipt(
        cli(monkeypatch, capsys, path, "withdraw", *action, "--confirm", preview["confirmation"])
    )
    assert applied["changed_ids"] == [aria_group] and applied["unresolved_ids"] == [unknown]
    with Vault.open(path, "owner") as vault:
        assert vault.get(aria_group) == {**cleared, "id": aria_group, "uses": ["recall"]}
        assert vault.get(unknown) == {**cleared, "id": unknown}


def test_grouped_single_rgb_frame_retains_zero_duration_after_owner_clear(
    tmp_path, monkeypatch, capsys, video
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner"):
        pass
    approved = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            video,
            "--first-frame-at=2026-01-02T09:00:00Z",
            "--interval-seconds=0.03",
            "--offset-seconds=0.01",
            "--max-frames=1",
            "--episodes",
            "--use=recall",
            responses=("c", "s"),
        )
    )
    (uid,) = approved["saved_ids"]
    with Vault.open(path, "owner") as vault:
        assert vault.get(uid)["features"] == {"aria_coverage_us": 0}
    preview = receipt(
        cli(
            monkeypatch,
            capsys,
            path,
            "withdraw",
            "--since=2026-01-02T09:00:00.012001Z",
            "--before=2026-01-02T09:00:00.013Z",
            "--revoke=recall",
        )
    )
    assert preview["targets"] == preview["uncertain"] == []


@pytest.mark.parametrize(
    ("approved_windows", "crossing_window"),
    [([(40, 70)], (22, 45)), ([(40, 60), (52, 70)], (63, 80))],
    ids=["one-clip", "last-clip-after-group-representative"],
)
def test_replay_skips_a_single_mic_clip_crossing_an_approved_span(
    tmp_path, monkeypatch, capsys, video, approved_windows, crossing_window
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner"):
        pass

    def drafts(_path, *, offset_seconds, first_frame_at, **_options):
        windows = {40: approved_windows, crossing_window[0]: [crossing_window, (85, 100)]}[
            round(offset_seconds * 1000)
        ]
        origin = datetime.fromisoformat(first_frame_at)
        for start, end in windows:
            yield observation(
                "Synchronized frame and microphone clip",
                occurred_at=(origin + timedelta(milliseconds=start)).isoformat(),
                modality="episode",
                features={
                    "rgb_offset_ns": start * 1_000_000,
                    "audio_status": "complete",
                    "audio_offset_ns": start * 1_000_000,
                    "audio_last_offset_ns": end * 1_000_000,
                },
            )

    monkeypatch.setattr(aria, "frame_drafts", drafts)
    options = [
        "--first-frame-at=2026-01-02T09:00:00Z",
        "--interval-seconds=0.032",
        "--audio-seconds=0.032",
        "--use=recall",
        "--use=create",
    ]
    initial = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            video,
            *options,
            "--offset-seconds=0.04",
            "--episodes",
            responses=("s",),
        )
    )
    (old,) = initial["saved_ids"]
    with Vault.open(path, "owner") as vault:
        vault.withdraw([old], revision=vault.revision(), use="create")

    crossing = receipt(
        import_video(
            monkeypatch,
            capsys,
            path,
            video,
            *options,
            f"--offset-seconds={crossing_window[0] / 1000}",
            responses=("s", "s"),
        )
    )
    (new,) = crossing["saved_ids"]
    assert crossing["overlap_skipped"] == crossing["added"] == 1
    assert crossing["already_present"] == 0 and crossing["slot_ids"] == {"1": new}
    with Vault.open(path, "owner") as vault:
        approved, disjoint = vault.records()
        assert approved["id"] == old and approved["uses"] == ["recall"]
        assert disjoint["id"] == new and disjoint["features"]["rgb_offset_ns"] == 85_000_000


def test_recording_mutation_aborts_review_before_saving_changed_source(
    tmp_path, monkeypatch, capsys, video
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "owner"):
        pass

    def change_recording():
        video.write_bytes(b"changed bytes in the VRS file")
        return "s"

    status, output = import_video(
        monkeypatch,
        capsys,
        path,
        video,
        "--first-frame-at=2026-01-02T09:00:00Z",
        "--interval-seconds=0.03",
        "--max-frames=2",
        "--use=create",
        responses=("s", change_recording),
    )
    assert status == 1 and "recording changed" in output.err.casefold()
    with Vault.open(path, "owner") as vault:
        (committed,) = vault.records()
        assert committed["features"]["rgb_offset_ns"] == 0 and committed["uses"] == ["create"]


def test_legacy_vault_requires_migration_before_native_recording_review(
    tmp_path, monkeypatch, capsys, video
):
    path = tmp_path / "legacy.vault"
    path.write_bytes(
        gzip.decompress((Path(__file__).parent / "fixtures/vault-v1.gz").read_bytes())
    )
    password = "v1 sample password"
    with Vault.open(path, password) as vault:
        before = vault.records()

    def unexpected_review():
        pytest.fail("Legacy import reached owner review before validating replay storage.")

    args = ["--first-frame-at=2026-01-02T09:00:00Z", "--interval-seconds=0.03", "--max-frames=1"]
    status, output = import_video(
        monkeypatch,
        capsys,
        path,
        video,
        *args,
        password=password,
        responses=(unexpected_review,),
    )
    assert status == 1 and "migrate" in output.err.casefold()
    migrated = tmp_path / "upgraded.vault"
    with Vault.open(path, password) as vault:
        assert vault.records() == before
        vault.migrate(migrated)
    imported = receipt(
        import_video(
            monkeypatch,
            capsys,
            migrated,
            video,
            *args,
            password=password,
            responses=("s",),
        )
    )
    assert imported["added"] == 1
    with Vault.open(migrated, password) as vault:
        assert vault.records()[:-1] == before
