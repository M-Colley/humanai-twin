import json
from datetime import UTC, datetime, timedelta

import pytest

from aitwin import cli
from aitwin.aria import _source_identity
from aitwin.aria_clock import load_alignment
from aitwin.aria_range import replay_key
from aitwin.capture import observation
from aitwin.preferences import comparison
from aitwin.vault import Vault
from aitwin.workflow import LiveTwin

ORIGIN = datetime(2026, 1, 1, 12, tzinfo=UTC)
PASSWORD = "synthetic Aria alignment test"


def _anchor(offset, lower, upper):
    return {
        "offset_ns": offset,
        "earliest": (ORIGIN + timedelta(microseconds=lower)).isoformat(),
        "latest": (ORIGIN + timedelta(microseconds=upper)).isoformat(),
    }


def _document(path, anchors, ppm=0, identity=bytes(32)):
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "recording_fingerprint": identity.hex(),
                "max_drift_ppm": ppm,
                "anchors": anchors,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_alignment_encloses_all_sampled_points_of_a_hidden_variable_rate_clock(tmp_path):
    alignment = load_alignment(
        _document(
            tmp_path / "clock.json",
            [
                _anchor(0, 0, 0),
                _anchor(1_000_000_000, 1_000_000, 1_000_000),
            ],
            ppm=100,
        )
    )
    # The hidden clock advances at +100 ppm and then -100 ppm between the references.
    for microseconds in range(0, 1_000_001, 25_000):
        exact = ORIGIN + timedelta(
            microseconds=microseconds + min(microseconds, 1_000_000 - microseconds) // 10_000
        )
        estimate = alignment.estimate(microseconds * 1000, microseconds * 1000)
        assert estimate.ended_at == estimate.occurred_at
        assert abs(estimate.occurred_at - exact) <= timedelta(
            microseconds=estimate.uncertainty_us
        )
    middle = alignment.estimate(500_000_000, 750_000_000)
    assert middle.occurred_at == ORIGIN + timedelta(microseconds=500_000)
    assert middle.features()["aria_coverage_us"] == 250_000
    assert middle.features()["aria_wall_time_uncertainty_us"] == 50


def test_alignment_rejects_impossible_ranges_and_rounds_end_outward(tmp_path):
    path = tmp_path / "clock.json"
    with pytest.raises(ValueError, match="conflict"):
        load_alignment(
            _document(path, [_anchor(0, 0, 0), _anchor(1_000_000_000, 1_000_001, 1_000_001)])
        )
    with pytest.raises(ValueError, match="increasing"):
        load_alignment(_document(path, [_anchor(0, 0, 1), _anchor(0, 0, 1)]))
    alignment = load_alignment(_document(path, [_anchor(0, 0, 0), _anchor(1_000, 1, 1)]))
    with pytest.raises(ValueError, match="bracket"):
        alignment.estimate(0, 1_001)
    point = alignment.estimate(999, 999)
    assert point.occurred_at == ORIGIN and point.uncertainty_us == 1
    span = alignment.estimate(1, 999)
    assert span.ended_at == ORIGIN + timedelta(microseconds=1)
    assert span.uncertainty_us == 1


def test_clock_cli_binds_source_previews_and_retimes_without_resetting_owner_permissions(
    tmp_path, monkeypatch, capsys
):
    recording = tmp_path / "recording.vrs"
    recording.write_bytes(b"offline source bytes for an already approved synthetic record")
    identity, _ = _source_identity(recording)
    anchors = tmp_path / "anchors.json"
    anchors.write_text(
        json.dumps(
            [
                _anchor(0, 0, 10),
                _anchor(1_000_000_000, 1_000_000, 1_000_010),
            ]
        ),
        encoding="utf-8",
    )
    saved = tmp_path / "alignment.json"

    def ask_unexpectedly(_):
        raise AssertionError("Fitting a local file should not request a vault passphrase")

    monkeypatch.setattr(cli.getpass, "getpass", ask_unexpectedly)
    assert (
        cli.main(
            [
                "aria-clock",
                "fit",
                str(recording),
                "--anchors",
                str(anchors),
                "--max-drift-ppm",
                "0",
                "--output",
                str(saved),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["anchor_count"] == 2
    load_alignment(saved).require_source(identity)
    changed_source = tmp_path / "different.vrs"
    changed_source.write_bytes(b"different data")
    altered_identity, _ = _source_identity(changed_source)
    with pytest.raises(ValueError, match="different Aria recording"):
        load_alignment(saved).require_source(altered_identity)

    vault_path = tmp_path / "owner.vault"
    first, last = 100_000_000, 250_000_000
    original = observation(
        "Greenhouse fern", uses=["create", "recall"], features={"owner": "keep"}
    )
    with Vault.create(vault_path, PASSWORD) as vault:
        identifier, _ = vault.add_once(
            original,
            ingest_key=replay_key(identity, first, last).hex(),
            source_span=(identity.hex(), first, last),
        )
        vault.add(observation("Greenhouse water", uses=["create", "recall"]))
        brief = LiveTwin(vault).current().assist("greenhouse", "illustration")
        feedback = comparison(vault, brief, identifier)

    monkeypatch.setattr(cli.getpass, "getpass", lambda _: PASSWORD)
    command = [
        "--vault",
        str(vault_path),
        "aria-clock",
        "apply",
        identifier,
        "--alignment",
        str(saved),
    ]
    assert cli.main(command) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["status"] == "preview" and preview["dependent_comparison_ids"] == [feedback]
    assert preview["occurred_at"] == "2026-01-01T12:00:00.100005+00:00"
    assert preview["last_sample_at"] == "2026-01-01T12:00:00.250005+00:00"
    assert preview["uncertainty_microseconds"] == 5
    with Vault.open(vault_path, PASSWORD) as vault:
        assert vault.get(identifier) == {**original, "id": identifier}
        vault.add(observation("Another experience"))
    assert cli.main([*command, "--confirm", preview["confirmation"]]) == 1
    assert "Preview again" in capsys.readouterr().err
    assert cli.main(command) == 0
    preview = json.loads(capsys.readouterr().out)
    assert cli.main([*command, "--confirm", preview["confirmation"]]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "applied"
    with Vault.open(vault_path, PASSWORD) as vault:
        aligned = vault.get(identifier)
        assert aligned["description"] == original["description"]
        assert aligned["uses"] == original["uses"]
        assert aligned["features"] == {
            "owner": "keep",
            "aria_wall_time_basis": "calibrated_device_anchor",
            "aria_wall_time_uncertainty_us": 5,
            "aria_coverage_us": 150000,
        }
        with pytest.raises(KeyError):
            vault.get(feedback)

    assert cli.main(["--vault", str(vault_path), "edit", identifier, "--clear-features"]) == 0
    capsys.readouterr()
    assert (
        cli.main(["--vault", str(vault_path), "edit", identifier, "--at", "2026-01-01T12:00:01Z"])
        == 0
    )
    capsys.readouterr()
    with Vault.open(vault_path, PASSWORD) as vault:
        assert vault.get(identifier)["features"] == {
            "aria_wall_time_basis": "owner_edited_wall_time",
            "aria_coverage_us": 150000,
        }


def test_editing_an_older_single_aria_frame_invalidates_its_historical_clock(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, PASSWORD) as vault:
        uid = vault.add(
            observation(
                "Greenhouse single frame",
                modality="image",
                encoder="aria-rgb+test",
                uses=["recall"],
                occurred_at="2026-01-01T12:00:00Z",
            )
        )
    monkeypatch.setattr(cli.getpass, "getpass", lambda _: PASSWORD)
    options = ["--vault", str(path)]
    recall = [*options, "recall", "greenhouse", "--before", "2026-01-01T12:00:05Z"]
    assert cli.main(recall) == 0
    assert json.loads(capsys.readouterr().out)[0]["id"] == uid
    assert cli.main([*options, "edit", uid, "--at", "2026-01-01T12:00:01Z"]) == 0
    capsys.readouterr()
    assert cli.main(recall) == 0
    assert json.loads(capsys.readouterr().out) == []
    with Vault.open(path, PASSWORD) as vault:
        assert vault.get(uid)["features"] == {"aria_wall_time_basis": "owner_edited_wall_time"}
