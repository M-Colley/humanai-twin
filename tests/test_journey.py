import hashlib
import json
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest
from PIL import Image

from aitwin.journey import replay, review_manifest
from aitwin.vault import ReplayOverlapError, Vault, VaultError


def recording(folder, rows=4):
    Image.new("RGB", (16, 16), "#556644").save(folder / "frame.png")
    with wave.open(str(folder / "speech.wav"), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * 1600)
    path = folder / "replay.jsonl"
    origin = datetime(2026, 1, 1, tzinfo=UTC)
    with path.open("w", encoding="utf-8") as handle:
        for slot in range(rows):
            json.dump(
                {
                    "at": (origin + timedelta(seconds=slot)).isoformat(),
                    "image": "frame.png",
                    "audio": "speech.wav",
                    "note": "I noticed the quiet woodland.",
                    "tags": ["walk"],
                },
                handle,
            )
            handle.write("\n")
    return path


def answers(monkeypatch, responses):
    sequence = iter(responses)
    monkeypatch.setattr("builtins.input", lambda prompt: next(sequence))


def test_replay_marshals_real_inputs_and_requires_owner_approval(tmp_path, monkeypatch):
    manifest = recording(tmp_path)
    assert "visual_memory" not in next(replay(manifest))["features"]
    samples = list(replay(manifest, visual_memory=True))
    assert len(samples) == 4
    assert all(s["uses"] == [] and s["features"]["rms_dbfs"] is None for s in samples)
    assert all(s["features"]["visual_memory"]["version"] == 1 for s in samples)
    assert "Owner note: I noticed the quiet woodland." in samples[0]["description"]
    assert str(manifest) not in str(samples)
    with Vault.create(tmp_path / "owner.db", "pass") as vault:
        answers(monkeypatch, ["n"])
        assert review_manifest(vault, manifest, "study")["added"] == 0
        assert vault.records() == []
        answers(monkeypatch, ["r", "positive", "u", "recall", "c", "s"])
        approved = review_manifest(vault, manifest, "study")
        (event,) = vault.records()
        assert event["id"] == approved["slot_ids"][3]
        assert event["uses"] == ["recall"] and event["reaction"] == "positive"
        assert event["features"] == {}
        answers(monkeypatch, ["s"])
        assert review_manifest(vault, manifest, "study", uses=["create"])["already_present"] == 1
        assert vault.records() == [event]


def test_split_replay_overlaps_preserve_withdrawal_and_require_approval_of_new_pieces(
    tmp_path, monkeypatch
):
    manifest = recording(tmp_path)
    path = tmp_path / "owner.db"
    with Vault.create(path, "pass") as vault:
        answers(monkeypatch, ["x", "2", "s", "n"])
        first = review_manifest(vault, manifest, "study", uses=["create"])
        old = first["saved_ids"][0]
        event = vault.get(old)
        event.pop("id")
        vault.replace(
            old, event | {"uses": [], "description": "Owner correction", "features": {}}
        )
        answers(monkeypatch, ["u", "", "c", "s", "s", "e", "Later recording", "s"])
        resumed = review_manifest(vault, manifest, "study", uses=["create"])
        assert resumed["added"] == resumed["already_present"] == 1
        later = resumed["saved_ids"][1]
        assert resumed["slot_ids"] == {0: old, 1: old, 2: later, 3: later}
        assert (
            vault.get(old)["description"] == "Owner correction" and vault.get(old)["uses"] == []
        )
        assert vault.get(later)["description"] == "Later recording"
        assert vault.get(later)["uses"] == [] and vault.get(later)["features"] == {}
        vault.migrate(tmp_path / "compact.db")
        vault.backup(tmp_path / "backup.db")
    for copy in [path, tmp_path / "compact.db", tmp_path / "backup.db"]:
        with Vault.open(copy, "pass") as vault:
            rev = vault.revision()
            answers(monkeypatch, ["s"] * 4)
            smaller = review_manifest(
                vault, manifest, "study", max_gap_seconds=0.5, uses=["create"]
            )
            assert smaller["slot_ids"] == resumed["slot_ids"] and smaller["added"] == 0
            assert vault.revision() == rev and vault.get(old)["uses"] == []
            assert vault.forget(old)
            answers(monkeypatch, ["s", "n", "s"])
            skipped = review_manifest(vault, manifest, "study")
            assert skipped["saved_ids"] == [later] and skipped["added"] == 0
            answers(monkeypatch, ["s", "s", "s"])
            restored = review_manifest(vault, manifest, "study")
            assert restored["added"] == 1 and restored["saved_ids"][0] != old
            assert len(vault.records()) == 2


@pytest.mark.parametrize(
    "row",
    [
        {"note": "incomplete"},
        {"at": "2026-02-01T12:00:00", "note": "timezone missing"},
        {"at": "2026-02-01T12:00:00Z", "image": "../outside.png"},
        {"at": "2026-02-01T12:00:00Z", "note": "text", "unknown": "field"},
    ],
)
def test_invalid_manifest_identifies_line_and_retains_no_sample(tmp_path, row):
    source = tmp_path / "input.jsonl"
    source.write_text("\n" + json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        list(replay(source))


def test_overlapping_replay_race_has_one_winner(tmp_path):
    path = tmp_path / "race.db"
    with Vault.create(path, "pass"):
        pass
    ready = Barrier(2, timeout=30)
    stream = hashlib.sha256(b"test stream").hexdigest()

    def save(first):
        with Vault.open(path, "pass") as vault:
            ready.wait()
            try:
                uid, created = vault.add_once(
                    {"description": "seen"},
                    ingest_key=str(first) * 64,
                    source_span=(stream, first, first + 2),
                )
                return uid, created
            except ReplayOverlapError as conflict:
                assert conflict.cuts == ((2,) if first == 0 else (3,))
                return None, False

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcome = list(executor.map(save, (0, 2)))
    assert sum(added for _, added in outcome) == 1
    assert bytes.fromhex(stream) not in path.read_bytes()
    with Vault.open(path, "pass") as vault:
        assert len(vault.records()) == 1


def test_old_key_only_replay_acquires_span_once_and_verifies_time_identity(tmp_path):
    key, stream = "a" * 64, "b" * 64
    with Vault.create(tmp_path / "legacy-key.db", "pass") as vault:
        uid, _ = vault.add_once({"description": "first"}, ingest_key=key)
        assert vault.add_once({}, ingest_key=key, source_span=(stream, 2, 4)) == (uid, False)
        assert vault.add_once({}, ingest_key="f" * 64, source_span=(stream, 3, 4)) == (uid, False)
        with pytest.raises(VaultError, match="Source timing"):
            vault.add_once({}, ingest_key="c" * 64, source_span=(stream, 2, 4))
        with pytest.raises(ReplayOverlapError) as conflict:
            vault.add_once({}, ingest_key="d" * 64, source_span=(stream, 1, 6))
        assert conflict.value.cuts == (2, 5)
        assert len(vault.records()) == 1
