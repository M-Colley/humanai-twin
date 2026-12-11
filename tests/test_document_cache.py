import gzip
import io
import json
import sqlite3
from contextlib import closing
from hashlib import sha256, shake_256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from aitwin.capture import observation
from aitwin.cli import main
from aitwin.semantic import MiniLMEncoder
from aitwin.vault import Vault, VaultError
from aitwin.visual_memory import encode_visual
from aitwin.workflow import LiveTwin

QUERY = "forest route"
CHECKPOINT = sha256(b"test MiniLM checkpoint").digest()


class CountingEncoder(MiniLMEncoder):
    def __init__(self, cache_key=CHECKPOINT, *, on_encode=None):
        self.cache_key = cache_key
        self.calls = []
        self.on_encode = on_encode

    def vector(self, text):
        digest = shake_256(self.cache_key + text.encode()).digest(383)
        row = np.empty(384, dtype=np.float32)
        row[0] = 1
        row[1:] = np.frombuffer(digest, dtype=np.uint8) * np.float32(1 / 65536)
        return row / np.linalg.norm(row)

    def encode(self, texts):
        self.calls.extend(texts)
        if self.on_encode is not None:
            callback, self.on_encode = self.on_encode, None
            callback()
        return np.stack([self.vector(text) for text in texts])


def event(text, *, hour=12, uses=("recall", "create")):
    return observation(text, occurred_at=f"2026-01-01T{hour:02}:00:00Z", uses=uses)


def pages(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("SELECT 1 FROM sqlite_schema WHERE name='document_vectors'").fetchone():
            return dict(db.execute("SELECT number, sealed FROM document_vectors"))
        return {}


def cache_entries(vault, ids, encoder_key=CHECKPOINT):
    return vault._read_document_vectors(vault.revision(), encoder_key, ids)


def test_reopening_uses_only_query_inference_and_preserves_briefs(tmp_path):
    path = tmp_path / "owner.db"
    encoder = CountingEncoder()
    with Vault.create(path, "owner") as vault:
        common, recall, create, hidden = vault.add_many(
            [
                event("Forest with a winding river"),
                event("Forest footpath", uses=("recall",)),
                event("Forest sunrise", uses=("create",)),
                event("Forest private clearing", uses=()),
            ]
        )
        revision = vault.revision()
        twin = LiveTwin(vault, semantic_model=encoder).current()
        expected_recall = twin.assist(QUERY, "walk planning", purpose="recall")
        expected_create = twin.assist(QUERY, "walk planning", purpose="create")
        assert vault.revision() == revision
        assert set(expected_recall["evidence_ids"]) == {common, recall}
        assert set(expected_create["evidence_ids"]) == {common, create}
        assert sorted(encoder.calls) == sorted(
            ["Forest with a winding river", "Forest footpath", "Forest sunrise", QUERY, QUERY]
        )
        entries = cache_entries(vault, [common, recall, create, hidden])
        assert set(entries) == {common, recall, create}
        assert (
            entries[common]
            == encoder.vector("Forest with a winding river").astype("<f4").tobytes()
        )
    raw = path.read_bytes()
    assert b"Forest with a winding river" not in raw
    assert entries[common] not in raw
    assert len(pages(path)) == 1
    reopened = CountingEncoder()
    with Vault.open(path, "owner") as vault:
        twin = LiveTwin(vault, semantic_model=reopened).current()
        assert twin.assist(QUERY, "walk planning", purpose="recall") == expected_recall
        assert twin.assist(QUERY, "walk planning", purpose="create") == expected_create
        assert vault.revision() == revision
    assert reopened.calls == [QUERY, QUERY]


def test_checkpoint_and_vault_identity_are_required(tmp_path):
    path = tmp_path / "first.db"
    document = "Forest with a ferryman"
    with Vault.create(path, "same phrase") as vault:
        uid = vault.add(event(document))
        encoder = CountingEncoder()
        LiveTwin(vault, semantic_model=encoder).current()
        assert encoder.calls == [document]
        original = cache_entries(vault, [uid])[uid]
    with Vault.create(tmp_path / "other.db", "same phrase") as other:
        other.add(event(document))
        encoder = CountingEncoder()
        LiveTwin(other, semantic_model=encoder).current()
        assert encoder.calls == [document]
    with Vault.open(path, "same phrase") as vault:
        replacement_key = sha256(b"second test MiniLM checkpoint").digest()
        encoder = CountingEncoder(replacement_key)
        LiveTwin(vault, semantic_model=encoder).current()
        assert encoder.calls == [document]
        replacement = cache_entries(vault, [uid], replacement_key)[uid]
        assert replacement != original


def test_corrupt_derived_page_is_recomputed_without_changing_revision(tmp_path):
    path = tmp_path / "owner.db"
    document = "Forest where a fallen branch crosses the stream"
    with Vault.create(path, "owner") as vault:
        vault.add(event(document))
        revision = vault.revision()
        twin = LiveTwin(vault, semantic_model=CountingEncoder()).current()
        baseline = twin.model.recall(QUERY)
    [(page, sealed)] = pages(path).items()
    damaged = sealed[:-1] + bytes([sealed[-1] ^ 1])
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE document_vectors SET sealed = ? WHERE number = ?", (damaged, page))
    with Vault.open(path, "owner") as vault:
        assert vault.revision() == revision
        encoder = CountingEncoder()
        twin = LiveTwin(vault, semantic_model=encoder).current()
        assert twin.model.recall(QUERY) == baseline
        assert encoder.calls == [document, QUERY]
        assert vault.revision() == revision
        assert pages(path)[page] != damaged


def test_revoke_forget_and_correct_retire_the_changed_page(tmp_path):
    path = tmp_path / "owner.db"
    withdrawn = "Forest gravel crossing that I want to withdraw"
    retained = "Forest trail I want to keep"
    encoder = CountingEncoder()
    with Vault.create(path, "owner") as vault:
        ids = vault.add_many(
            [event(withdrawn), *[event("Unapproved observation", uses=())] * 127, event(retained)]
        )
        target, distant = ids[0], ids[-1]
        live = LiveTwin(vault, semantic_model=encoder)
        live.current()
        before = pages(path)
        assert set(before) == {0, 1}
        assert encoder.calls == [withdrawn, retained]

        vault.withdraw([target], revision=vault.revision(), use="create")
        assert pages(path) == {1: before[1]}
        assert before[0] not in path.read_bytes()
        twin = live.current()
        assert encoder.calls == [withdrawn, retained]
        assert set(twin.assist(QUERY, "walk", purpose="recall")["evidence_ids"]) == {
            target,
            distant,
        }
        assert twin.assist(QUERY, "walk", purpose="create")["evidence_ids"] == [distant]
        assert set(cache_entries(vault, [target, distant])) == {target, distant}

        old = pages(path)[0]
        assert vault.forget(target)
        assert pages(path) == {1: before[1]}
        assert old not in path.read_bytes()
        assert live.current().assist(QUERY, "walk", purpose="recall")["evidence_ids"] == [distant]
        assert set(cache_entries(vault, [target, distant])) == {distant}

        corrected = "Forest route with a corrected trail description"
        vault.replace(distant, event(corrected))
        assert not pages(path)
        live.current()
        assert corrected == encoder.calls[-1]
    fresh = CountingEncoder()
    with Vault.open(path, "owner") as vault:
        twin = LiveTwin(vault, semantic_model=fresh).current()
        assert twin.assist(QUERY, "walk", purpose="recall")["evidence_ids"] == [distant]
        assert fresh.calls == [QUERY]


def test_historical_queries_fill_partial_page_without_erasing_other_entries(tmp_path):
    path = tmp_path / "owner.db"
    boundary = "2026-01-01T12:00:00Z"
    early_text, late_text = "Forest at sunrise", "Forest at sunset"
    with Vault.create(path, "owner") as vault:
        early, late = vault.add_many([event(early_text, hour=8), event(late_text, hour=16)])
        encoder = CountingEncoder()
        twin = LiveTwin(vault, semantic_model=encoder, before=boundary).current()
        assert encoder.calls == [early_text]
        assert set(twin.records) == {early}
        assert set(cache_entries(vault, [early, late])) == {early}
    with Vault.open(path, "owner") as vault:
        encoder = CountingEncoder()
        twin = LiveTwin(vault, semantic_model=encoder, since=boundary).current()
        assert encoder.calls == [late_text]
        assert set(twin.records) == {late}
        assert set(cache_entries(vault, [early, late])) == {early, late}
    with Vault.open(path, "owner") as vault:
        encoder = CountingEncoder()
        twin = LiveTwin(vault, semantic_model=encoder).current()
        assert set(twin.records) == {early, late}
        assert encoder.calls == []


def test_concurrent_withdrawal_prevents_stale_cache_publication(tmp_path):
    path = tmp_path / "owner.db"
    document = "Forest along the ridge"
    with Vault.create(path, "owner") as vault, Vault.open(path, "owner") as other:
        uid = vault.add(event(document))
        revision = vault.revision()
        encoder = CountingEncoder(on_encode=lambda: other.forget(uid))
        live = LiveTwin(vault, semantic_model=encoder)
        assert live.current().revision == revision
        assert encoder.calls == [document]
        assert not pages(path)
        with pytest.raises(VaultError, match="changed"), vault.guard_revision(revision):
            pytest.fail("stale publication passed the revision guard")
        assert live.current().assist(QUERY, "walk", purpose="recall")["evidence_ids"] == []
    with Vault.open(path, "owner") as reopened:
        assert cache_entries(reopened, [uid]) == {}


def test_backup_reuses_vectors_while_migration_and_rekey_rebuild(tmp_path):
    source, backup, migrated, rekeyed = (
        tmp_path / name for name in ("source.db", "backup.db", "migrated.db", "rekeyed.db")
    )
    document = "Forest on a bank of pale reeds"
    with Vault.create(source, "owner") as vault:
        uid = vault.add(event(document))
        live = LiveTwin(vault, semantic_model=CountingEncoder())
        initial = live.current().model.recall(QUERY)
        vault.backup(backup)
        vault.migrate(migrated)
        vault.rekey(rekeyed, "new owner passphrase")
    assert pages(source) == pages(backup)
    assert not pages(migrated) and not pages(rekeyed)
    for path, password, required in (
        (backup, "owner", [QUERY]),
        (migrated, "owner", [document, QUERY]),
        (rekeyed, "new owner passphrase", [document, QUERY]),
    ):
        encoder = CountingEncoder()
        with Vault.open(path, password) as reopened:
            twin = LiveTwin(reopened, semantic_model=encoder).current()
            assert twin.model.recall(QUERY) == initial
            assert encoder.calls == required
            assert set(cache_entries(reopened, [uid])) == {uid}


def test_cli_contrast_recall_and_journey_share_only_permitted_document_vectors(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "owner.db"
    checkpoint = tmp_path / "checkpoint"
    packet = tmp_path / "participant.zip"
    common_text, recall_text = "Forest with a blue stream", "Forest hidden footpath"
    with Image.new("RGB", (12, 12), "blue") as image:
        visual = encode_visual(image)
    with Vault.create(path, "owner") as vault:
        common = vault.add({**event(common_text), "features": {"visual_memory": visual}})
        recall = vault.add(event(recall_text, uses=("recall",)))
        vault.add(event("Forest denied", uses=()))
    calls = []

    def open_encoder(self, folder):
        assert folder == checkpoint
        fake = CountingEncoder()
        self.cache_key, self.encode = fake.cache_key, fake.encode
        calls.append(fake.calls)

    monkeypatch.setattr(MiniLMEncoder, "__init__", open_encoder)

    def run(command, *args):
        monkeypatch.setattr("sys.stdin", io.StringIO("owner\n"))
        result = main(
            [
                "--password-stdin",
                "--vault",
                str(path),
                command,
                QUERY,
                "--semantic-model",
                str(checkpoint),
                *args,
            ]
        )
        output = capsys.readouterr()
        assert result == 0, output.err
        return json.loads(output.out)

    trial = run("contrast", "--context", "walk", "--output", str(packet), "--size", "64")
    assert calls[-1] == [common_text, QUERY, QUERY]
    for arm in trial["images"].values():
        assert common in str(arm) and recall not in str(arm)
    with ZipFile(packet) as archive:
        assert sorted(archive.namelist()) == ["A.png", "B.png"]
    assert {hit["id"] for hit in run("recall")} == {common, recall}
    assert calls[-1] == [recall_text, QUERY]
    journey = run("journey", "--context", "walk", "--purpose", "recall")
    assert set(journey["assistance"]["evidence_ids"]) == {common, recall}
    assert calls[-1] == [QUERY]


def test_legacy_vault_uses_only_the_unlocked_session_cache(tmp_path):
    path = tmp_path / "legacy.db"
    fixture = Path(__file__).parent / "fixtures" / "vault-v1.gz"
    path.write_bytes(gzip.decompress(fixture.read_bytes()))
    document = "Forest route alongside a chestnut grove"
    password = "v1 sample password"
    with Vault.open(path, password) as vault:
        assert vault.format_version == 1
        for row in vault.records():
            vault.forget(row["id"])
        uid = vault.add(event(document))
        encoder = CountingEncoder()
        live = LiveTwin(vault, semantic_model=encoder)
        snapshot = live.current()
        assert live.current() is snapshot
        assert encoder.calls == [document]
    assert not pages(path)
    with Vault.open(path, password) as vault:
        encoder = CountingEncoder()
        twin = LiveTwin(vault, semantic_model=encoder).current()
        assert twin.assist(QUERY, "walk", purpose="recall")["evidence_ids"] == [uid]
        assert encoder.calls == [document, QUERY]
    assert not pages(path)
