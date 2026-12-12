import gzip
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest

from aitwin import vault as storage
from aitwin.vault import Vault, VaultError

EARLY = "2026-01-01T12:00:00+00:00"
LATER = "2026-01-02T12:00:00+00:00"
END = "2026-01-03T12:00:00+00:00"


def _set_clock(monkeypatch, stamp):
    monkeypatch.setattr(storage, "_knowledge_now", lambda: datetime.fromisoformat(stamp))


def _known(vault, cutoff=END):
    return vault.records_with_revision(known_before=cutoff)[1]


def test_known_before_is_exclusive_even_when_event_times_are_backdated(tmp_path, monkeypatch):
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        _set_clock(monkeypatch, EARLY)
        first = vault.add({"description": "Beech walk", "occurred_at": "2023-01-01T00:00Z"})
        second = vault.add({"description": "Harbor walk"})
        _set_clock(monkeypatch, LATER)
        third = vault.add({"description": "Late import", "occurred_at": "2020-01-01T00:00Z"})
        a, b, c = vault.records()
        revision = vault.revision()

        assert _known(vault, EARLY) == []
        assert vault.records_with_revision(known_before="2026-01-02T14:00+02:00") == (
            revision,
            [a, b],
        )
        assert _known(vault, datetime.fromisoformat(END)) == [a, b, c]
        assert [a["id"], b["id"], c["id"]] == [first, second, third]
        assert set(c) == {"description", "occurred_at", "id"}


@pytest.mark.parametrize("cutoff", ["", "2026-01-02", "2026-01-02T12:00", 1, True, []])
def test_known_before_requires_a_timestamp_with_an_offset(tmp_path, cutoff):
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        with pytest.raises(ValueError, match="UTC offset"):
            vault.records_with_revision(known_before=cutoff)


def test_no_op_and_exact_or_covered_replays_preserve_approval_time(tmp_path, monkeypatch):
    original = {"description": "A first approval", "uses": ["recall"]}
    source, key = "11" * 32, "22" * 32
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        _set_clock(monkeypatch, EARLY)
        uid, created = vault.add_once(original, ingest_key=key)
        assert created
        _set_clock(monkeypatch, LATER)
        vault.replace(uid, dict(original))
        later = {"description": "Rejected replay edits", "uses": ["create"]}
        assert vault.add_once(later, ingest_key=key, source_span=(source, 10, 20)) == (uid, False)
        assert vault.add_once(later, ingest_key="33" * 32, source_span=(source, 12, 18)) == (
            uid,
            False,
        )
        assert _known(vault, LATER) == [vault.get(uid)] == [{**original, "id": uid}]


def test_edits_and_changed_grants_move_only_the_current_version(tmp_path, monkeypatch):
    descriptor = {"description": "Pine path", "uses": ["recall", "create"]}
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        _set_clock(monkeypatch, EARLY)
        uid, stable = vault.add_many([descriptor, {"description": "Earlier audio"}])
        a, b = vault.records()
        comparison = {"kind": "comparison", "references": [{"id": uid}, {"id": stable}]}
        decision = vault.add_checked(comparison, expected=[a, b])
        assert [row["id"] for row in _known(vault, LATER)] == [uid, stable, decision]

        _set_clock(monkeypatch, LATER)
        changed = {**descriptor, "description": "Birch path"}
        vault.replace(uid, changed)
        assert _known(vault, LATER) == [b]
        assert _known(vault) == [{**changed, "id": uid}, b]

        vault.withdraw([uid], revision=vault.revision(), use="create")
        assert vault.get(uid)["uses"] == ["recall"]
        assert _known(vault, LATER) == [b]
        _set_clock(monkeypatch, END)
        vault.replace(uid, changed)
        assert _known(vault) == [b]
        assert vault.get(uid)["uses"] == ["recall", "create"]


def test_legacy_rows_stay_unknown_and_old_writers_clear_obsolete_stamps(tmp_path, monkeypatch):
    flat_path = tmp_path / "legacy.db"
    fixture = Path(__file__).parent / "fixtures/vault-v1.gz"
    flat_path.write_bytes(gzip.decompress(fixture.read_bytes()))
    with Vault.open(flat_path, "v1 sample password") as vault:
        old_rows = vault.records()
        assert _known(vault) == []
        _set_clock(monkeypatch, EARLY)
        fresh = vault.add({"description": "First tracked flat vault write"})
        assert _known(vault) == [vault.get(fresh)]
        assert vault.records()[:-1] == old_rows

    path = tmp_path / "segmented.db"
    with Vault.create(path, "owner") as vault:
        tracked = vault.add({"description": "First reviewed version"})
        assert _known(vault) == [vault.get(tracked)]
    with Vault.open(path, "owner") as earlier_client:
        # The previous client uses the same authenticated row mutations without stamping.
        with monkeypatch.context() as patch:
            patch.setattr(earlier_client, "_insert_known", earlier_client._insert)
            earlier_client.replace(tracked, {"description": "Edited in earlier software"})
            untracked = earlier_client.add({"description": "Earlier client ingest"})
    with Vault.open(path, "owner") as vault:
        assert [row["id"] for row in vault.records()] == [tracked, untracked]
        assert _known(vault) == []
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_times").fetchone() == (0,)


def test_transfer_preserves_stamps_and_forgetting_erases_its_metadata(tmp_path, monkeypatch):
    source = tmp_path / "source.db"
    backup, compact, rekeyed = (tmp_path / name for name in ("backup.db", "compact.db", "key.db"))
    with Vault.create(source, "owner") as vault:
        _set_clock(monkeypatch, EARLY)
        first = vault.add({"description": "A first approval"})
        _set_clock(monkeypatch, LATER)
        second = vault.add({"description": "A second approval"})
        a, b = vault.records()
        vault.backup(backup)
        vault.migrate(compact)
        vault.rekey(rekeyed, "new owner")
        assert vault.forget(first)
        assert _known(vault) == [b]
    with closing(sqlite3.connect(source)) as db:
        assert db.execute("SELECT COUNT(*) FROM knowledge_times").fetchone() == (1,)
        assert (
            db.execute("SELECT token FROM knowledge_times").fetchall()
            == db.execute("SELECT token FROM experiences").fetchall()
        )
    for path, password in ((backup, "owner"), (compact, "owner"), (rekeyed, "new owner")):
        with Vault.open(path, password) as vault:
            assert _known(vault, LATER) == [a]
            assert _known(vault) == [a, b]
            assert vault.get(second) == b


def test_timestamps_are_token_bound_and_missing_stamps_exclude_only_that_row(
    tmp_path, monkeypatch
):
    path = tmp_path / "owner.db"
    with Vault.create(path, "owner") as vault:
        _set_clock(monkeypatch, EARLY)
        ids = vault.add_many([{"description": "first"}, {"description": "second"}])
        a, b = vault.records()
        with closing(sqlite3.connect(path)) as db, db:
            (a_token, sealed), (b_token, _) = db.execute(
                "SELECT token, sealed FROM knowledge_times ORDER BY token"
            ).fetchall()
            db.execute("UPDATE knowledge_times SET sealed=? WHERE token=?", (sealed, b_token))
        assert vault.records() == [a, b]
        with pytest.raises(VaultError, match="approval time failed authentication"):
            _known(vault, EARLY)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("DELETE FROM knowledge_times WHERE token=?", (b_token,))
            assert db.execute("SELECT token FROM knowledge_times").fetchone() == (a_token,)
        assert vault.records() == [a, b]
        (remaining,) = _known(vault)
        assert remaining["id"] in ids
