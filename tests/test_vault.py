import os
import sqlite3
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from uuid import uuid4

import pytest

from aitwin.vault import Vault, VaultError


def test_round_trip_inspect_revise_and_forget(tmp_path):
    path = tmp_path / "mémoire #1.db"
    password = "my private password"
    record = {"caption": "alpine stream", "affect": {"joy": 0.75}, "tags": [None, True]}
    with Vault.create(path, password) as vault:
        first = vault.add(record)
        second = vault.add(record)
        assert first != second
        assert "id" not in record
        assert vault.get(first) == {"id": first, **record}
        vault.replace(first, {"caption": "corrected stream"})
        assert vault.records() == [
            {"id": first, "caption": "corrected stream"},
            {"id": second, **record},
        ]
    with Vault.open(path, password) as vault:
        assert vault.forget(first)
        assert not vault.forget(first)
        with pytest.raises(KeyError):
            vault.get(first)
        with pytest.raises(KeyError):
            vault.replace(first, {"caption": "unavailable"})
        assert vault.records() == [{"id": second, **record}]
        assert not vault.forget("malformed")
        with pytest.raises(KeyError):
            vault.get("malformed")
    with Vault.open(path, password) as vault:
        assert [entry["id"] for entry in vault.records()] == [second]
    with pytest.raises(VaultError):
        vault.records()
    raw = path.read_bytes()
    for secret in [password, "alpine stream", "corrected stream", "caption", first, second]:
        assert secret.encode() not in raw
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0


def test_creation_is_exclusive_and_authentication_is_required(tmp_path):
    path = tmp_path / "vault.db"
    with pytest.raises(FileNotFoundError):
        Vault.open(path, "password")
    assert not path.exists()
    with pytest.raises(ValueError):
        Vault.create(path, "")
    assert not path.exists()
    with Vault.create(path, "password") as vault:
        uid = vault.add({"private": "detail"})
    with pytest.raises(FileExistsError):
        Vault.create(path, "different password")
    with pytest.raises(VaultError):
        Vault.open(path, "different password")
    with Vault.open(path, "password") as vault:
        assert vault.get(uid)["private"] == "detail"
        with pytest.raises(KeyError):
            vault.get(str(uuid4()))


def test_rejects_ambiguous_json_and_reserved_id(tmp_path):
    invalid = [
        {"id": str(uuid4())},
        {"raw": b"pixels"},
        {"value": float("nan")},
        {"value": float("inf")},
        {"nested": {2: "integer key"}},
        {"nested": ("tuple",)},
        ["array"],
    ]
    with Vault.create(tmp_path / "vault.db", "owner") as vault:
        for record in invalid:
            with pytest.raises(ValueError):
                vault.add(record)
        assert vault.records() == []


@pytest.mark.parametrize("damage", ["inventory", "erase", "inject", "substitute", "rollback"])
def test_rejects_modified_vault(tmp_path, damage):
    path = tmp_path / "vault.db"
    with Vault.create(path, "owner") as vault:
        uid = vault.add({"experience": "before correction"})
        with closing(sqlite3.connect(path)) as connection:
            old = connection.execute("SELECT token, sealed FROM experiences").fetchone()
        vault.replace(uid, {"experience": "corrected"})
        vault.add({"experience": "unrelated"})
    with closing(sqlite3.connect(path)) as db, db:
        rows = db.execute("SELECT token, sealed FROM experiences").fetchall()
        if damage == "inventory":
            db.execute("UPDATE header SET inventory = randomblob(length(inventory))")
        elif damage == "erase":
            db.execute("DELETE FROM experiences WHERE token = ?", (rows[0][0],))
        elif damage == "inject":
            db.execute("INSERT INTO experiences VALUES (?, ?)", old)
        elif damage == "substitute":
            db.execute(
                "UPDATE experiences SET sealed = ? WHERE token = ?",
                (rows[0][1], rows[1][0]),
            )
        else:
            db.execute("DELETE FROM experiences WHERE token = ?", (rows[0][0],))
            db.execute("INSERT INTO experiences VALUES (?, ?)", old)
    with pytest.raises(VaultError):
        Vault.open(path, "owner")


def test_detects_modified_rows_after_unlock(tmp_path):
    path = tmp_path / "vault.db"
    with Vault.create(path, "owner") as vault:
        uid = vault.add({"experience": "record"})
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("UPDATE experiences SET sealed = randomblob(length(sealed))")
        with pytest.raises(VaultError):
            vault.get(uid)
        with pytest.raises(VaultError):
            vault.records()
        with pytest.raises(VaultError):
            vault.forget(uid)
        with pytest.raises(VaultError):
            vault.add({"experience": "later"})


def test_failed_inventory_write_rolls_back(tmp_path, monkeypatch):
    path = tmp_path / "vault.db"
    with Vault.create(path, "owner") as vault:
        uid = vault.add({"caption": "original"})

        def fail(_entries):
            raise RuntimeError("injected write failure")

        monkeypatch.setattr(vault, "_write_inventory", fail)
        with pytest.raises(RuntimeError, match="injected"):
            vault.replace(uid, {"caption": "changed"})
        with pytest.raises(RuntimeError, match="injected"):
            vault.forget(uid)
        with pytest.raises(RuntimeError, match="injected"):
            vault.add({"caption": "additional"})
    with Vault.open(path, "owner") as vault:
        assert vault.records() == [{"id": uid, "caption": "original"}]


def test_workers_keep_each_others_writes(tmp_path):
    path = tmp_path / "concurrent.db"
    with Vault.create(path, "owner"):
        pass
    barrier = Barrier(2, timeout=30)

    def append(worker):
        with Vault.open(path, "owner") as vault:
            barrier.wait()
            return [vault.add({"worker": worker, "index": index}) for index in range(4)]

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = executor.map(append, (0, 1))
    with Vault.open(path, "owner") as vault:
        rows = vault.records()
        assert {row["id"] for row in rows} == set(first + second)
        for worker in (0, 1):
            assert [row["index"] for row in rows if row["worker"] == worker] == list(range(4))


def test_stale_editor_cannot_restore_revoked_permission(tmp_path):
    path = tmp_path / "participation.db"
    with Vault.create(path, "owner") as editor, Vault.open(path, "owner") as second:
        uid = editor.add({"description": "a forest", "uses": ["create"]})
        initial = editor.get(uid)
        second.replace(uid, {"description": "a forest", "uses": []}, expected=initial)
        with pytest.raises(VaultError, match="Reload"):
            editor.replace(uid, {"description": "a stream", "uses": ["create"]}, expected=initial)
        assert editor.get(uid)["uses"] == []


def test_backup_preserves_encrypted_snapshot_and_refuses_overwrites(tmp_path):
    source = tmp_path / "vault.db"
    snapshot = tmp_path / "export.db"
    with Vault.create(source, "owner") as vault:
        uid = vault.add({"scene": "cedar forest"})
        vault.backup(snapshot)
        with pytest.raises(FileExistsError):
            vault.backup(snapshot)
        with pytest.raises(FileExistsError):
            vault.backup(source)
        vault.forget(uid)
        assert vault.records() == []
    assert b"cedar forest" not in snapshot.read_bytes()
    if os.name == "posix":
        assert stat.S_IMODE(snapshot.stat().st_mode) & 0o077 == 0
    with pytest.raises(VaultError):
        Vault.open(snapshot, "wrong")
    with Vault.open(snapshot, "owner") as recovered:
        assert recovered.records() == [{"id": uid, "scene": "cedar forest"}]


def test_segmented_batch_order_durability_and_bounded_updates(tmp_path):
    path = tmp_path / "series.db"
    records = [{"description": f"Exhibit {i}"} for i in range(530)]
    with Vault.create(path, "owner") as vault:
        assert vault.format_version == 2
        ids = vault.add_many(records)
        with closing(sqlite3.connect(path)) as db:
            before = dict(db.execute("SELECT number, sealed FROM segments"))
        assert len(before) == 5
        assert vault.records_with_revision() == (vault.revision(), vault.records())
        earlier = vault.revision()
        vault.add({"description": "late arrival"})
        assert earlier != vault.revision()
        with closing(sqlite3.connect(path)) as db:
            after = dict(db.execute("SELECT number, sealed FROM segments"))
            (root_size,) = db.execute("SELECT length(inventory) FROM header").fetchone()
        assert [i for i in before if before[i] != after[i]] == [4]
        assert root_size < 100
        assert all(len(page) < 6500 for page in after.values())
        vault.replace(ids[128], {"description": "corrected"})
        vault.forget(ids[0])
    with Vault.open(path, "owner") as resumed:
        saved = resumed.records()
        assert [r["id"] for r in saved[:-1]] == ids[1:]
        assert saved[127]["description"] == "corrected"
        assert resumed.revision() == resumed.records_with_revision()[0]


@pytest.mark.parametrize(
    "damage", ["page_removed", "page_reverted", "page_swapped", "root_reverted"]
)
def test_authenticates_inventory_page_identity_and_membership(tmp_path, damage):
    path = tmp_path / "history.db"
    with Vault.create(path, "owner") as vault:
        ids = vault.add_many([{"index": i} for i in range(257)])
        with closing(sqlite3.connect(path)) as db:
            (page,) = db.execute("SELECT sealed FROM segments WHERE number=0").fetchone()
            (root,) = db.execute("SELECT inventory FROM header").fetchone()
        vault.replace(ids[0], {"index": -1})
        with closing(sqlite3.connect(path)) as db, db:
            if damage == "page_removed":
                db.execute("DELETE FROM segments WHERE number=2")
            elif damage == "page_reverted":
                db.execute("UPDATE segments SET sealed=? WHERE number=0", (page,))
            elif damage == "page_swapped":
                db.execute(
                    "UPDATE segments SET sealed=(SELECT sealed FROM segments WHERE number=1) WHERE number=0"
                )
            else:
                db.execute("UPDATE header SET inventory=?", (root,))
        with pytest.raises(VaultError):
            vault.revision()
    with pytest.raises(VaultError):
        Vault.open(path, "owner")


def comparison(*sources):
    return {
        "kind": "comparison",
        "uses": [],
        "references": [{"id": source["id"], "digest": "synthetic"} for source in sources],
    }


def test_concurrent_compare_edit_forget_and_revision(tmp_path):
    path = tmp_path / "preferences.db"
    with Vault.create(path, "owner") as first, Vault.open(path, "owner") as other:
        ids = first.add_many([{"scene": i, "uses": ["create"]} for i in range(3)])
        a, b, c = first.records()
        entry = first.add_checked(comparison(a, b), expected=[a, b])
        surviving = first.add_checked(comparison(b, c), expected=[b, c])
        assert first.revision() == other.revision()
        stable = first.revision()
        other.replace(ids[0], {"scene": 0, "uses": ["create"]}, expected=a)
        assert first.revision() == stable
        other.replace(ids[0], {"scene": 0, "uses": []}, expected=a)
        assert first.revision() != stable
        assert first.get(surviving)["kind"] == "comparison"
        with pytest.raises(KeyError):
            first.get(entry)
        with pytest.raises(VaultError, match="Reload"):
            first.add_checked(comparison(a, b), expected=[a, b])
        with pytest.raises(VaultError, match="expected"):
            first.add_checked(comparison(b, c), expected=[b])
        with pytest.raises(VaultError):
            first.add_checked(
                comparison(b, first.get(surviving)), expected=[b, first.get(surviving)]
            )
        assert other.forget(c["id"])
        with pytest.raises(KeyError):
            first.get(surviving)
        with pytest.raises(VaultError, match="Reload"):
            first.add_checked(comparison(b, c), expected=[b, c])
        assert [r["id"] for r in first.records()] == ids[:2]


def test_batch_rollback_and_cascade_rollback(tmp_path, monkeypatch):
    path = tmp_path / "transaction.db"
    with Vault.create(path, "owner") as vault:
        pre = vault.revision()
        with pytest.raises(ValueError):
            vault.add_many([{"i": i} for i in range(160)] + [{"bad": bytes(3)}])
        assert vault.records_with_revision() == (pre, [])
        source = vault.get(vault.add({"source": "A"}))
        decision = vault.add_checked(comparison(source), expected=[source])
        pre = vault.revision()
        with monkeypatch.context() as mp:

            def fail(_dirty):
                raise RuntimeError("simulated failed commit")

            mp.setattr(vault, "_write_inventory", fail)
            with pytest.raises(RuntimeError):
                vault.forget(source["id"])
        assert vault.revision() == pre
        assert vault.get(decision)["references"] == comparison(source)["references"]


def test_released_legacy_vault_edits_restore_and_migrate(tmp_path):
    import gzip
    from pathlib import Path

    original = tmp_path / "legacy.db"
    fixture = Path(__file__).parent / "fixtures" / "vault-v1.gz"
    original.write_bytes(gzip.decompress(fixture.read_bytes()))
    upgraded = tmp_path / "upgraded.db"
    with Vault.open(original, "v1 sample password") as legacy:
        assert legacy.format_version == 1
        a, b = legacy.records()
        assert a == {
            "id": "b5721404-03e6-45b8-8de2-ee8067e05acd",
            "description": "Synthetic pine forest",
            "uses": ["create"],
        }
        assert b["id"] == "d29314d4-ed09-4105-a075-e654bec15bd7"
        decision = legacy.add_checked(comparison(a, b), expected=[a, b])
        before = legacy.records()
        legacy.migrate(upgraded)
        with pytest.raises(FileExistsError):
            legacy.migrate(upgraded)
        assert legacy.records() == before
    with Vault.open(original, "v1 sample password") as legacy:
        assert legacy.forget(a["id"])
        assert legacy.records() == [b]
    with Vault.open(upgraded, "v1 sample password") as now:
        assert now.format_version == 2
        assert now.records() == before
        assert now.get(decision)["references"] == comparison(a, b)["references"]
        now.replace(a["id"], {"description": "new"})
        assert [r["id"] for r in now.records()] == [a["id"], b["id"]]


def test_type_only_change_is_a_real_conflict(tmp_path):
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        saved = vault.get(vault.add({"flag": True}))
        vault.replace(saved["id"], {"flag": 1})
        with pytest.raises(VaultError, match="Reload"):
            vault.add_checked({"description": "stale result"}, expected=[saved])


def test_replay_fingerprint_survives_edit_backup_and_migration(tmp_path):
    key = bytes(range(32)).hex()
    path = tmp_path / "input.db"
    with Vault.create(path, "owner") as vault:
        uid, created = vault.add_once({"description": "source"}, ingest_key=key)
        assert created
        vault.replace(uid, {"description": "participant correction", "uses": []})
        revision = vault.revision()
        assert vault.add_once({"description": "source"}, ingest_key=key) == (uid, False)
        assert vault.revision() == revision
        assert "ingest_key" not in vault.get(uid)
        vault.backup(tmp_path / "copy.db")
        vault.migrate(tmp_path / "compact.db")
    for file in (path, tmp_path / "copy.db", tmp_path / "compact.db"):
        assert bytes.fromhex(key) not in file.read_bytes()
        assert key.encode() not in file.read_bytes()
        with Vault.open(file, "owner") as resumed:
            assert resumed.add_once({"description": "source"}, ingest_key=key) == (uid, False)
            assert resumed.get(uid)["description"] == "participant correction"
            assert resumed.forget(uid)
            fresh, created = resumed.add_once({"description": "source"}, ingest_key=key)
            assert created and fresh != uid


def test_replay_race_has_one_winner(tmp_path):
    path = tmp_path / "shared.db"
    with Vault.create(path, "owner"):
        pass
    barrier = Barrier(2, timeout=30)

    def replay(_):
        with Vault.open(path, "owner") as vault:
            barrier.wait()
            return vault.add_once({"description": "stream"}, ingest_key="a" * 64)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(replay, range(2)))
    assert len({uid for uid, _ in results}) == 1
    assert sorted(new for _, new in results) == [False, True]


def test_replay_rejects_bad_key_and_legacy_format(tmp_path):
    import gzip
    from pathlib import Path

    path = tmp_path / "legacy.db"
    path.write_bytes(
        gzip.decompress((Path(__file__).parent / "fixtures/vault-v1.gz").read_bytes())
    )
    with Vault.open(path, "v1 sample password") as legacy:
        for key in ("a" * 63, "X" * 64, "AB" * 32, None):
            with pytest.raises(ValueError, match="hexadecimal"):
                legacy.add_once({"description": "test"}, ingest_key=key)
        with pytest.raises(VaultError, match="Migrate"):
            legacy.add_once({"description": "test"}, ingest_key="af" * 32)
        assert len(legacy.records()) == 2


def test_export_guard_reserves_the_selected_current_snapshot(tmp_path):
    path = tmp_path / "export.db"
    with Vault.create(path, "owner") as vault:
        uid = vault.add({"description": "I saw a stream", "uses": ["create"]})
        selected, _ = vault.records_with_revision()
        with vault.guard_revision(selected):
            with closing(sqlite3.connect(path, timeout=0)) as other:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    other.execute("BEGIN IMMEDIATE")
        assert vault.revision() == selected
        vault.forget(uid)
        with pytest.raises(VaultError, match="before exporting"), vault.guard_revision(selected):
            pytest.fail("A stale export must never be published.")


def test_context_revision_rejects_withdraw_then_restore(tmp_path):
    with Vault.create(tmp_path / "snapshot.db", "owner") as vault:
        body = {"uses": ["create"], "description": "Forest"}
        observed = vault.get(vault.add(body))
        token = vault.revision()
        vault.replace(observed["id"], {**body, "uses": []})
        vault.replace(observed["id"], body)
        assert vault.get(observed["id"]) == observed
        with pytest.raises(VaultError, match="Reload"):
            vault.add_checked(comparison(observed), expected=[observed], expected_revision=token)
