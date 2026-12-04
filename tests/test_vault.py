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
