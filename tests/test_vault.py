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


@pytest.mark.parametrize("use", [None, "create", "recall"])
def test_withdraw_cascades_once_and_preserves_unaffected_records_and_replay(tmp_path, use):
    path = tmp_path / "withdraw.db"
    body = {"description": "Bridge", "uses": ["recall", "create"], "features": {"slot": 1}}
    key, stream = "ab" * 32, "cd" * 32
    other_use = "recall" if use == "create" else "create"
    with Vault.create(path, "owner") as vault:
        first, created = vault.add_once(body, ingest_key=key, source_span=(stream, 1, 6))
        assert created
        second, third, fourth = vault.add_many([body, {"uses": [other_use]}, body])
        a, b, c, d = vault.records()
        shared = vault.add({**comparison(a, b), "purpose": "recall"})
        dependent = vault.add({**comparison(b, c), "purpose": "create"})
        keep = vault.add({**comparison(c, d), "purpose": other_use})
        unrelated = [c, d, vault.get(keep)]
        previous = vault.revision()
        targets = [second, first.upper(), second, first]
        if use:
            targets.append(third)  # Already lacks the selected grant.
        assert vault.withdraw(targets, revision=previous, use=use) == {
            "changed_ids": sorted([first, second]),
            "removed_comparison_ids": sorted([dependent, shared]),
        }
        after = vault.revision()
        assert after != previous
        expected = []
        if use:
            expected = [{**record, "uses": [other_use]} for record in (a, b)]
            assert vault.withdraw(targets, revision=after, use=use) == {
                "changed_ids": [],
                "removed_comparison_ids": [],
            }
        assert vault.withdraw([], revision=after) == {
            "changed_ids": [],
            "removed_comparison_ids": [],
        }
        assert vault.records_with_revision() == (after, expected + unrelated)
    with Vault.open(path, "owner") as reopened:
        assert reopened.records_with_revision() == (after, expected + unrelated)
        source, created = reopened.add_once(body, ingest_key=key, source_span=(stream, 1, 6))
        assert created == (use is None)
        if use:
            assert source == first and reopened.get(first)["uses"] == [other_use]
            assert reopened.add_once(body, ingest_key="12" * 32, source_span=(stream, 2, 4)) == (
                first,
                False,
            )
            assert reopened.revision() == after
        else:
            assert source != first


@pytest.mark.parametrize("use", [None, "create"])
def test_withdraw_rejects_invalid_batch_and_rolls_back_inventory_failure(
    tmp_path, monkeypatch, use
):
    path = tmp_path / "rollback.db"
    with Vault.create(path, "owner") as vault:
        ids = vault.add_many([{"uses": ["create"]}, {"uses": ["create"]}])
        decision = vault.add(comparison(*vault.records()))
        unlinked_decision = vault.add({"kind": "comparison", "uses": []})
        before, rows = vault.records_with_revision()
        for bad in (decision, unlinked_decision):
            with pytest.raises(VaultError, match="comparison"):
                vault.withdraw([*ids, bad], use=use, revision=before)
            assert vault.records_with_revision() == (before, rows)
        with pytest.raises(KeyError):
            vault.withdraw(
                [*ids, "ffffffff-ffff-ffff-ffff-ffffffffffff"], use=use, revision=before
            )
        with pytest.raises(ValueError):
            vault.withdraw(ids, use="unknown", revision=before)
        with pytest.raises(KeyError):
            vault.withdraw([*ids, "invalid"], use=use, revision=before)
        assert vault.records_with_revision() == (before, rows)
        write = vault._write_inventory

        def fail_after_reseal(dirty):
            write(dirty)
            raise RuntimeError("simulated failure after header update")

        monkeypatch.setattr(vault, "_write_inventory", fail_after_reseal)
        with pytest.raises(RuntimeError, match="simulated"):
            vault.withdraw(ids, use=use, revision=before)
        assert vault.records_with_revision() == (before, rows)
    with Vault.open(path, "owner") as reopened:
        assert reopened.records_with_revision() == (before, rows)


def test_concurrent_withdraw_requires_the_reviewed_revision(tmp_path):
    path = tmp_path / "concurrent.db"
    with Vault.create(path, "owner") as vault:
        ids = vault.add_many([{"uses": ["create", "recall"]} for _ in range(3)])
        a, b, c = vault.records()
        decisions = [vault.add(comparison(source, c)) for source in (a, b)]
        revision = vault.revision()
    ready = Barrier(2)

    def apply(index):
        with Vault.open(path, "owner") as vault:
            assert vault.revision() == revision
            ready.wait(timeout=10)
            try:
                return vault.withdraw([ids[index]], revision=revision, use="create")
            except VaultError as exc:
                assert "changed" in str(exc)
                return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(apply, [0, 1]))
    assert results.count(None) == 1
    loser = results.index(None)
    winner = 1 - loser
    assert results[winner] == {
        "changed_ids": [ids[winner]],
        "removed_comparison_ids": [decisions[winner]],
    }
    with Vault.open(path, "owner") as vault:
        assert vault.get(ids[winner])["uses"] == ["recall"]
        assert vault.get(ids[loser])["uses"] == ["create", "recall"]
        assert vault.get(decisions[loser])["kind"] == "comparison"
        assert vault.get(ids[2]) == c
        with pytest.raises(KeyError):
            vault.get(decisions[winner])
        with pytest.raises(VaultError, match="changed"):
            vault.withdraw([], revision=revision)


def test_withdraw_on_released_flat_vault(tmp_path):
    import gzip
    from pathlib import Path

    path = tmp_path / "legacy.db"
    path.write_bytes(
        gzip.decompress((Path(__file__).parent / "fixtures/vault-v1.gz").read_bytes())
    )
    with Vault.open(path, "v1 sample password") as legacy:
        baseline = legacy.records()
        ids = legacy.add_many([{"uses": ["recall", "create"]} for _ in range(2)])
        decision = legacy.add(comparison(*(legacy.get(uid) for uid in ids)))
        assert legacy.withdraw(ids, revision=legacy.revision(), use="recall") == {
            "changed_ids": sorted(ids),
            "removed_comparison_ids": [decision],
        }
    with Vault.open(path, "v1 sample password") as legacy:
        assert legacy.format_version == 1
        assert [legacy.get(uid)["uses"] for uid in ids] == [["create"], ["create"]]
        assert legacy.withdraw(ids, revision=legacy.revision())["changed_ids"] == sorted(ids)
        assert legacy.records() == baseline


@pytest.mark.parametrize("same_password", [False, True])
def test_rekey_retains_records_links_and_replay_with_independent_ciphertext(
    tmp_path, same_password
):
    source, destination = tmp_path / "original.db", tmp_path / "rotated.db"
    old = "original private test password"
    new = old if same_password else b"replacement test password"
    body = {"description": "private study sentinel", "uses": ["create", "recall"]}
    stream, key = "a1" * 32, "b2" * 32
    with Vault.create(source, old) as vault:
        first, _ = vault.add_once(body, ingest_key=key, source_span=(stream, 2, 5))
        second = vault.add({**body, "uses": ["recall"]})
        vault.replace(first, {**body, "description": "private corrected sentinel"})
        a, b = vault.records()
        decision = vault.add_checked(comparison(a, b), expected=[a, b])
        original = vault.records_with_revision()
        vault.rekey(destination, new)
        assert vault.records_with_revision() == original

    def sealed_rows(path):
        with closing(sqlite3.connect(path)) as db:
            header = db.execute("SELECT salt, inventory FROM header").fetchone()
            records = set(db.execute("SELECT token, sealed FROM experiences"))
            pages = set(db.execute("SELECT sealed FROM segments"))
        return header, records, pages

    (salt, header), rows, pages = sealed_rows(source)
    (other_salt, other_header), new_rows, new_pages = sealed_rows(destination)
    assert salt != other_salt and header != other_header
    assert len(rows) == len(new_rows) == 3 and rows.isdisjoint(new_rows)
    assert pages and new_pages and pages.isdisjoint(new_pages)
    contents = destination.read_bytes()
    for secret in (old, "replacement test password", "private corrected sentinel", first, second):
        assert secret.encode() not in contents
    if not same_password:
        with pytest.raises(VaultError, match="authentication"):
            Vault.open(destination, old)
        with pytest.raises(VaultError, match="authentication"):
            Vault.open(source, new)
    with Vault.open(destination, new) as copy:
        revision, records = copy.records_with_revision()
        assert copy.format_version == 2 and records == original[1] and revision != original[0]
        assert copy.add_once(body, ingest_key=key, source_span=(stream, 2, 5)) == (first, False)
        assert copy.add_once(body, ingest_key="ab" * 32, source_span=(stream, 3, 4)) == (
            first,
            False,
        )
        assert copy.revision() == revision
        assert copy.withdraw([first], revision=revision, use="create") == {
            "changed_ids": [first],
            "removed_comparison_ids": [decision],
        }
        assert copy.get(second) == b
    with Vault.open(source, old) as vault:
        assert vault.records_with_revision() == original


def test_rekey_reads_a_single_snapshot_as_external_writer_changes_source(tmp_path, monkeypatch):
    source, destination = tmp_path / "source.db", tmp_path / "updated-key.db"
    with Vault.create(source, "owner") as vault:
        first, second = vault.add_many([{"uses": ["recall"]}, {"uses": ["create"]}])
    # WAL permits another connection to commit during the source read transaction.
    with closing(sqlite3.connect(source)) as db:
        assert db.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    with Vault.open(source, "owner") as vault, Vault.open(source, "owner") as other:
        revision, rows = vault.records_with_revision()
        unseal = vault._unseal
        accessed = []

        def interleave(sealed, label):
            if label.startswith(b"record/"):
                if not accessed:
                    other.replace(second, {"uses": []})
                accessed.append(label)
            return unseal(sealed, label)

        monkeypatch.setattr(vault, "_unseal", interleave)
        vault.rekey(destination, "changed")
        assert len(accessed) == 2
        assert vault.revision() != revision and vault.get(second)["uses"] == []
    with Vault.open(destination, "changed") as vault:
        assert vault.records() == rows
        assert [r["id"] for r in rows] == [first, second]


@pytest.mark.parametrize("operation", ["rekey", "migrate"])
def test_compact_copy_verifies_each_aead_envelope_and_cleans_up(tmp_path, monkeypatch, operation):
    source, destination = tmp_path / "source.db", tmp_path / "copy.db"
    with Vault.create(source, "owner") as vault:
        vault.add({"keep": True})
        seal = vault._seal

        def damaged_record(data, label):
            sealed = seal(data, label)
            if label.startswith(b"record/"):
                return sealed[:-1] + bytes([sealed[-1] ^ 1])
            return sealed

        # Simulate damaged encoder output with a matching inventory digest.
        with monkeypatch.context() as patch:
            patch.setattr(vault, "_seal", damaged_record)
            vault.add({"broken": True})
        revision = vault.revision()
    with Vault.open(source, "owner") as vault:
        assert vault.revision() == revision
        with pytest.raises(VaultError, match="authentication"):
            if operation == "rekey":
                vault.rekey(destination, "changed")
            else:
                vault.migrate(destination)
    assert set(tmp_path.iterdir()) == {source}


def test_rekey_refuses_occupied_paths_and_cleans_up_interruption(tmp_path, monkeypatch):
    source, destination = tmp_path / "source.db", tmp_path / "copy.db"
    occupied = tmp_path / "existing.db"
    occupied.write_bytes(b"existing study artifact")
    with Vault.create(source, "owner") as vault:
        vault.add_many([{"scene": 1}, {"scene": 2}])
        original = vault.records_with_revision()
        for path in (source, occupied):
            with pytest.raises(FileExistsError):
                vault.rekey(path, "updated")
        with pytest.raises(ValueError, match="nonempty"):
            vault.rekey(destination, b"")
        unseal = vault._unseal
        reads = []

        def interrupt(sealed, label):
            if label.startswith(b"record/"):
                reads.append(label)
                if len(reads) == 2:
                    raise KeyboardInterrupt
            return unseal(sealed, label)

        with monkeypatch.context() as patch:
            patch.setattr(vault, "_unseal", interrupt)
            with pytest.raises(KeyboardInterrupt):
                vault.rekey(destination, "updated")
        assert len(reads) == 2 and vault.records_with_revision() == original
        assert occupied.read_bytes() == b"existing study artifact"
        assert set(tmp_path.iterdir()) == {source, occupied}
        vault.rekey(destination, "updated")
    with Vault.open(destination, "updated") as vault:
        assert vault.records() == original[1]


def test_rekey_released_flat_vault_and_empty_vault(tmp_path):
    import gzip
    from pathlib import Path

    source = tmp_path / "v1.db"
    source.write_bytes(
        gzip.decompress((Path(__file__).parent / "fixtures/vault-v1.gz").read_bytes())
    )
    with Vault.open(source, "v1 sample password") as old:
        a, b = old.records()
        decision = old.add_checked(comparison(a, b), expected=[a, b])
        before = old.records_with_revision()
        old.rekey(tmp_path / "converted.db", "new owner key")
        assert old.records_with_revision() == before and old.format_version == 1
    with Vault.open(tmp_path / "converted.db", "new owner key") as copy:
        assert copy.format_version == 2 and copy.records() == before[1]
        assert copy.withdraw([a["id"]], revision=copy.revision())["removed_comparison_ids"] == [
            decision
        ]
    with Vault.create(tmp_path / "empty.db", "first") as empty:
        empty.rekey(tmp_path / "empty-copy.db", "second")
    with Vault.open(tmp_path / "empty-copy.db", "second") as copy:
        assert copy.records() == [] and copy.add({"description": "fresh"})
