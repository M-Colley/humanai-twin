import gzip
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from uuid import UUID

import pytest

from aitwin.vault import RecordsPage, Vault, VaultError


def test_pages_preserve_newest_first_insertion_order_across_sparse_inventory(tmp_path):
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        rows = [{"index": index} for index in reversed(range(389))]
        identifiers = vault.add_many(rows)
        # Remove an entire inventory page and two records outside it.
        removed = [identifiers[0], *identifiers[128:256], identifiers[-2]]
        vault.withdraw(removed, revision=vault.revision())
        expected = [
            {**row, "id": identifier}
            for identifier, row in reversed(list(zip(identifiers, rows, strict=True)))
            if identifier not in removed
        ]
        kept_id = expected[-1]["id"]
        for offset in (0, 3, 80, 126, len(expected) - 1):
            page = vault.records_page(offset, limit=23, include_id=kept_id)
            assert page == RecordsPage(
                vault.revision(), len(expected), offset, expected[offset : offset + 23], True
            )
        clamped = (len(expected) - 1) // 23 * 23
        assert vault.records_page(500, limit=23, include_id=removed[0]) == RecordsPage(
            vault.revision(), len(expected), clamped, expected[clamped:], False
        )


def test_segmented_page_decrypts_only_visible_records(tmp_path, monkeypatch):
    path = tmp_path / "owner.db"
    with Vault.create(path, "owner") as vault:
        identifiers = vault.add_many({"index": index} for index in range(385))
    with Vault.open(path, "owner") as vault, Vault.open(path, "owner") as writer:
        # An external commit forces the next call to reauthenticate the inventory.
        writer.replace(identifiers[0], {"index": "corrected off-page"})
        unseal = vault._unseal
        decryptions = []

        def count_record(sealed, label):
            if label.startswith(b"record/"):
                decryptions.append(label)
            return unseal(sealed, label)

        monkeypatch.setattr(vault, "_unseal", count_record)
        page = vault.records_page(125, limit=20, include_id=identifiers[0])
        assert [row["id"] for row in page.rows] == list(reversed(identifiers))[125:145]
        assert page.revision == writer.revision()
        assert page.included_exists
        assert len(decryptions) == len(page.rows) == 20


def test_paged_reads_reject_corruption_outside_the_visible_window(tmp_path):
    path = tmp_path / "owner.db"
    with Vault.create(path, "owner") as vault:
        oldest = vault.add({"description": "outside the displayed page"})
        with closing(sqlite3.connect(path)) as db:
            token = db.execute("SELECT token FROM experiences").fetchone()[0]
        newest = vault.add({"description": "in the displayed page"})
        page = vault.records_page(limit=1, include_id=oldest)
        assert page.rows[0]["id"] == newest and page.included_exists
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("DELETE FROM experiences WHERE token = ?", (token,))
        with pytest.raises(VaultError, match="missing an authenticated record"):
            vault.records_page(limit=1)


def test_legacy_and_empty_vaults_can_page(tmp_path):
    path = tmp_path / "legacy.db"
    path.write_bytes(
        gzip.decompress((Path(__file__).parent / "fixtures/vault-v1.gz").read_bytes())
    )
    with Vault.open(path, "v1 sample password") as vault:
        revision, records = vault.records_with_revision()
        assert vault.format_version == 1 and len(records) == 2
        first, second = records
        assert vault.records_page(limit=1, include_id=first["id"]) == RecordsPage(
            revision, 2, 0, [second], True
        )
        assert vault.records_page(9, limit=1) == RecordsPage(revision, 2, 1, [first], False)
        vault.withdraw([first["id"], second["id"]], revision=revision)
        assert vault.records_page(99, include_id=first["id"]) == RecordsPage(
            vault.revision(), 0, 0, [], False
        )


@pytest.mark.parametrize("invalid", [-1, 0.5, True])
def test_page_rejects_invalid_offset_and_limit(tmp_path, invalid):
    with Vault.create(tmp_path / "owner.db", "owner") as vault:
        with pytest.raises(ValueError, match="offset"):
            vault.records_page(invalid)
        with pytest.raises(ValueError, match="page size"):
            vault.records_page(limit=invalid)
        with pytest.raises(ValueError, match="page size"):
            vault.records_page(limit=0)


def test_forget_rejects_a_stale_page_without_removing_comparisons(tmp_path):
    path = tmp_path / "owner.db"
    with Vault.create(path, "owner") as reader, Vault.open(path, "owner") as writer:
        uid = reader.add({"description": "forest stream"})
        comparison = reader.add({"kind": "comparison", "references": [{"id": uid}]})
        reviewed = reader.records_page(limit=1)
        assert reviewed.rows[0]["id"] == comparison

        writer.add({"description": "another memory"})
        with pytest.raises(VaultError, match="Review the current record before forgetting"):
            reader.forget(comparison, expected_revision=reviewed.revision)

        current = reader.records_page(limit=1, include_id=comparison)
        assert current.included_exists
        assert reader.forget(comparison, expected_revision=current.revision)
        assert not reader.records_page(limit=1, include_id=comparison).included_exists
        assert reader.get(uid)["description"] == "forest stream"


def test_bulk_read_preserves_insertion_order_at_the_current_revision(tmp_path):
    path = tmp_path / "owner.db"
    with Vault.create(path, "owner") as reader, Vault.open(path, "owner") as writer:
        entries = [{"index": index, "uses": ["recall", "create"]} for index in range(300)]
        identifiers = reader.add_many(entries)
        old, rows = reader.records_with_revision()
        assert rows == [
            {**entry, "id": identifier}
            for entry, identifier in zip(entries, identifiers, strict=True)
        ]

        first, last = identifiers[0], identifiers[-1]
        revised = {"index": "corrected", "uses": ["recall", "create"]}
        appended = {"index": "appended", "uses": ["recall"]}
        writer.replace(first, revised)
        writer.withdraw([last], use="create", revision=writer.revision())
        assert writer.forget(identifiers[128])
        newest = writer.add(appended)

        rows[0] = {**revised, "id": first}
        rows[-1]["uses"] = ["recall"]
        rows.pop(128)
        rows.append({**appended, "id": newest})
        revision, actual = reader.records_with_revision()
        assert revision == writer.revision() != old
        assert actual == rows


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("missing", "missing an authenticated record"),
        ("unbound", "record failed inventory verification"),
        ("changed", "record failed inventory verification"),
        ("duplicate", "Duplicate encrypted row"),
        ("wrong_id", "data failed authentication"),
    ],
)
def test_bulk_read_rechecks_record_bindings_after_cached_verification(tmp_path, damage, message):
    path = tmp_path / "owner.db"
    with Vault.create(path, "owner") as vault:
        first, other = vault.add_many([{"index": 1}, {"index": 2}])
        assert len(vault.records()) == 2
        first_uid, other_uid = UUID(first).bytes, UUID(other).bytes
        bindings = vault._catalog.pages[0]
        first_token, other_token = bindings[first_uid], bindings[other_uid]

        # Mutate on the same connection to exercise the bulk read's own checks.
        if damage == "missing":
            vault._db.execute("DELETE FROM experiences WHERE token = ?", (first_token,))
        elif damage == "unbound":
            vault._insert(first_uid, b"{}")
        elif damage == "changed":
            vault._db.execute(
                "UPDATE experiences SET sealed = ? WHERE token = ?",
                (vault._sealed_row(other_token), first_token),
            )
        elif damage == "duplicate":
            bindings[first_uid] = other_token
        else:
            # Both ciphertext digests match the authenticated inventory. The first
            # record must still fail because the seal belongs to a different UUID.
            sealed = vault._seal(b"{}", b"record/" + other_uid)
            token = sha256(sealed).digest()
            with vault._transaction(write=True):
                vault._db.execute(
                    "UPDATE experiences SET token = ?, sealed = ? WHERE token = ?",
                    (token, sealed, first_token),
                )
                bindings[first_uid] = token
                vault._write_inventory({0})

        with pytest.raises(VaultError, match=message):
            vault.records_with_revision()
