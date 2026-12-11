import sqlite3
from contextlib import closing
from uuid import uuid4

import pytest

from aitwin.vault import ReplayBlockedError, Vault, VaultError

SOURCE = "31" * 32
OTHER_SOURCE = "72" * 32
KEY = "b8" * 32
BODY = {"description": "private recording sentinel", "uses": ["recall", "create"]}


def test_blocked_withdrawal_erases_rows_and_refuses_exact_or_partial_replay(tmp_path):
    path = tmp_path / "owner.db"
    with Vault.create(path, "owner") as vault:
        first, _ = vault.add_once(BODY, ingest_key=KEY, source_span=(SOURCE, 3, 9))
        unbound = vault.add({"description": "unbound note"})
        unrelated = vault.add({"description": "independent source"})
        comparison = vault.add(
            {"kind": "comparison", "references": [{"id": first}, {"id": unrelated}]}
        )
        prior = vault.revision()
        assert vault.withdraw([first, unbound], revision=prior, block_replay=True) == {
            "changed_ids": sorted([first, unbound]),
            "removed_comparison_ids": [comparison],
            "blocked_replay_ids": [first],
            "unprotected_replay_ids": [unbound],
        }
        revision = vault.revision()
        assert revision != prior
        assert vault.records() == [vault.get(unrelated)]
        assert vault.records_page().total == 1
    with Vault.open(path, "owner") as vault:
        assert vault.format_version == 2
        assert vault.replay_blocks_with_revision() == (
            revision,
            [{"id": first, "source": SOURCE, "start": 3, "end": 9}],
        )
        assert vault.replay_block_ranges(SOURCE) == ((3, 9),)
        assert vault.replay_block_ranges(OTHER_SOURCE) == ()
        for args, cuts in [
            ({"ingest_key": KEY}, ()),
            ({"ingest_key": "cd" * 32, "source_span": (SOURCE, 5, 7)}, ()),
            ({"ingest_key": "cd" * 32, "source_span": (SOURCE, 1, 11)}, (3, 10)),
            ({"ingest_key": "cd" * 32, "source_span": (SOURCE, 9, 10)}, (10,)),
        ]:
            with pytest.raises(ReplayBlockedError) as exc:
                vault.add_once(BODY, **args)
            assert (exc.value.overlaps, exc.value.cuts) == (((3, 9),), cuts)
            assert vault.revision() == revision
        assert not vault.forget(first)
        assert vault.add_once(BODY, ingest_key="4f" * 32, source_span=(SOURCE, 10, 15))[1]
        assert vault.add_once(BODY, ingest_key="5f" * 32, source_span=(OTHER_SOURCE, 3, 9))[1]
        before_lift = vault.revision()
        with pytest.raises(VaultError, match="Preview the replay block again"):
            vault.lift_replay_block(first, revision=revision)
        assert not vault.lift_replay_block(str(uuid4()), revision=before_lift)
        assert vault.revision() == before_lift
        assert vault.lift_replay_block(first, revision=before_lift)
        assert vault.replay_blocks_with_revision()[1] == []
        fresh, created = vault.add_once(BODY, ingest_key=KEY, source_span=(SOURCE, 3, 9))
        assert created and fresh != first


def test_block_policy_respects_snapshots_transactions_and_unrelated_recordings(
    tmp_path, monkeypatch
):
    path = tmp_path / "owner.db"
    with Vault.create(path, "owner") as vault, Vault.open(path, "owner") as other:
        first, _ = vault.add_once(BODY, ingest_key=KEY, source_span=(SOURCE, 0, 4))
        second, _ = vault.add_once(BODY, ingest_key="b1" * 32, source_span=(SOURCE, 5, 12))
        before = vault.revision()
        assert other.replay_block_ranges(SOURCE) == ()
        with pytest.raises(ValueError, match="only when forgetting"):
            vault.withdraw([first], revision=before, use="recall", block_replay=True)
        with pytest.raises(KeyError):
            vault.withdraw(
                [first, "ffffffff-ffff-ffff-ffff-ffffffffffff"],
                revision=before,
                block_replay=True,
            )
        assert vault.revision() == before
        assert vault.get(first)["description"] == BODY["description"]
        assert vault.replay_block_ranges(SOURCE) == ()

        write = vault._write_inventory

        def fail_after_reseal(dirty):
            write(dirty)
            raise RuntimeError("simulated failure after header update")

        with monkeypatch.context() as patch:
            patch.setattr(vault, "_write_inventory", fail_after_reseal)
            with pytest.raises(RuntimeError, match="simulated failure"):
                vault.withdraw([first], revision=before, block_replay=True)
        assert other.revision() == before
        assert other.get(first)["description"] == BODY["description"]
        assert other.replay_block_ranges(SOURCE) == ()

        vault.withdraw([first, second], revision=before, block_replay=True)
        with pytest.raises(VaultError, match="Replay blocks for this recording changed"):
            with other.guard_replay_blocks(SOURCE, ()):
                pytest.fail("a stale private print should never run")
        with other.guard_replay_blocks(OTHER_SOURCE, ()):
            pass
        assert other.replay_block_ranges(SOURCE) == ((0, 4), (5, 12))
        with pytest.raises(ReplayBlockedError):
            other.add_once(BODY, ingest_key="cc" * 32, source_span=(SOURCE, 2, 8))
        active = vault.revision()
        assert vault.lift_replay_block(first, revision=active)
        assert other.replay_block_ranges(SOURCE) == ((5, 12),)
        assert other.add_once(BODY, ingest_key=KEY, source_span=(SOURCE, 0, 4))[1]


def test_replay_blocks_are_authenticated_and_copied_across_vault_transfers(tmp_path):
    path = tmp_path / "owner.db"
    copies = {
        "backup": tmp_path / "backup.db",
        "migrate": tmp_path / "compact.db",
        "rekey": tmp_path / "rotated.db",
    }

    def encrypted_block(path):
        with closing(sqlite3.connect(path)) as db:
            return db.execute("SELECT sealed FROM segments WHERE number=-1").fetchone()[0]

    with Vault.create(path, "owner") as vault:
        first, _ = vault.add_once(BODY, ingest_key=KEY, source_span=(SOURCE, 3, 9))
        vault.withdraw([first], revision=vault.revision(), block_replay=True)
        sealed = encrypted_block(path)
        vault.add({"description": "unrelated change"})
        assert encrypted_block(path) == sealed
        vault.backup(copies["backup"])
        vault.migrate(copies["migrate"])
        vault.rekey(copies["rekey"], "new owner")
    assert encrypted_block(copies["backup"]) == sealed
    assert encrypted_block(copies["rekey"]) != sealed
    for action, copy in copies.items():
        raw = copy.read_bytes()
        assert bytes.fromhex(KEY) not in raw and bytes.fromhex(SOURCE) not in raw
        with Vault.open(copy, "new owner" if action == "rekey" else "owner") as vault:
            assert vault.replay_block_ranges(SOURCE) == ((3, 9),)
            assert vault.replay_blocks_with_revision()[1][0]["id"] == first
            with pytest.raises(ReplayBlockedError):
                vault.add_once(BODY, ingest_key=KEY)
    with closing(sqlite3.connect(copies["backup"])) as db, db:
        db.execute("DELETE FROM segments WHERE number = -1")
    with pytest.raises(VaultError, match="replay block inventory"):
        Vault.open(copies["backup"], "owner")
    with closing(sqlite3.connect(copies["migrate"])) as db, db:
        db.execute("UPDATE segments SET sealed = X'00' WHERE number = -1")
    with pytest.raises(VaultError, match="Replay block inventory failed authentication"):
        Vault.open(copies["migrate"], "owner")
