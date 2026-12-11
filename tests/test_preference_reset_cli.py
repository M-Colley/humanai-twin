import io
import json

import pytest

from aitwin.capture import observation
from aitwin.cli import main
from aitwin.history import select_history, timeline, withdrawal_scope
from aitwin.model import PersonalModel
from aitwin.vault import Vault, VaultError


def test_cli_reset_confirms_scope_and_revision_before_writing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "owner.vault"
    other = tmp_path / "copy.vault"
    scope = ("reset-preferences", "--context", "  Forest   Prints  ", "--purpose", "create")

    def command(*args, vault_path=path):
        monkeypatch.setattr("sys.stdin", io.StringIO("owner\n"))
        status = main(["--vault", str(vault_path), "--password-stdin", *args])
        output = capsys.readouterr()
        return status, json.loads(output.out) if status == 0 else output.err

    row = observation("Forest stream", uses=["recall", "create"], reaction="positive")
    with Vault.create(path, "owner") as vault:
        identifier = vault.add(row)
        vault.backup(other)
        revision = vault.revision()
    status, preview = command(*scope)
    assert status == 0 and preview == {
        "status": "preview",
        "context": "forest prints",
        "purpose": "create",
        "revision": revision,
        "stored_comparisons_in_current_period": 0,
        "previous_reset_id": None,
        "confirmation": preview["confirmation"],
    }
    token = preview["confirmation"]
    assert command(*scope, "--confirm", token, vault_path=other)[0] == 1
    assert command(*scope[:-1], "recall", "--confirm", token)[0] == 1
    with Vault.open(path, "owner") as vault:
        assert vault.records() == [{**row, "id": identifier}]
        unrelated = vault.add(observation("Audio recording at the bridge"))
    status, error = command(*scope, "--confirm", token)
    assert status == 1 and "preview changed" in error
    status, fresh = command(*scope)
    assert status == 0 and fresh["confirmation"] != token
    status, applied = command(*scope, "--confirm", fresh["confirmation"])
    assert status == 0 and applied["status"] == "applied"
    uid = applied["id"]
    assert command(*scope, "--confirm", fresh["confirmation"])[0] == 1
    assert command(*scope)[1]["previous_reset_id"] == uid
    assert command("edit", uid, "--use", "recall")[0] == 1
    with Vault.open(path, "owner") as vault:
        assert [record["id"] for record in vault.records()] == [identifier, unrelated, uid]
        assert vault.get(identifier) == {**row, "id": identifier}
        assert vault.get(uid)["uses"] == []
    assert command("forget", uid) == (0, {"forgotten": uid})
    assert command(*scope)[1]["previous_reset_id"] is None


def test_feedback_events_stay_out_of_capture_history_and_source_references(tmp_path):
    event = {
        **observation("Forest stream", uses=["recall", "create"]),
        "kind": "comparison",
        "event": "preference_reset",
        "context": "walk",
        "purpose": "recall",
    }
    with Vault.create(tmp_path / "owner.vault", "owner") as vault:
        marker = vault.add(event)
        rows = vault.records()
        assert select_history(rows) == [] and timeline(rows) == []
        assert PersonalModel(rows).recall("forest") == []
        assert withdrawal_scope(
            rows, since="2000-01-01T00:00:00Z", before="2100-01-01T00:00:00Z"
        ) == ([], [])
        revision = vault.revision()
        with pytest.raises(VaultError, match="Withdraw observations only"):
            vault.withdraw([marker], revision=revision)
        with pytest.raises(VaultError, match="Forget this reset"):
            vault.replace(marker, observation("Different record"))
        with pytest.raises(VaultError, match="current source observation"):
            vault.add({"kind": "comparison", "references": [{"id": marker}]})
        with pytest.raises(ValueError, match="cannot reference observations"):
            vault.add({**event, "references": [{"id": marker}]})
        assert vault.revision() == revision and vault.records() == rows
