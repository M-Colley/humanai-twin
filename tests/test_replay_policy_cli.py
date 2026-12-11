import hashlib
import json

import pytest

from aitwin import cli
from aitwin.capture import observation
from aitwin.journey import review_manifest
from aitwin.vault import Vault, VaultError

PASSWORD = "synthetic replay policy test"
STREAM = "controlled walk"
PRIVATE = "withdrawn synthetic conversation"


def _manifest(path, *, missing=False):
    middle = {"image": "unavailable.png"} if missing else {"note": PRIVATE}
    rows = [
        {"at": "2026-01-07T12:00:00Z", "note": "Earlier birch"},
        {"at": "2026-01-07T12:01:00Z", **middle},
        {"at": "2026-01-07T12:02:00Z", "note": "Later birch"},
    ]
    path.write_text("\n\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _answers(monkeypatch, *values):
    values = iter(values)

    def next_answer(_):
        value = next(values)
        return value() if callable(value) else value

    monkeypatch.setattr("builtins.input", next_answer)


def test_owner_can_block_consumption_and_explicitly_lift_after_review(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "owner.vault"
    manifest = tmp_path / "walk.jsonl"
    _manifest(manifest)
    with Vault.create(path, PASSWORD) as vault:
        _answers(monkeypatch, "n", "s", "n")
        first = review_manifest(vault, manifest, STREAM, uses=["recall", "create"])
        (retired,) = first["saved_ids"]
        no_replay = vault.add(
            observation("Untracked room note", occurred_at="2026-01-07T12:01:00Z")
        )
    capsys.readouterr()
    monkeypatch.setattr(cli.getpass, "getpass", lambda _: PASSWORD)
    options = ["--vault", str(path)]

    def owner(*args):
        assert cli.main([*options, *args]) == 0
        return json.loads(capsys.readouterr().out)

    interval = ["--since", "2026-01-07T12:01:00Z", "--before", "2026-01-07T12:01:01Z"]
    ordinary = owner("withdraw", *interval, "--forget")
    action = ["withdraw", *interval, "--forget", "--block-replay"]
    assert cli.main([*options, *action, "--confirm", ordinary["confirmation"]]) == 1
    assert "Preview again" in capsys.readouterr().err
    preview = owner(*action)
    assert preview["planned_replay_blocks"] == [{"id": retired, "start": 1, "end": 1}]
    assert preview["unprotected_replay_ids"] == [no_replay]
    applied = owner(*action, "--confirm", preview["confirmation"])
    assert applied["blocked_replay_ids"] == [retired]
    assert applied["unprotected_replay_ids"] == [no_replay]
    assert set(applied["changed_ids"]) == {retired, no_replay}

    # Replay preserves numbering despite blank lines and a blocked, unavailable input.
    renamed = tmp_path / "same-walk-new-name.jsonl"
    _manifest(renamed, missing=True)
    with Vault.open(path, PASSWORD) as vault:
        _answers(monkeypatch, "s", "s")
        reviewed = review_manifest(vault, renamed, STREAM, uses=["recall"], max_gap_seconds=300)
        assert reviewed["replay_blocked"] == 1
        assert set(reviewed["slot_ids"]) == {0, 2}
        assert len(reviewed["saved_ids"]) == 2
    assert PRIVATE not in capsys.readouterr().out
    (block,) = owner("replay-blocks", "list")["blocks"]
    assert block["id"] == retired and block["start"] == block["end"] == 1

    lift = ["replay-blocks", "lift", retired]
    preview = owner(*lift)
    with Vault.open(path, PASSWORD) as vault:
        vault.add(observation("An unrelated source"))
    assert cli.main([*options, *lift, "--confirm", preview["confirmation"]]) == 1
    assert "Preview again" in capsys.readouterr().err
    preview = owner(*lift)
    assert owner(*lift, "--confirm", preview["confirmation"]) == {
        "status": "lifted",
        "id": retired,
    }
    assert owner("replay-blocks", "list")["blocks"] == []
    with Vault.open(path, PASSWORD) as vault:
        _answers(monkeypatch, "n", "s", "n")
        readmitted = review_manifest(vault, manifest, STREAM, uses=["recall"])
        (new_id,) = readmitted["saved_ids"]
        assert new_id != retired and vault.get(new_id)["uses"] == ["recall"]


def test_replay_rechecks_policy_before_printing_next_draft(tmp_path, monkeypatch, capsys):
    path = tmp_path / "owner.vault"
    manifest = tmp_path / "walk.jsonl"
    _manifest(manifest)
    stream = hashlib.sha256(STREAM.encode()).hexdigest()
    with Vault.create(path, PASSWORD) as vault:
        retired, _ = vault.add_once(
            observation(PRIVATE), ingest_key="b" * 64, source_span=(stream, 1, 1)
        )

        def skip_and_block():
            with Vault.open(path, PASSWORD) as writer:
                writer.withdraw([retired], revision=writer.revision(), block_replay=True)
            return "n"

        _answers(monkeypatch, skip_and_block)
        with pytest.raises(VaultError, match="Replay blocks for this recording changed"):
            review_manifest(vault, manifest, STREAM)
    shown = capsys.readouterr().out
    assert "Earlier birch" in shown and PRIVATE not in shown
