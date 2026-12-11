import io
import json
import sys

from aitwin.capture import observation
from aitwin.cli import main
from aitwin.vault import Vault


def command(path, capsys, monkeypatch, *options):
    monkeypatch.setattr(sys, "stdin", io.StringIO("synthetic owner\n"))
    code = main(
        [
            "--vault",
            str(path),
            "--password-stdin",
            "withdraw",
            "--since",
            "2026-01-07T12:00:00Z",
            "--before",
            "2026-01-07T13:00:00Z",
            *options,
        ]
    )
    output = capsys.readouterr()
    return json.loads(output.out) if code == 0 else output.err


def test_exact_preview_rejects_another_vault_and_an_old_revision(tmp_path, capsys, monkeypatch):
    path = tmp_path / "original.vault"
    copy = tmp_path / "copy.vault"
    with Vault.create(path, "synthetic owner") as vault:
        uid = vault.add(
            observation(
                "Synthetic caption which need not appear in a preview",
                occurred_at="2026-01-07T12:00:00Z",
                uses=["recall", "create"],
            )
        )
        reference = vault.add(
            observation("Another encounter", occurred_at="2026-01-07T14:00:00Z", uses=["create"])
        )
        dependent = vault.add(
            {"kind": "comparison", "references": [{"id": uid}, {"id": reference}]}
        )
        vault.backup(copy)

    preview = command(path, capsys, monkeypatch, "--revoke", "create")
    token = preview["confirmation"]
    assert preview["status"] == "preview" and [r["id"] for r in preview["targets"]] == [uid]
    assert preview["dependent_comparison_ids"] == [dependent]
    assert "caption" not in json.dumps(preview)
    assert "Preview again" in command(
        copy, capsys, monkeypatch, "--revoke", "create", "--confirm", token
    )
    assert "Preview again" in command(path, capsys, monkeypatch, "--forget", "--confirm", token)

    with Vault.open(path, "synthetic owner") as vault:
        vault.add(observation("Outside the preview", occurred_at="2026-01-09T12:00:00Z"))
        assert vault.get(uid)["uses"] == ["recall", "create"]
    assert "Preview again" in command(
        path, capsys, monkeypatch, "--revoke", "create", "--confirm", token
    )
    preview = command(path, capsys, monkeypatch, "--revoke", "create")
    receipt = command(
        path, capsys, monkeypatch, "--revoke", "create", "--confirm", preview["confirmation"]
    )
    assert receipt["status"] == "applied" and receipt["changed_ids"] == [uid]
    assert receipt["removed_comparison_ids"] == [dependent]
    with Vault.open(path, "synthetic owner") as vault:
        assert vault.get(uid)["uses"] == ["recall"]
    with Vault.open(copy, "synthetic owner") as vault:
        assert vault.get(uid)["uses"] == ["recall", "create"]
        assert vault.get(dependent)["kind"] == "comparison"


def test_manual_inclusion_requires_a_separately_confirmed_selection(
    tmp_path, capsys, monkeypatch
):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "synthetic owner") as vault:
        unknown = vault.add(
            observation(
                "Cleared recording bounds",
                occurred_at="2026-01-07T11:59:00Z",
                modality="episode",
                encoder="episode-segment-v1",
            )
        )
        known = vault.add(observation("Inside window", occurred_at="2026-01-07T12:10:00Z"))
        unrelated = vault.add(observation("Outside window", occurred_at="2026-01-07T13:00:00Z"))
    first = command(path, capsys, monkeypatch, "--forget")
    assert [r["id"] for r in first["targets"]] == [known]
    assert [r["id"] for r in first["uncertain"]] == [unknown]
    assert "--include requires a full ID" in command(
        path, capsys, monkeypatch, "--forget", "--include", unrelated
    )
    assert "Preview again" in command(
        path,
        capsys,
        monkeypatch,
        "--forget",
        "--include",
        unknown,
        "--confirm",
        first["confirmation"],
    )
    selected = command(path, capsys, monkeypatch, "--forget", "--include", unknown)
    assert {r["id"] for r in selected["targets"]} == {unknown, known}
    assert selected["uncertain"] == []
    result = command(
        path,
        capsys,
        monkeypatch,
        "--forget",
        "--include",
        unknown,
        "--confirm",
        selected["confirmation"],
    )
    assert set(result["changed_ids"]) == {unknown, known}
    with Vault.open(path, "synthetic owner") as vault:
        assert [r["id"] for r in vault.records()] == [unrelated]


def test_withdrawal_explicitly_includes_a_live_aria_clock_estimate(tmp_path, capsys, monkeypatch):
    path = tmp_path / "owner.vault"
    with Vault.create(path, "synthetic owner") as vault:
        uid = vault.add(
            observation(
                "Estimated time of a live field capture",
                occurred_at="2026-01-07T13:00:00Z",
                modality="episode",
                uses=["recall", "create"],
                features={
                    "aria_coverage_us": 350_000,
                    "aria_wall_time_basis": "first_rgb_host_receipt",
                },
            )
        )
    action = ("--revoke", "create")
    preview = command(path, capsys, monkeypatch, *action)
    assert preview["targets"] == [] and preview["confirmation"] is None
    assert [row["id"] for row in preview["uncertain"]] == [uid]

    picked = (*action, "--include", uid)
    selected = command(path, capsys, monkeypatch, *picked)
    token = selected["confirmation"]
    assert token and [row["id"] for row in selected["targets"]] == [uid]
    assert "Preview again" in command(path, capsys, monkeypatch, *action, "--confirm", token)
    result = command(path, capsys, monkeypatch, *picked, "--confirm", token)
    assert result["changed_ids"] == [uid] and result["unresolved_ids"] == []
    with Vault.open(path, "synthetic owner") as vault:
        assert vault.get(uid)["uses"] == ["recall"]
