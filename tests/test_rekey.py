import io
import json
import sys

import pytest

from aitwin.capture import observation
from aitwin.cli import main
from aitwin.vault import Vault, VaultError


def run(source, destination, lines, monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(lines))
    status = main(["--password-stdin", "--vault", str(source), "rekey", str(destination)])
    return status, capsys.readouterr()


def test_rekey_cli_uses_confirmed_new_passphrase_and_a_new_file(tmp_path, monkeypatch, capsys):
    source, destination = (tmp_path / name for name in ["owner.vault", "portable.vault"])
    old, new = "first synthetic passphrase", "第二の合言葉 with trailing spaces  "
    with Vault.create(source, old) as vault:
        vault.add(observation("Synthetic remembered place", uses=["recall"]))
        original = vault.records()

    for lines, error in (
        (f"{old}\n{new}\nwrong\n", "differ"),
        (f"{old}\n{new}\n", "twice"),
        (f"{old}\n\n\n", "nonempty"),
    ):
        status, captured = run(source, destination, lines, monkeypatch, capsys)
        assert status == 1 and error in captured.err and not destination.exists()
        assert old not in captured.err and new not in captured.err
    status, captured = run(source, destination, f"{old}\n{new}\n{new}\n", monkeypatch, capsys)
    assert status == 0 and captured.err == ""
    assert json.loads(captured.out) == {"rekeyed_vault": str(destination)}
    with Vault.open(destination, new) as copy:
        assert copy.records() == original
    with pytest.raises(VaultError):
        Vault.open(destination, old)
    saved = destination.read_bytes()
    status, captured = run(source, destination, f"{old}\n", monkeypatch, capsys)
    assert status == 1 and str(destination) in captured.err
    assert destination.read_bytes() == saved
