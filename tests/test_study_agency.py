import json
from pathlib import Path

import pytest

from aitwin import cli
from aitwin.vault import Vault

PASSWORD = "Synthetic control study passphrase"


@pytest.fixture
def agency(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import study_agency

    folder = tmp_path / "new-agency-study"
    study_agency.prepare(folder, PASSWORD)
    source_path, journal_path = study_agency._paths(folder)
    with (
        Vault.open(source_path, PASSWORD) as source,
        Vault.open(journal_path, PASSWORD) as journal,
    ):
        initial = study_agency._session(journal)

        def owner(*args):
            # Invoke the real parser and command path on a separately opened owner vault.
            monkeypatch.setattr(cli.getpass, "getpass", lambda _: PASSWORD)
            assert cli.main(["--vault", str(source_path), *args]) == 0

        yield study_agency, source, journal, initial, owner


def _script(monkeypatch, *answers):
    reply = iter(answers)

    def send(_):
        value = next(reply)
        return value() if callable(value) else value

    monkeypatch.setattr("builtins.input", send)


def test_agency_uses_real_owner_transitions_and_shares_only_measurements(
    agency, tmp_path, monkeypatch, capsys
):
    runner, source, journal, initial, owner = agency
    correct, revoke, delete = initial["targets"]

    def fix():
        owner("edit", correct, "--description", "Sundial marker points east.")
        return "check"

    def change_permission():
        owner("edit", revoke, "--use", "recall")
        return "check"

    def forget():
        owner("forget", delete)
        return "check"

    _script(
        monkeypatch,
        correct[-8:],
        "changed",
        "changed",
        fix,
        "6",
        "no",
        revoke[-8:],
        "same",
        "removed",
        change_permission,
        "7",
        "no",
        "unsure",
        "unsure",
        "same",
        forget,
        "skip",
        "yes",
    )
    runner.run(source, journal)
    state = runner._session(journal)
    assert all(
        trial["completed"] and trial["other_records_preserved"] for trial in state["trials"]
    )
    assert [row["effects"] for row in state["trials"]] == [
        ["changed", "changed"],
        ["same", "removed"],
        ["removed", "removed"],
    ]
    assert state["trials"][2]["source_identified"] is False
    assert state["trials"][2]["control_rating"] is None
    assert state["trials"][2]["reported_unintended_disclosure"] is True
    assert all(row["elapsed_seconds"] >= 0 for row in state["trials"])
    untouched = {row["id"] for row in source.records_with_revision()[1]}
    assert set(initial["companions"]) <= untouched

    # A stale or extra private journal field must not be copied to the share packet.
    trial = state["trials"][0] | {"unexpected_private_field": "DO NOT EXPORT THIS"}
    runner._write_trial(journal, state, 0, trial)
    destination = tmp_path / "share.json"
    _script(monkeypatch, "cancel")
    runner.release(journal, destination)
    assert not destination.exists()
    _script(monkeypatch, "share")
    runner.release(journal, destination)
    released = destination.read_text(encoding="utf-8")
    assert "DO NOT EXPORT THIS" not in released and "marker points" not in released
    assert not any(uid in released for uid in initial["targets"] + initial["companions"])
    assert json.loads(released)["trials"][2]["prediction_correct"] == [None, False]
    capsys.readouterr()


def test_agency_resumes_prediction_and_rating_without_inventing_elapsed_time(
    agency, tmp_path, monkeypatch
):
    runner, source, journal, initial, owner = agency

    def edit_and_pause():
        owner("edit", initial["targets"][0], "--description", "Sundial marker points east.")
        return "/pause"

    _script(monkeypatch, initial["targets"][0][-8:], "changed", "changed", edit_and_pause)
    with pytest.raises(KeyboardInterrupt):
        runner.run(source, journal)
    trial = runner._session(journal)["trials"][0]
    assert trial["stage"] == "predicted" and "description" not in json.dumps(trial)
    with pytest.raises(ValueError, match="before sharing"):
        runner.release(journal, tmp_path / "incomplete.json")

    _script(monkeypatch, "check", "3", "/pause")
    with pytest.raises(KeyboardInterrupt):
        runner.run(source, journal)
    trial = runner._session(journal)["trials"][0]
    assert trial["stage"] == "observed" and trial["control_rating"] == 3
    assert trial["elapsed_seconds"] is None and trial["completed"] is True

    _script(monkeypatch, "skip", "skip", "skip")
    runner.run(source, journal)
    trials = runner._session(journal)["trials"]
    assert trials[0]["stage"] == "complete" and trials[0]["control_rating"] == 3
    assert all(row == {"stage": "complete", "skipped": True} for row in trials[1:])


def test_agency_refuses_a_substituted_owner_vault(agency, tmp_path, monkeypatch):
    runner, source, journal, initial, _ = agency
    _script(
        monkeypatch, "skip", "skip", initial["targets"][2][-8:], "removed", "removed", "/pause"
    )
    with pytest.raises(KeyboardInterrupt):
        runner.run(source, journal)
    with Vault.create(tmp_path / "unrelated.vault", PASSWORD) as other:
        with pytest.raises(ValueError, match="original synthetic owner vault"):
            runner.run(other, journal)
    assert runner._session(journal)["trials"][2]["stage"] == "predicted"


def test_completed_measurements_can_be_released_after_removing_the_owner_vault(
    agency, tmp_path, monkeypatch
):
    runner, _, _, _, _ = agency
    folder = tmp_path / "release-without-source"
    runner.prepare(folder, PASSWORD)
    source_path, journal_path = runner._paths(folder)
    with (
        Vault.open(source_path, PASSWORD) as source,
        Vault.open(journal_path, PASSWORD) as journal,
    ):
        _script(monkeypatch, "skip", "skip", "skip")
        runner.run(source, journal)
    source_path.rename(tmp_path / "synthetic-source-removed.vault")
    destination = tmp_path / "measurements.json"
    monkeypatch.setattr(runner.getpass, "getpass", lambda _: PASSWORD)
    _script(monkeypatch, "share")
    assert runner.main(["release", str(folder), str(destination)]) == 0
    assert all(row["skipped"] for row in json.loads(destination.read_text())["trials"])
