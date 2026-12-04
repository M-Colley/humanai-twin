"""Run an invented participant through allocation, three periods and blinded adjudication."""

import csv
import importlib
import json
from datetime import date
from pathlib import Path

import pytest


@pytest.fixture
def study_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study"), importlib.import_module("study_session")


def inputs(monkeypatch, values):
    values = iter(values)
    monkeypatch.setattr("builtins.input", lambda *args: next(values))


def on_day(monkeypatch, session, day):
    class StudyDate(date):
        @classmethod
        def today(cls):
            return day

    monkeypatch.setattr(session, "date", StudyDate)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_synthetic_visit_through_blinded_packets_and_adjudication(
    study_modules, tmp_path, monkeypatch, capsys
):
    study, session = study_modules
    source, collection, packets = (
        tmp_path / "private",
        tmp_path / "collection",
        tmp_path / "raters",
    )
    assert study.main(["setup", str(source), "--participants", "1", "--seed", "42"]) == 0
    slot = [str(source), "--slot", "1"]
    initial = ["initial", *slot, "--password-stdin"]
    on_day(monkeypatch, session, date(2026, 1, 1))
    inputs(
        monkeypatch,
        ["example-password", "I used the survey box on a mapping exercise.", "positive", "yes"],
    )
    assert session.main(["earlier", *slot, "--password-stdin"]) == 0
    inputs(monkeypatch, ["example-password", "Private invented detail", "negative", "no"])
    assert session.main(["earlier", *slot, "--password-stdin"]) == 0
    answers = ["invented tool " + str(i) for i in range(3)]
    inputs(monkeypatch, ["example-password", "no", *["yes"] * 5, answers[0], "84"])
    assert session.main([*initial, "--one-period"]) == 0
    # A misplaced retrieval budget must fail before the next exposure.
    inputs(monkeypatch, ["example-password"])
    assert session.main([*initial, "--limit", "3"]) == 1
    inputs(monkeypatch, ["example-password", answers[1], "20", answers[2], "91"])
    assert session.main(initial) == 0
    pid = rows(source / "sessions.csv")[0]["participant"]
    from aitwin.vault import Vault

    with Vault.open(source / (pid + ".vault"), "example-password") as vault:
        records = vault.records()
        assert len(records) == 6 and "Private invented detail" not in str(records)
    key = {r["trial"]: r for r in rows(source / "key.csv")}
    form = rows(source / "responses.csv")
    cues = [r["cue"] for r in form]
    capsys.readouterr()
    on_day(monkeypatch, session, date(2026, 1, 8))
    inputs(monkeypatch, [key[row["trial"]]["criterion"] for row in form[:2]] + ["/stop"])
    assert session.main(["followup", *slot]) == 2
    first = capsys.readouterr().out
    assert cues[0] in first and cues[1] in first and cues[2] in first
    inputs(monkeypatch, [key[row["trial"]]["criterion"] for row in form[2:]])
    assert session.main(["followup", *slot]) == 0
    last = capsys.readouterr().out
    assert cues[0] not in last and cues[1] not in last
    assert [last.index(cue) for cue in cues[2:]] == sorted(last.index(cue) for cue in cues[2:])
    assert all(
        token not in first + last
        for token in ("unaided", "lexical", "personal", "Criterion:", pid, "mapping exercise")
    )
    assert not any(r["response"] for r in rows(source / "responses.csv"))
    assert session.main(["export", str(source), str(collection)]) == 0
    assert session.main(["export", str(source), str(collection)]) == 1
    assert [r["immediate_response"] for r in rows(collection / "schedule.csv")] == answers
    assert [r["confidence_pct"] for r in rows(collection / "schedule.csv")] == ["84", "20", "91"]
    logs = [json.loads(line) for line in (collection / "evidence.jsonl").read_text().splitlines()]
    initial_logs = [r for r in logs if r["phase"] == "initial"]
    assert len(initial_logs) == 3
    assert (
        len([r for r in logs if r["phase"] == "delayed"]) == 10
    )  # third cue was presented twice
    assist = {r["condition"]: r for r in initial_logs}
    assert assist["unaided"]["evidence_ids"] == []
    assert (assist["lexical"]["weight"], assist["personal"]["weight"]) == (0, 0.25)
    assert assist["lexical"]["revision"] == assist["personal"]["revision"]
    for arm in ("lexical", "personal"):
        assert assist[arm]["rated"] == 1 and assist[arm]["eligible"] == 6
        ids = assist[arm]["evidence_ids"]
        assert 1 <= len(ids) <= 2 and set(ids) <= {r["id"] for r in records}

    assert study.main(["blind", str(collection), str(packets)]) == 0
    for name in ("rater1", "rater2"):
        packet = packets / (name + ".csv")
        assert pid not in packet.read_text() and "personal" not in packet.read_text()
        inputs(
            monkeypatch,
            [v for i in range(9) for v in (("0" if i == 0 and name == "rater2" else "1"), "")],
        )
        assert session.main(["score", str(packet)]) == 0
    disputed = tmp_path / "third.csv"
    assert study.main(["disagreements", str(collection), str(packets), str(disputed)]) == 0
    assert len(rows(disputed)) == 1 and rows(disputed)[0]["correct"] == ""
    inputs(monkeypatch, ["1", ""])
    assert session.main(["score", str(disputed)]) == 0
    capsys.readouterr()
    assert (
        study.main(
            [
                "analyze",
                str(collection),
                str(packets),
                "--adjudicator",
                str(disputed),
                "--samples",
                "10",
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["independent_ratings"]["adjudicated"] == 1
    assert report["personal_minus_lexical"]["complete_pairs"] == 1
    assert report["personal_minus_lexical"]["effect_pp"] == 0
    assert pid not in output and all(
        r["response"] not in output for r in rows(collection / "responses.csv")
    )


def test_slot_exclusion_and_missing_responses_survive_resume(
    study_modules, tmp_path, monkeypatch
):
    study, session = study_modules
    folder = tmp_path / "private"
    study.setup(folder, 2, 17)
    slot = [str(folder), "--slot", "1"]
    assert session.main(["followup", *slot]) == 1
    pid = rows(folder / "schedule.csv")[0]["participant"]
    with session.active_slot(folder, pid):
        assert session.main(["initial", *slot]) == 1
    inputs(monkeypatch, ["pw", *["no"] * 6, "/skip"])
    assert session.main(["initial", *slot, "--password-stdin", "--one-period"]) == 0
    assert session.main(["followup", *slot]) == 1
    inputs(monkeypatch, ["pw", "observed", "/stop"])
    assert session.main(["initial", *slot, "--password-stdin"]) == 2
    assert session.main(["followup", *slot]) == 1
    inputs(monkeypatch, ["pw", "36", "last", "/stop"])
    assert session.main(["initial", *slot, "--password-stdin"]) == 2
    # All answers exist. Follow-up still waits for the last confidence judgement.
    assert session.main(["followup", *slot]) == 1
    inputs(monkeypatch, ["pw", "/skip"])
    assert session.main(["initial", *slot, "--password-stdin"]) == 0
    dest = tmp_path / "export"
    assert session.main(["export", str(folder), str(dest)]) == 0
    saved = [r for r in rows(dest / "schedule.csv") if r["participant"] == pid]
    assert [r["immediate_response"] for r in saved] == ["", "observed", "last"]
    assert [r["confidence_pct"] for r in saved] == ["", "36", ""]
    assert all(float(r["response_seconds"]) >= 0 for r in saved)
    log = [json.loads(line) for line in (dest / "evidence.jsonl").read_text().splitlines()]
    assert len(log) == 3
    inputs(monkeypatch, ["/skip"] * 9)
    assert session.main(["followup", *slot]) == 0


def test_cross_day_resume_records_deviation_without_excluding_future_collection(
    study_modules, tmp_path, monkeypatch
):
    study, session = study_modules
    private = tmp_path / "allocation"
    study.setup(private, 1, 24)
    init = ["initial", str(private), "--slot", "1", "--password-stdin"]
    on_day(monkeypatch, session, date(2026, 1, 1))
    inputs(monkeypatch, ["test", *["no"] * 6, "invented", "/stop"])
    assert session.main(init) == 2
    on_day(monkeypatch, session, date(2026, 1, 2))
    inputs(monkeypatch, ["test", "73", "/skip", "/skip"])
    assert session.main(init) == 0
    on_day(monkeypatch, session, date(2026, 1, 9))
    inputs(monkeypatch, ["/skip"] * 9)
    assert session.main(["followup", str(private), "--slot", "1"]) == 0
    # Reopening after completion does not manufacture another visit.
    on_day(monkeypatch, session, date(2026, 1, 10))
    assert session.main(["followup", str(private), "--slot", "1"]) == 0
    export = tmp_path / "export"
    assert session.main(["export", str(private), str(export)]) == 0
    (visits,) = rows(export / "sessions.csv")
    assert visits["initial_date"] == "" and visits["delayed_date"] == "2026-01-09"
    assert [(r["phase"], r["date"]) for r in rows(export / "visit_days.csv")] == [
        ("delayed", "2026-01-09"),
        ("initial", "2026-01-01"),
        ("initial", "2026-01-02"),
    ]
    assert study.day_status(visits) == "timing_missing"


def test_withdrawal_after_ranking_prevents_publication_and_leaves_trial_resumable(
    study_modules, tmp_path, monkeypatch, capsys
):
    import builtins
    import sqlite3
    from contextlib import closing

    from aitwin.capture import observation
    from aitwin.model import PersonalModel
    from aitwin.vault import Vault

    study, session = study_modules
    folder = tmp_path / "allocation"
    seed = next(i for i in range(100) if next(study.allocations(1, i))[0][0] != "unaided")
    study.setup(folder, 1, seed)
    period = rows(folder / "schedule.csv")[0]
    cue = next(
        row["immediate_cue"]
        for row in rows(folder / "exhibits.csv")
        if row["set"] == period["set"]
    )
    pid = period["participant"]
    path = folder / (pid + ".vault")
    private = cue + " Previously approved synthetic private detail."
    with Vault.create(path, "test") as owner:
        uid = owner.add(observation(private, uses=["recall"]))
    rank = PersonalModel.recall

    def withdraw(model, *args, **kwargs):
        ranked = rank(model, *args, **kwargs)
        assert [r["id"] for r in ranked] == [uid]
        with Vault.open(path, "test") as owner:
            saved = owner.get(uid)
            saved.pop("id")
            owner.replace(uid, saved | {"uses": []})
        return ranked

    monkeypatch.setattr(PersonalModel, "recall", withdraw)
    inputs(monkeypatch, ["test", *["no"] * 6])
    command = ["initial", str(folder), "--slot", "1", "--password-stdin", "--one-period"]
    assert session.main(command) == 1
    failed = capsys.readouterr()
    assert "vault changed" in failed.err
    assert cue not in failed.out and private not in failed.out
    with session.journal(folder) as db:
        assert db.execute("SELECT count(*) FROM presentations").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM trials").fetchone()[0] == 0

    # Confirm the write reservation covers the *visible output* and ends before response input.
    monkeypatch.setattr(PersonalModel, "recall", rank)
    replacement = cue + " Approved replacement detail."
    with Vault.open(path, "test") as owner:
        replacement_id = owner.add(observation(replacement, uses=["recall"]))

    def output(*args, **kwargs):
        if args == (replacement,):
            with closing(sqlite3.connect(path, timeout=0)) as other:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    other.execute("BEGIN IMMEDIATE")
        return builtins.print(*args, **kwargs)

    def respond(prompt=""):
        if not prompt:
            return "test"
        with closing(sqlite3.connect(path, timeout=0)) as other:
            other.execute("BEGIN IMMEDIATE")
            other.rollback()
        return "/skip"

    monkeypatch.setattr(session, "print", output, raising=False)
    monkeypatch.setattr("builtins.input", respond)
    assert session.main(command) == 0
    shown = capsys.readouterr().out
    assert replacement in shown and private not in shown
    with session.journal(folder) as db:
        (entry,) = db.execute("SELECT audit FROM presentations").fetchall()
        assert json.loads(entry["audit"])["evidence_ids"] == [replacement_id]
