"""End-to-end checks on invented exhibit responses and ratings."""

import csv
import itertools
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "study.py"


def cli(*args, success=True):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True
    )
    assert (result.returncode == 0) == success, result.stderr
    return result


def rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def update(path, entries):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=entries[0].keys())
        writer.writeheader()
        writer.writerows(entries)


def test_allocation_is_counterbalanced_and_reproducible(tmp_path):
    plans = []
    identifiers = []
    for name in ("first", "second"):
        run = tmp_path / name
        cli("setup", run, "--participants", 36, "--seed", 97)
        schedule = rows(run / "schedule.csv")
        people = [
            list(person) for _, person in itertools.groupby(schedule, key=lambda row: row["slot"])
        ]
        plans.append([tuple((r["condition"], r["set"]) for r in person) for person in people])
        identifiers.append({person[0]["participant"] for person in people})
    assert plans[0] == plans[1]
    assert len(identifiers[0]) == 36 and identifiers[0].isdisjoint(identifiers[1])
    assert len(set(plans[0])) == 36
    for start in range(0, 36, 6):
        block = plans[0][start : start + 6]
        assert len({tuple(c for c, _ in p) for p in block}) == 6
        assert len({tuple(s for _, s in p) for p in block}) == 6
        counts = Counter(pair for person in block for pair in person)
        assert len(counts) == 9 and set(counts.values()) == {2}
        for period in range(3):
            assert set(Counter(person[period][0] for person in block).values()) == {2}
            assert set(Counter(person[period][1] for person in block).values()) == {2}
    cli("setup", tmp_path / "first", "--participants", 6, "--seed", 1, success=False)


def test_blinded_day7_analysis_with_incomplete_pairs(tmp_path):
    run, packets = tmp_path / "run", tmp_path / "packets"
    cli("setup", run, "--participants", 6, "--seed", 11)
    sessions = rows(run / "sessions.csv")
    index = {r["participant"]: i for i, r in enumerate(sessions)}
    for i, row in enumerate(sessions):
        row["initial_date"] = "2026-02-01"
        row["delayed_date"] = "" if i == 4 else "2026-02-09" if i == 3 else "2026-02-08"
    update(run / "sessions.csv", sessions)
    key = {r["trial"]: r for r in rows(run / "key.csv")}
    responses = rows(run / "responses.csv")
    for row in responses:
        item = key[row["trial"]]
        if (index[row["participant"]], item["condition"], item["detail"]) != (2, "personal", "1"):
            row["response"] = "Synthetic practice answer."
    update(run / "responses.csv", responses)
    cli("blind", run, packets)
    assert {r["trial"] for r in rows(packets / "rater1.csv")} == {
        r["trial"] for r in responses if r["response"]
    }
    for name in ("rater1", "rater2", "adjudicator"):
        path = packets / f"{name}.csv"
        scored = rows(path)
        assert set(scored[0]) == {
            "trial",
            "cue",
            "criterion",
            "response",
            "correct",
            "unsupported_notes",
        }
        for row in scored:
            item = key[row["trial"]]
            slot = index[item["participant"]]
            condition, detail = item["condition"], item["detail"]
            score = int(condition == "personal" or slot == 1)
            disputed = (slot, condition, detail) in {(0, "personal", "2"), (5, "lexical", "3")}
            if name == "adjudicator":
                row["correct"] = str(score) if disputed and slot == 0 else ""
            else:
                row["correct"] = str(1 - score if disputed and name == "rater2" else score)
        update(path, scored)
    args = ["analyze", run, packets, "--seed", 19, "--samples", 1000]
    first = json.loads(cli(*args).stdout)
    assert first == json.loads(cli(*args).stdout)
    assert first["scheduled"] == 6
    assert first["details"]["personal"]["planned"] == 18
    assert first["details"]["personal"]["answered"] == 17
    assert first["independent_ratings"] == {
        "doubly_scored": 53,
        "agreed": 51,
        "adjudicated": 1,
        "awaiting_adjudication": 1,
    }
    result = first["personal_minus_lexical"]
    assert result["complete_pairs"] == 2
    assert result["excluded"] == {
        "outside_day7": 1,
        "timing_missing": 1,
        "incomplete_personal": 1,
        "incomplete_lexical": 1,
    }
    assert result["lexical_mean"] == 0.5 and result["personal_mean"] == 1.0
    assert result["effect_pp"] == pytest.approx(50.0)
    assert result["percentile_95_ci_pp"] == [0.0, 100.0]

    audit = run / "evidence.jsonl"
    attempts = []
    evidence_id = "3e6fdfa3-0a7f-4e34-9a21-ccb16e7f20c1"
    for assignment in rows(run / "schedule.csv"):
        pid, condition = assignment["participant"], assignment["condition"]
        if index[pid] > 2:
            continue
        event = {
            "participant": pid,
            "phase": "initial",
            "item": assignment["period"],
            "condition": condition,
            "set": assignment["set"],
            "evidence_ids": [],
        }
        if condition == "unaided":
            attempts.append(event)
            continue
        event.update(
            weight=0.25 if condition == "personal" else 0.0,
            limit=2,
            revision="a" * 64,
            eligible=6,
            rated=2,
            evidence_ids=[evidence_id],
        )
        if condition == "personal":
            # The same final revision was displayed in both arms. A prior different display
            # still makes the pair varied. Retries of one revision remain matched.
            attempts.append(event | {"revision": ("a" if index[pid] == 0 else "b") * 64})
        attempts.append(event)
    trial = next(iter(key.values()))
    attempts.append(
        {"participant": trial["participant"], "phase": "delayed", "item": trial["trial"]}
    )

    def write_audit(entries):
        audit.write_text("".join(json.dumps(row) + "\n" for row in entries), encoding="utf-8")

    write_audit(attempts)
    audited = cli(*args).stdout
    assert all(
        secret not in audited
        for secret in (evidence_id, trial["participant"], "a" * 64, "b" * 64)
    )
    assert json.loads(audited) == first | {
        "assisted_revision_check": {
            "matched_revision_pairs": 1,
            "varied_revision_pairs": 1,
            "missing_evidence_pairs": 0,
            "matched_revision_effect_pp": 100.0,
        }
    }
    missing_arm = [
        row
        for row in attempts
        if not (index[row["participant"]] == 1 and row.get("condition") == "lexical")
    ]
    write_audit(missing_arm)
    assert json.loads(cli(*args).stdout)["assisted_revision_check"] == {
        "matched_revision_pairs": 1,
        "varied_revision_pairs": 0,
        "missing_evidence_pairs": 1,
        "matched_revision_effect_pp": 100.0,
    }
    write_audit([attempts[0] | {"set": "wrong exhibit"}])
    bad = cli(*args, success=False).stderr
    assert "Invalid private presentation record at evidence.jsonl:1" in bad
    assert "wrong exhibit" not in bad and attempts[0]["participant"] not in bad
    write_audit(attempts)

    responses[0]["response"] += " Revised after blind scoring."
    update(run / "responses.csv", responses)
    assert cli(*args, success=False).stderr


def test_uncollected_trials_remain_missing(tmp_path):
    run, packets = tmp_path / "run", tmp_path / "blind"
    cli("setup", run, "--participants", 1, "--seed", 5)
    cli("blind", run, packets)
    result = json.loads(cli("analyze", run, packets).stdout)
    assert result["details"]["lexical"] == dict(
        planned=3, answered=0, resolved=0, day7_resolved=0, day7_correct=0
    )
    assert result["personal_minus_lexical"]["effect_pp"] is None
    assert result["personal_minus_lexical"]["percentile_95_ci_pp"] is None
    assert result["personal_minus_lexical"]["excluded"] == {"timing_missing": 1}
