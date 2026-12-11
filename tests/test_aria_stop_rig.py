import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("verify_aria_stop_rig")


def _trial(*edges, case="capture_veto", status="live_stopped", active=False, new_records=0):
    return {
        "case": case,
        "start_us": 0,
        "trigger_us": 500_000,
        "finish_us": 4_000_000,
        "indicator_edges": [{"at_us": at, "on": on} for at, on in edges],
        "panel_ack_us": 550_000,
        "host": {
            "reason": "bystander veto",
            "status": status,
            "streams_active": active,
            "recording_active": False,
        },
        "vault": {"new_records": new_records, "earlier_records_unchanged": True},
    }


def _probe(*trials):
    return {
        "protocol": "humanai-aria-stop-rig-v1",
        "stable_us": 100_000,
        "deadline_us": 500_000,
        "trials": list(trials),
    }


def test_rig_distinguishes_indicator_timing_and_vault_outcomes(rig):
    report = rig.analyze(
        _probe(
            _trial((0, True), (720_000, False)),
            _trial((0, True), (1_300_000, False)),
            _trial((0, True), (3_950_000, False)),
            _trial((0, False), (450_000, True), (720_000, False)),
            _trial((0, True), (720_000, False), (990_000, True), (1_100_000, False)),
            _trial((0, False), case="review_veto"),
            _trial((0, False), case="prestart_veto", status=None, new_records=1),
            _trial((0, True), (720_000, False), status="live_stop_unconfirmed", active=None),
            _trial((0, True), (500_000, False), active=True),
        )
    )
    assert [row["indicator"] for row in report["trials"]] == [
        "on_time",
        "late",
        "censored",
        "no_stable_activity",
        "returned_to_active",
        "idle",
        "idle",
        "on_time",
        "on_time",
    ]
    assert [row["passed"] for row in report["trials"]] == [
        True,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert report["trials"][0]["indicator_off_latency_us"] == 220_000
    assert report["trials"][0]["panel_ack_latency_us"] == 50_000
    assert report["trials"][2]["censored_after_us"] == 3_400_000
    assert report["trials"][7]["device_idle_after_exit"] is None
    assert report["trials"][8]["indicator_off_latency_us"] == 0


def test_rig_cli_writes_only_allowlisted_measurements(rig, tmp_path):
    probe = _probe(_trial((0, True), (720_000, False)))
    path = tmp_path / "synthetic-rig.json"
    result = tmp_path / "result.json"
    path.write_text(json.dumps(probe), encoding="utf-8")
    assert rig.main([str(path), "--output", str(result)]) == 0
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["indicator_outcomes"] == {"on_time": 1}
    assert set(report["trials"][0]) == {
        "case",
        "indicator_off_latency_us",
        "indicator",
        "panel_ack_latency_us",
        "host_veto",
        "host_aria_status",
        "device_idle_after_exit",
        "new_records",
        "earlier_records_unchanged",
        "passed",
    }
    probe["trials"][0]["video"] = "synthetic raw input"
    with pytest.raises(ValueError, match="documented fields"):
        rig.analyze(probe)
