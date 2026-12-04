"""Check score resolution, item identity, design diagnostics and adjusted probabilities."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def mixed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_mixed")


def test_missing_and_out_of_window_rows_and_private_export(mixed, tmp_path):
    folder = tmp_path / "invented"
    packets = mixed.synthetic(folder, 48, 410)
    data, flow = mixed.observations(folder, packets)
    x, y, z, ident, groups, design = mixed.prepare(data, True)
    assert x.shape == (405, 7) and y.shape == (405,)
    assert z.shape == (405, 46 + 9 + 46)
    assert np.bincount(ident).tolist() == [46, 9, 46]
    assert len(groups) == 3 and flow["session_timing"] == {"day7": 46, "outside_day7": 2}
    assert flow["all_visits_ratings"]["adjudicated"] == 24
    baseline = mixed.study.analyze(folder, packets, seed=410, samples=20)
    assert (
        design["complete_assisted_pairs_in_descriptive_analysis"]
        == baseline["personal_minus_lexical"]["complete_pairs"]
    )
    assert design["represented_condition_period_set_cells_out_of_27"] == 27
    assert sum(flow["planned_day7_by_condition"].values()) == 414
    assert sum(n["resolved"] for n in design["per_condition"].values()) == 405
    report = json.dumps([flow, design])
    assert all(pid not in report for pid, *_ in data)
    # A missing independent grade leaves a response unresolved even if it was adjudicated.
    first = packets / "rater1.csv"
    key = mixed.study.read_csv(folder / "key.csv", mixed.study.KEY, "trial")
    by_trial = mixed.study.read_csv(first, mixed.study.RATING, "trial")
    trial = next(t for t in by_trial if key[t]["participant"] == data[0][0])
    by_trial[trial]["correct"] = ""
    alternate = tmp_path / "subscore"
    alternate.mkdir()
    mixed.study.write_csv(alternate / "rater1.csv", mixed.study.RATING, by_trial.values())
    for filename in ("rater2.csv", "adjudicator.csv"):
        (alternate / filename).write_bytes((packets / filename).read_bytes())
    smaller, updated = mixed.observations(folder, alternate)
    assert len(smaller) == 404 and updated["all_visits_ratings"]["doubly_scored"] == 421


def test_identifiability_and_separation_checks(mixed, tmp_path):
    folder = tmp_path / "invented"
    packets = mixed.synthetic(folder, 18, 7)
    rows, _ = mixed.observations(folder, packets)
    with pytest.raises(ValueError, match="No resolved"):
        mixed.prepare([], False)
    with pytest.raises(ValueError, match="rank deficient"):
        mixed.prepare([r for r in rows if r[1] != "personal"], False)
    with pytest.raises(ValueError, match="nine exhibit details"):
        mixed.prepare([r for r in rows if r[3:5] != ("A", "1")], False)
    with pytest.raises(ValueError, match="correct and incorrect"):
        mixed.prepare([(*r[:-1], 1) for r in rows], False)
    flagged = mixed.prepare([(*r[:-1], int(r[1] == "personal")) for r in rows], False)[-1]
    assert any("separate" in s for s in flagged["warnings"])


def test_balanced_probability_standardization_matches_known_logits(mixed):
    # At negligible participant heterogeneity, lexical=1/2 and personal=3/4.
    result = SimpleNamespace(
        fe_mean=np.array([0, np.log(3), 0, 0, 0, 0, 0]),
        fe_sd=np.zeros(7),
        vcp_mean=np.array([-30.0, -30.0, -30.0]),
        vcp_sd=np.zeros(3),
        vc_mean=np.zeros(2 * 12 + 9),
        vc_sd=np.zeros(2 * 12 + 9),
    )
    out = mixed.standardized(result, 12, 100, 426, True)
    for c, want in {"unaided": 0.5, "lexical": 0.5, "personal": 0.75}.items():
        assert out["standardized_probabilities"][c]["posterior_mean"] == pytest.approx(want)
    assert out["personal_minus_lexical_percentage_points"][
        "credible_interval_95"
    ] == pytest.approx([25, 25])


def test_optional_real_variational_fit_from_export(mixed, tmp_path, capsys):
    pytest.importorskip("statsmodels", minversion="0.15")
    folder = tmp_path / "invented"
    packets = mixed.synthetic(folder, 48, 410)
    command = [
        "fit",
        str(folder),
        str(packets),
        "--seed",
        "410",
        "--draws",
        "400",
        "--participant-slope",
    ]
    assert mixed.main(command) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["optimizer"]["converged"] is True
    assert report["design"]["fixed_design_rank"] == 7
    assert report["design"]["resolved_day7_trials"] == 405
    probs = report["standardized_probabilities"]
    diff = report["personal_minus_lexical_percentage_points"]
    assert diff["posterior_mean"] == pytest.approx(
        100 * (probs["personal"]["posterior_mean"] - probs["lexical"]["posterior_mean"])
    )
    assert (
        diff["credible_interval_95"][0] < diff["posterior_mean"] < diff["credible_interval_95"][1]
    )
    assert 4 < diff["posterior_mean"] < 8  # Fixed artificial dataset; software regression only.
    assert all(v > 0 for v in report["random_sd_posterior_median"].values())
    assert mixed.main(command) == 0
    assert json.loads(capsys.readouterr().out) == report
