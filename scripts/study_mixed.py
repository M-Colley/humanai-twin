# /// script
# requires-python = ">=3.11"
# dependencies = ["statsmodels==0.15.0"]
# ///
"""Fit a supplementary item-level Bayesian model to the seven-day recall instrument."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import study
from scipy import sparse
from scipy.optimize import linprog
from scipy.special import expit

TERMS = (
    "intercept",
    "personal_vs_lexical",
    "unaided_vs_lexical",
    "period_2",
    "period_3",
    "set_B",
    "set_C",
)
ITEMS = tuple(
    (exhibit[0], str(d)) for exhibit in study.EXHIBITS for d in range(1, len(study.CUES) + 1)
)
SLOPE = {"personal": 0.5, "lexical": -0.5, "unaided": 0.0}


def fixed(condition, period, exhibit):
    return [
        1,
        condition == "personal",
        condition == "unaided",
        period == "2",
        period == "3",
        exhibit == "B",
        exhibit == "C",
    ]


def observations(folder, packets, adjudicator=None):
    key, sessions, responses = study.collection(folder)
    resolved, agreement = study.adjudicated(responses, packets, adjudicator)
    timing = {pid: study.day_status(row) for pid, row in sessions.items()}
    data = []
    day7_planned = Counter()
    for trial, row in key.items():
        if timing[row["participant"]] != "day7":
            continue
        day7_planned[row["condition"]] += 1
        if trial in resolved:
            data.append(
                (
                    row["participant"],
                    row["condition"],
                    row["period"],
                    row["set"],
                    row["detail"],
                    resolved[trial],
                )
            )
    return data, {
        "scheduled_participants": len(sessions),
        "session_timing": dict(Counter(timing.values())),
        "all_visits_ratings": agreement,
        "planned_day7_by_condition": dict(day7_planned),
    }


def prepare(data, slope):
    if not data:
        raise ValueError("No resolved day-seven items are available.")
    participants = {}
    arm_counts = defaultdict(Counter)
    item_people = defaultdict(set)
    item_arms = defaultdict(set)
    arm_outcomes = defaultdict(Counter)
    seen_items = set()
    cells = Counter()
    xs, ys, pcols, icols, zs = [], [], [], [], []
    for pid, cond, period, exhibit, detail, y in data:
        item = (exhibit, detail)
        if (
            cond not in study.CONDITIONS
            or period not in ("1", "2", "3")
            or item not in ITEMS
            or y not in (0, 1)
        ):
            raise ValueError("Unexpected condition, period, exhibit, detail or binary score.")
        if (pid, item) in seen_items:
            raise ValueError(
                "A participant has repeated scores on the same allocated exhibit detail."
            )
        seen_items.add((pid, item))
        cells[cond, period, exhibit] += 1
        pcols.append(participants.setdefault(pid, len(participants)))
        icols.append(ITEMS.index(item))
        arm_counts[pid][cond] += 1
        item_people[item].add(pid)
        item_arms[item].add(cond)
        arm_outcomes[cond][y] += 1
        xs.append(fixed(cond, period, exhibit))
        ys.append(y)
        zs.append(SLOPE[cond])
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    if np.unique(y).size < 2:
        raise ValueError("The scored outcomes need both correct and incorrect responses.")
    if np.linalg.matrix_rank(x) != len(TERMS):
        raise ValueError(
            "Condition, initial period and exhibit set are confounded or missing in the resolved data (fixed design rank deficient)."
        )
    if any(len(item_people[item]) < 2 or len(item_arms[item]) < 2 for item in ITEMS):
        raise ValueError(
            "Each of the nine exhibit details needs scores from multiple participants and conditions for this item-standardized analysis."
        )
    primary_pairs = sum(c["lexical"] > 0 and c["personal"] > 0 for c in arm_counts.values())
    if primary_pairs < 2:
        raise ValueError("Fewer than two participants contribute both assisted conditions.")
    replicated_pairs = sum(c["lexical"] >= 2 and c["personal"] >= 2 for c in arm_counts.values())
    if slope and replicated_pairs < 2:
        raise ValueError(
            "The primary-contrast slope requires replicated details in both assisted arms within multiple participants."
        )
    n = len(participants)
    index = np.arange(len(y))

    def indicators(cols, levels, values):
        return sparse.csr_matrix((values, (index, cols)), shape=(len(y), levels))

    person = indicators(pcols, n, np.ones(len(y)))
    item = indicators(icols, len(ITEMS), np.ones(len(y)))
    matrices = [person, item]
    groups = ["participant_intercept", "exhibit_detail_intercept"]
    if slope:
        matrices.append(indicators(pcols, n, zs))
        groups.append("participant_personal_minus_lexical_slope")
    random = sparse.hstack(matrices, format="csr")
    ident = np.repeat(np.arange(len(groups)), [m.shape[1] for m in matrices])
    # A nonzero feasible sum of signed margins detects complete or quasi-separation.
    margins = (2 * y - 1)[:, None] * x
    check = linprog(
        -margins.sum(axis=0), A_ub=-margins, b_ub=np.zeros(len(y)), bounds=(-1, 1), method="highs"
    )
    if not check.success:
        raise ValueError("The fixed-design separation diagnostic failed.")
    warnings = [
        "The item variance uses nine exhibit details, three per named set. Evaluate sensitivity to its prior."
    ]
    if -check.fun > 1e-6:
        warnings.append(
            "Fixed predictors separate or quasi-separate the outcomes. Finite condition estimates depend on regularization."
        )
    if n < 6:
        warnings.append(
            "Fewer than one six-person allocation block contributed resolved outcomes."
        )
    if len(cells) < 27:
        warnings.append(
            "Some condition, period and exhibit combinations lack scored observations. The standardized probabilities rely on additive extrapolation in these cells."
        )
    if slope:
        warnings.append(
            "Each participant encountered one episode per condition. Participant-by-episode variation can contribute to slope variance."
        )
    audit = {
        "participants": n,
        "details": len(ITEMS),
        "resolved_day7_trials": len(y),
        "fixed_design_rank": int(np.linalg.matrix_rank(x)),
        "represented_condition_period_set_cells_out_of_27": len(cells),
        "complete_assisted_pairs_in_descriptive_analysis": sum(
            c["lexical"] == len(study.CUES) and c["personal"] == len(study.CUES)
            for c in arm_counts.values()
        ),
        "participants_with_both_assisted_conditions": primary_pairs,
        "participants_with_repeated_details_in_both_assisted_conditions": replicated_pairs,
        "per_condition": {
            c: {"resolved": sum(arm_outcomes[c].values()), "correct": arm_outcomes[c][1]}
            for c in study.CONDITIONS
        },
        "warnings": warnings,
    }
    return x, y, random, ident, groups, audit


def interval(values):
    return {
        "posterior_mean": float(np.mean(values)),
        "credible_interval_95": np.quantile(values, [0.025, 0.975]).tolist(),
    }


def standardized(result, n_people, draws, seed, slope):
    """Average over the nine observed items, three periods and a new participant."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    predictions = {c: np.empty(draws) for c in study.CONDITIONS}
    nodes, weights = np.polynomial.hermite.hermgauss(32)
    nodes *= np.sqrt(2)
    weights /= np.sqrt(np.pi)
    grid = {
        c: np.asarray(
            [fixed(c, p, exhibit) for p in ("1", "2", "3") for exhibit, _ in ITEMS], dtype=float
        )
        for c in study.CONDITIONS
    }
    item_slice = slice(n_people, n_people + len(ITEMS))
    for start in range(0, draws, 256):
        stop = min(start + 256, draws)
        count = stop - start
        betas = rng.normal(result.fe_mean, result.fe_sd, (count, len(result.fe_mean)))
        log_scales = rng.normal(result.vcp_mean, result.vcp_sd, (count, len(result.vcp_mean)))
        items = rng.normal(
            result.vc_mean[item_slice], result.vc_sd[item_slice], (count, len(ITEMS))
        )
        for c in study.CONDITIONS:
            variance = np.exp(2 * log_scales[:, 0])
            if slope:
                variance += SLOPE[c] ** 2 * np.exp(2 * log_scales[:, 2])
            eta = betas @ grid[c].T + np.tile(items, (1, 3))
            integrated = (
                expit(eta[:, :, None] + np.sqrt(variance)[:, None, None] * nodes) @ weights
            )
            predictions[c][start:stop] = integrated.mean(axis=1)
    diff = 100 * (predictions["personal"] - predictions["lexical"])
    return {
        "standardized_probabilities": {c: interval(v) for c, v in predictions.items()},
        "personal_minus_lexical_percentage_points": interval(diff),
    }


def fit(data, *, slope=False, seed=42, draws=4000, fixed_prior_sd=2.0, log_sd_prior_sd=0.5):
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    if not all(np.isfinite(v) and v > 0 for v in (fixed_prior_sd, log_sd_prior_sd)):
        raise ValueError("Prior standard deviations must be finite and positive.")
    if type(draws) is not int or draws < 100 or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Use at least 100 posterior draws and a nonnegative 32-bit seed.")
    x, y, z, ident, groups, audit = prepare(data, slope)
    model = BinomialBayesMixedGLM(
        y,
        x,
        z,
        ident,
        fe_p=fixed_prior_sd,
        vcp_p=log_sd_prior_sd,
        fep_names=list(TERMS),
        vcp_names=groups,
    )
    result = model.fit_vb(
        fit_method="L-BFGS-B", minim_opts={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-5}, rng=seed
    )
    opt = result.optim_retvals
    arrays = (
        result.fe_mean,
        result.fe_sd,
        result.vc_mean,
        result.vc_sd,
        result.vcp_mean,
        result.vcp_sd,
    )
    if (
        not opt.success
        or not all(np.isfinite(a).all() for a in arrays)
        or any((a <= 0).any() for a in arrays[1::2])
    ):
        raise ValueError(
            f"Variational fit did not return a finite converged posterior: {opt.message}"
        )
    effect = standardized(result, audit["participants"], draws, seed, slope)
    if not all(
        np.isfinite([row["posterior_mean"], *row["credible_interval_95"]]).all()
        for row in [
            *effect["standardized_probabilities"].values(),
            effect["personal_minus_lexical_percentage_points"],
        ]
    ):
        raise ValueError("Nonfinite posterior predictions.")
    return {
        "model": "Bayesian Bernoulli logit, mean-field variational approximation",
        "design": audit,
        "fixed_prior_sd": fixed_prior_sd,
        "log_random_sd_prior_sd": log_sd_prior_sd,
        "independent_random_effects": groups,
        "seed": seed,
        "approximate_posterior_draws": draws,
        "optimizer": {
            "converged": bool(opt.success),
            "iterations": int(opt.nit),
            "max_abs_gradient": float(abs(opt.jac).max()),
        },
        "fixed_log_odds": {
            k: {"posterior_mean": float(b), "approximate_posterior_sd": float(s)}
            for k, b, s in zip(TERMS, result.fe_mean, result.fe_sd, strict=True)
        },
        "random_sd_posterior_median": dict(
            zip(groups, np.exp(result.vcp_mean).tolist(), strict=True)
        ),
        "versions": {lib: version(lib) for lib in ("statsmodels", "numpy", "scipy", "pandas")},
        **effect,
    }


def synthetic(folder, count, seed):
    """Generate adjudication files using a known data-generating process and the real allocation."""
    study.setup(folder, count, seed)
    key = study.read_csv(folder / "key.csv", study.KEY, "trial")
    sessions = study.read_csv(folder / "sessions.csv", study.DATES, "participant")
    responses = study.read_csv(folder / "responses.csv", study.RESPONSE, "trial")
    rng = np.random.default_rng(seed)
    intercept = {pid: rng.normal(0, 0.65) for pid in sessions}
    item = {label: rng.normal(0, 0.35) for label in ITEMS}
    slope = {pid: rng.normal(0, 0.3) for pid in sessions}
    for i, row in enumerate(sessions.values(), 1):
        row.update(
            initial_date="2026-01-01", delayed_date="2026-01-09" if i % 19 == 0 else "2026-01-08"
        )
    truth = {}
    for i, (trial, row) in enumerate(key.items(), 1):
        if i % 41 == 0:
            continue
        pid, c = row["participant"], row["condition"]
        eta = (
            0.1
            + intercept[pid]
            + item[row["set"], row["detail"]]
            + slope[pid] * SLOPE[c]
            + {"lexical": 0, "unaided": -0.25, "personal": 0.65}[c]
            + (int(row["period"]) - 1) * 0.1
            + {"A": 0, "B": 0.3, "C": -0.2}[row["set"]]
        )
        truth[trial] = int(rng.random() < expit(eta))
        responses[trial]["response"] = (
            row["criterion"] if truth[trial] else "Synthetic incorrect response"
        )
    for name, fields, values in (
        ("sessions", study.DATES, sessions),
        ("responses", study.RESPONSE, responses),
    ):
        with (folder / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(values.values())
    packets = folder.parent / "synthetic-scorers"
    study.blind(folder, packets, seed)
    # The second rater disagrees on every seventeenth collected trial.
    disagreements = {t for i, t in enumerate(truth, 1) if i % 17 == 0}
    for name in ("rater1", "rater2", "adjudicator"):
        path = packets / (name + ".csv")
        rows = study.read_csv(path, study.RATING, "trial")
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=study.RATING)
            writer.writeheader()
            for trial, row in rows.items():
                if name != "adjudicator" or trial in disagreements:
                    row["correct"] = int(
                        truth[trial] ^ (name == "rater2" and trial in disagreements)
                    )
                writer.writerow(row)
    return packets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for cmd in ("fit", "smoke"):
        p = sub.add_parser(cmd)
        if cmd == "fit":
            p.add_argument("folder", type=Path)
            p.add_argument("packets", type=Path)
            p.add_argument("--adjudicator", type=Path)
        else:
            p.add_argument("--participants", type=int, default=48)
        p.add_argument(
            "--participant-slope",
            action="store_true",
            help="independent participant slope for personal minus lexical",
        )
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--draws", type=int, default=4000)
        p.add_argument("--fixed-prior-sd", type=float, default=2)
        p.add_argument("--log-sd-prior-sd", type=float, default=0.5)
    args = parser.parse_args(argv)
    try:
        if args.mode == "smoke":
            with TemporaryDirectory() as temp:
                folder = Path(temp) / "invented"
                packets = synthetic(folder, args.participants, args.seed)
                data, flow = observations(folder, packets)
        else:
            data, flow = observations(args.folder, args.packets, args.adjudicator)
        result = fit(
            data,
            slope=args.participant_slope,
            draws=args.draws,
            seed=args.seed,
            fixed_prior_sd=args.fixed_prior_sd,
            log_sd_prior_sd=args.log_sd_prior_sd,
        )
        print(
            json.dumps(
                {
                    "input": "synthetic rehearsal"
                    if args.mode == "smoke"
                    else "collected study export",
                    "collection": flow,
                    **result,
                },
                indent=2,
                allow_nan=False,
            )
        )
    except (OSError, ValueError, ImportError, csv.Error) as exc:
        print(f"Mixed-model analysis error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
