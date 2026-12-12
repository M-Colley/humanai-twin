"""Allocate study blocks, prepare blinded ratings, and analyze paired delayed recall."""

import argparse
import csv
import hashlib
import json
import random
import secrets
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from uuid import UUID

import numpy as np

CONDITIONS = ("unaided", "lexical", "personal")
# Synthetic matched cards. All cards share four factual attributes.
EXHIBITS = (
    ("A", "survey box", "ruler", "circle", "green", "three"),
    ("B", "map case", "compass", "triangle", "blue", "two"),
    ("C", "sample tray", "magnifier", "square", "amber", "four"),
)
CUES = ("What shape was the badge", "What color was the cord", "How many notches were there")
KEY = ("trial", "participant", "period", "condition", "set", "detail", "cue", "criterion")
RESPONSE = ("trial", "participant", "cue", "response")
RATING = ("trial", "cue", "criterion", "response", "correct", "unsupported_notes")
DATES = ("participant", "initial_date", "delayed_date")
_ASSISTED = ("lexical", "personal")
_PRESENTATION_KEY = {"participant", "phase", "item"}
_INITIAL_AUDIT = {"condition", "set", "evidence_ids"}
_ASSISTED_AUDIT = {"weight", "limit", "revision", "eligible", "rated"}


def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path, fields, key):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(fields):
            raise ValueError(f"Unexpected columns in {path}")
        rows = {}
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values() or not row[key] or row[key] in rows:
                raise ValueError(f"Missing field or invalid {key} at {path}:{line}")
            rows[row[key]] = row
        return rows


def allocations(count, seed):
    """Balance six orders, period and condition/set pairings in each complete block."""
    if count < 1:
        raise ValueError("Choose at least one participant.")
    rng = random.Random(seed)
    designs = []
    generated = 0
    while generated < count:
        # Six blocks cross all 36 possible pairs of condition and exhibit order.
        if not designs:
            designs = [(shift, sign) for shift in range(3) for sign in (-1, 1)]
            rng.shuffle(designs)
        shift, sign = designs.pop()
        rows = [(offset, step) for offset in range(3) for step in (-1, 1)]
        rng.shuffle(rows)
        for offset, step in rows:
            yield [
                (
                    CONDITIONS[(offset + step * period) % 3],
                    (shift + sign * (step * period - offset)) % 3,
                )
                for period in range(3)
            ]
            generated += 1
            if generated == count:
                return


def setup(folder, count, seed):
    if count < 1:
        raise ValueError("Choose at least one participant.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    schedule, key, sessions, responses = [], [], [], []
    for slot, assignment in enumerate(allocations(count, seed), 1):
        pid = secrets.token_hex(12)
        sessions.append({"participant": pid})
        trials = []
        for period, (condition, exhibit) in enumerate(assignment, 1):
            name, title, tool, shape, color, number = EXHIBITS[exhibit]
            block = {"participant": pid, "period": period, "condition": condition, "set": name}
            schedule.append({"slot": slot, **block})
            for detail, (question, answer) in enumerate(zip(CUES, (shape, color, number)), 1):
                cue = f"{question} on the {title}?"
                trial = secrets.token_hex(12)
                key.append(
                    {"trial": trial, **block, "detail": detail, "cue": cue, "criterion": answer}
                )
                trials.append({"trial": trial, "participant": pid, "cue": cue})
        # Mix all delayed items independently of their initial condition sequence.
        random.Random(f"{seed}/delayed/{slot}").shuffle(trials)
        responses.extend(trials)
    write_csv(folder / "key.csv", KEY, key)
    write_csv(folder / "responses.csv", RESPONSE, responses)
    write_csv(folder / "sessions.csv", DATES, sessions)
    write_csv(
        folder / "schedule.csv",
        (
            "slot",
            "participant",
            "period",
            "condition",
            "set",
            "immediate_response",
            "confidence_pct",
            "response_seconds",
        ),
        schedule,
    )
    exhibits = []
    for name, title, tool, shape, color, number in EXHIBITS:
        exhibits.append(
            {
                "set": name,
                "display_card": f"The {title} has a {shape} badge and a {color} cord.",
                "field_note": f"The {title} contains a {tool}. The edge of the {title} has {number} notches.",
                "immediate_cue": f"Which tool did the {title} contain?",
                "immediate_key": tool,
            }
        )
    write_csv(
        folder / "exhibits.csv",
        ("set", "display_card", "field_note", "immediate_cue", "immediate_key"),
        exhibits,
    )
    (folder / "design.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "planned_participants": count,
                "design_version": 1,
                "key_sha256": hashlib.sha256((folder / "key.csv").read_bytes()).hexdigest(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def collection(folder):
    key = read_csv(folder / "key.csv", KEY, "trial")
    sessions = read_csv(folder / "sessions.csv", DATES, "participant")
    design = json.loads((folder / "design.json").read_text(encoding="utf-8"))
    if hashlib.sha256((folder / "key.csv").read_bytes()).hexdigest() != design["key_sha256"]:
        raise ValueError("The private assignment and scoring key changed after allocation.")
    if len(sessions) != design["planned_participants"] or len(key) != len(CONDITIONS) * len(
        CUES
    ) * len(sessions):
        raise ValueError("Planned sessions or reserved details are missing from the private key.")
    assignments = Counter(
        (row["participant"], row["condition"], row["detail"]) for row in key.values()
    )
    expected = {
        (pid, cond, str(d))
        for pid in sessions
        for cond in CONDITIONS
        for d in range(1, len(CUES) + 1)
    }
    if set(assignments) != expected or set(assignments.values()) != {1}:
        raise ValueError(
            "The private key must assign three unique reserved details per condition."
        )
    responses = read_csv(folder / "responses.csv", RESPONSE, "trial")
    if responses.keys() - key.keys():
        raise ValueError("An unknown trial appears in the response file.")
    collected = {}
    for trial, entry in responses.items():
        row = key[trial]
        if any(entry[field] != row[field] for field in ("participant", "cue")):
            raise ValueError(f"Response identifiers or cue changed for {trial}")
        if entry["response"].strip():
            collected[trial] = {
                "trial": trial,
                "cue": row["cue"],
                "criterion": row["criterion"],
                "response": entry["response"],
            }
    return key, sessions, collected


def blind(folder, destination, seed):
    _, _, collected = collection(folder)
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    for scorer in ("rater1", "rater2", "adjudicator"):
        rows = list(collected.values())
        random.Random(f"{seed}/{scorer}").shuffle(rows)
        write_csv(destination / f"{scorer}.csv", RATING, rows)


def ratings(path, collected):
    rows = read_csv(path, RATING, "trial")
    result = {}
    for trial, row in rows.items():
        if trial not in collected or any(row[k] != v for k, v in collected[trial].items()):
            raise ValueError(
                f"Response or scoring key differs from collection for {trial} in {path}"
            )
        value = row["correct"].strip()
        if value not in {"", "0", "1"}:
            raise ValueError(f"Use 0, 1 or blank for {trial} in {path}")
        if value:
            result[trial] = int(value)
    return result


def day_status(row):
    initial = date.fromisoformat(row["initial_date"]) if row["initial_date"] else None
    delayed = date.fromisoformat(row["delayed_date"]) if row["delayed_date"] else None
    if initial is None or delayed is None:
        return "timing_missing"
    delay = (delayed - initial).days
    if delay < 0:
        raise ValueError("A follow-up date precedes the initial date.")
    return "day7" if delay == 7 else "outside_day7"


def disagreements(folder, packets, destination, seed):
    """Deliver only disagreements, blinded to both prior grades and condition."""
    _, _, collected = collection(folder)
    first = ratings(packets / "rater1.csv", collected)
    second = ratings(packets / "rater2.csv", collected)
    rows = [
        row
        for trial, row in collected.items()
        if trial in first and trial in second and first[trial] != second[trial]
    ]
    random.Random(seed).shuffle(rows)
    write_csv(destination, RATING, rows)


def adjudicated(collected, packets, adjudicator=None):
    """Resolve two blinded ratings and apply the independent adjudicator only to disagreements."""
    left = ratings(packets / "rater1.csv", collected)
    right = ratings(packets / "rater2.csv", collected)
    third = ratings(adjudicator or packets / "adjudicator.csv", collected)
    agreement = dict(doubly_scored=0, agreed=0, adjudicated=0, awaiting_adjudication=0)
    resolved = {}
    for trial in collected:
        if trial not in left or trial not in right:
            continue
        agreement["doubly_scored"] += 1
        if left[trial] == right[trial]:
            resolved[trial] = left[trial]
            agreement["agreed"] += 1
        elif trial in third:
            resolved[trial] = third[trial]
            agreement["adjudicated"] += 1
        else:
            agreement["awaiting_adjudication"] += 1
    return resolved, agreement


def _unique_audit_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("A presentation field is duplicated.")
    return fields


def _record_id(value):
    try:
        return type(value) is str and str(UUID(value)) == value
    except ValueError:
        return False


def _presentation_revisions(source, key):
    """Validate private session exports and retain revision sets for assisted trials."""
    blocks = {
        (row["participant"], row["period"], row["condition"], row["set"]) for row in key.values()
    }
    by_period = {
        (pid, period): (condition, exhibit) for pid, period, condition, exhibit in blocks
    }
    if len(blocks) != len(by_period) or any(
        period not in {"1", "2", "3"} or exhibit not in {row[0] for row in EXHIBITS}
        for _, period, _, exhibit in blocks
    ):
        raise ValueError("The private key must identify one allocated exhibit per period.")

    revisions = defaultdict(set)
    budgets, corpus = {}, {}
    for number, line in enumerate(source, 1):
        try:
            entry = json.loads(line, object_pairs_hook=_unique_audit_fields)
            if not isinstance(entry, dict) or any(
                type(entry.get(field)) is not str or not entry[field]
                for field in _PRESENTATION_KEY
            ):
                raise ValueError
            pid, phase, item = (entry[field] for field in ("participant", "phase", "item"))
            if phase == "delayed":
                if set(entry) != _PRESENTATION_KEY or key.get(item, {}).get("participant") != pid:
                    raise ValueError
                continue
            if phase != "initial" or by_period.get((pid, item)) != (
                entry.get("condition"),
                entry.get("set"),
            ):
                raise ValueError
            condition = entry["condition"]
            expected = _PRESENTATION_KEY | _INITIAL_AUDIT
            if condition == "unaided":
                if set(entry) != expected or entry["evidence_ids"] != []:
                    raise ValueError
                continue
            if set(entry) != expected | _ASSISTED_AUDIT:
                raise ValueError
            weight, limit, revision, eligible, rated, evidence = (
                entry[field]
                for field in ("weight", "limit", "revision", "eligible", "rated", "evidence_ids")
            )
            if (
                type(weight) not in (float, int)
                or weight != (0.25 if condition == "personal" else 0.0)
                or type(revision) is not str
                or len(revision) != 64
                or any(char not in "0123456789abcdef" for char in revision)
                or any(type(value) is not int for value in (limit, eligible, rated))
                or not (limit >= 1 and 0 <= rated <= eligible)
                or type(evidence) is not list
                or len(evidence) > min(limit, eligible)
                or not all(_record_id(value) for value in evidence)
                or len(evidence) != len(set(evidence))
                or budgets.setdefault(pid, limit) != limit
                or corpus.setdefault((pid, revision), (eligible, rated)) != (eligible, rated)
            ):
                raise ValueError
            revisions[pid, condition].add(revision)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid private presentation record at evidence.jsonl:{number}."
            ) from exc
    return revisions


def _presentation_summary(folder, key, pairs):
    try:
        source = (folder / "evidence.jsonl").open(encoding="utf-8")
    except FileNotFoundError:
        return None
    with source:
        revisions = _presentation_revisions(source, key)
    matched, varied, missing = [], 0, 0
    for pid, (lexical, personal) in pairs.items():
        left, right = (revisions[pid, condition] for condition in _ASSISTED)
        if not left or not right:
            missing += 1
        elif len(left | right) != 1:
            varied += 1
        else:
            matched.append(100 * (personal - lexical))
    return {
        "matched_revision_pairs": len(matched),
        "varied_revision_pairs": varied,
        "missing_evidence_pairs": missing,
        "matched_revision_effect_pp": float(np.mean(matched)) if matched else None,
    }


def analyze(folder, packets, seed, samples, adjudicator=None):
    if samples < 2:
        raise ValueError("Use at least two bootstrap replicates.")
    key, sessions, collected = collection(folder)
    resolved, agreement = adjudicated(collected, packets, adjudicator)
    locations = {pid: day_status(row) for pid, row in sessions.items()}
    totals = {
        cond: dict(planned=0, answered=0, resolved=0, day7_resolved=0, day7_correct=0)
        for cond in CONDITIONS
    }
    scores = defaultdict(list)
    for trial, row in key.items():
        pid, cond = row["participant"], row["condition"]
        count = totals[cond]
        count["planned"] += 1
        count["answered"] += int(trial in collected)
        if trial not in resolved:
            continue
        score = resolved[trial]
        count["resolved"] += 1
        if locations[pid] == "day7":
            count["day7_resolved"] += 1
            count["day7_correct"] += score
            scores[pid, cond].append(score)
    pairs = {}
    exclusion = Counter()
    for pid, timing in locations.items():
        if timing != "day7":
            exclusion[timing] += 1
            continue
        missing = [cond for cond in _ASSISTED if len(scores[pid, cond]) != len(CUES)]
        if missing:
            exclusion["incomplete_" + "_and_".join(missing)] += 1
            continue
        pairs[pid] = [np.mean(scores[pid, cond]) for cond in _ASSISTED]
    primary = {
        "complete_pairs": len(pairs),
        "excluded": dict(exclusion),
        "lexical_mean": None,
        "personal_mean": None,
        "effect_pp": None,
        "percentile_95_ci_pp": None,
        "bootstrap_seed": seed,
        "bootstrap_replicates": samples,
    }
    if pairs:
        data = np.asarray(list(pairs.values()))
        differences = 100 * (data[:, 1] - data[:, 0])
        primary.update(
            lexical_mean=float(data[:, 0].mean()),
            personal_mean=float(data[:, 1].mean()),
            effect_pp=float(differences.mean()),
        )
        if len(pairs) >= 2:
            rng = np.random.default_rng(seed)
            boot = [rng.choice(differences, size=len(pairs)).mean() for _ in range(samples)]
            primary["percentile_95_ci_pp"] = np.quantile(boot, [0.025, 0.975]).tolist()
    result = {
        "scheduled": len(sessions),
        "initial_date_recorded": sum(bool(row["initial_date"]) for row in sessions.values()),
        "followup_date_recorded": sum(bool(row["delayed_date"]) for row in sessions.values()),
        "session_timing": dict(Counter(locations.values())),
        "details": totals,
        "independent_ratings": agreement,
        "personal_minus_lexical": primary,
    }
    presentations = _presentation_summary(folder, key, pairs)
    if presentations is not None:
        result["assisted_revision_check"] = presentations
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    setup_cmd = commands.add_parser("setup", help="write a new private facilitator directory")
    setup_cmd.add_argument("folder", type=Path)
    setup_cmd.add_argument("--participants", type=int, required=True)
    setup_cmd.add_argument("--seed", type=int, required=True)
    blind_cmd = commands.add_parser(
        "blind", help="prepare new scoring sheets for collected answers"
    )
    blind_cmd.add_argument("folder", type=Path)
    blind_cmd.add_argument("packets", type=Path)
    blind_cmd.add_argument("--seed", type=int, default=17)
    adjudicate = commands.add_parser(
        "disagreements", help="write only discrepant trial responses for blinded adjudication"
    )
    adjudicate.add_argument("folder", type=Path)
    adjudicate.add_argument("packets", type=Path)
    adjudicate.add_argument("destination", type=Path)
    adjudicate.add_argument("--seed", type=int, default=31)
    report = commands.add_parser("analyze", help="summarize the paired seven-day outcome as JSON")
    report.add_argument("folder", type=Path)
    report.add_argument("packets", type=Path)
    report.add_argument("--seed", type=int, default=42)
    report.add_argument("--samples", type=int, default=10000)
    report.add_argument("--adjudicator", type=Path, help="completed separate discrepancy packet")
    args = parser.parse_args(argv)
    try:
        if args.action == "setup":
            setup(args.folder, args.participants, args.seed)
        elif args.action == "blind":
            blind(args.folder, args.packets, args.seed)
        elif args.action == "disagreements":
            disagreements(args.folder, args.packets, args.destination, args.seed)
        else:
            print(
                json.dumps(
                    analyze(args.folder, args.packets, args.seed, args.samples, args.adjudicator),
                    indent=2,
                )
            )
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Study error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
