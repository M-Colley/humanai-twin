"""Exercise interval withdrawal, source-bound feedback and both assistance purposes."""

import argparse
import json
import tempfile
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

from evaluate_workflow import PASSWORD, TRAIN_TIME, command, journey, write_day
from PIL import Image

from aitwin.capture import encode_episode, observation
from aitwin.episodes import segment
from aitwin.vault import Vault

GRANTS = ("recall", "create")
WINDOW = [
    "--since",
    TRAIN_TIME.isoformat(),
    "--before",
    (TRAIN_TIME + timedelta(seconds=10)).isoformat(),
]
KNOWN = {
    "left_overlap",
    "ends_at_since",
    "spans_window",
    "right_overlap",
    "point_at_since",
    "point_inside",
}
PAIRS = {
    "harbor": ("left_overlap", "right_overlap"),
    "orchard": ("outside_left", "starts_at_before"),
}


def at(offset):
    return (TRAIN_TIME + timedelta(seconds=offset)).isoformat()


def fixture(path):
    command(path, ["init"])
    manifest = write_day(path.parent, "lesson", 0)
    samples = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        samples.append(
            encode_episode(
                path.parent / item["image"], path.parent / item["audio"], visual_memory=True
            )
        )

    def group(description, start, end, layout=0):
        frames = [dict(samples[layout], occurred_at=at(t)) for t in (start, end)]
        (event,) = segment(frames)
        assert {"visual_memory", "rms_dbfs", "episode"} <= event["features"].keys()
        assert event["features"]["episode"]["last_sample_at"] == at(end)
        return dict(event, description=description, uses=list(GRANTS))

    rows = {
        "outside_left": group("Orchard with pear trees", -8, -1),
        "ends_at_since": group("Quayside pilings", -4, 0),
        "spans_window": group("An installation", -1, 11),
        "left_overlap": group("Harbor with masts", -2, 2),
        "right_overlap": group("Harbor with ripples", 8, 13, 1),
        "starts_at_before": group("Orchard with terraced rows", 10, 12, 1),
        "cleared_group": dict(group("Earlier puzzle", -25, -15), features={}),
    }
    for name, offset in (
        ("point_before", -1),
        ("point_at_since", 0),
        ("point_inside", 5),
        ("point_at_before", 10),
    ):
        rows[name] = observation("A field note", occurred_at=at(offset), uses=GRANTS)
    with Vault.open(path, PASSWORD) as vault:
        ids = dict(zip(rows, vault.add_many(rows.values()), strict=True))
    decisions = {}
    for query, roles in PAIRS.items():
        for purpose in GRANTS:
            options = ["--purpose", purpose]
            context = f"Review {query}"
            brief = journey(path, query, context, *options)["assistance"]
            pair = [r["source"]["id"] for r in brief["alternatives"]]
            assert set(pair) == {ids[role] for role in roles}
            winner = ids[roles[0]]
            result = journey(
                path, query, context, *options, "--teach", answers=(str(pair.index(winner) + 1),)
            )
            choice = result["comparison"]
            assert choice in feedback(result["assistance"])
            decisions[query, purpose] = choice
    return ids, decisions


def feedback(brief):
    return {item["comparison_id"] for row in brief["ranking"] for item in row["feedback"]}


def snapshot(path):
    with Vault.open(path, PASSWORD) as vault:
        revision, rows = vault.records_with_revision()
    return revision, {row["id"]: row for row in rows}


def live_checks(path, action, ids, choices):
    for query, roles in PAIRS.items():
        for purpose in GRANTS:
            allowed = query == "orchard" or action not in ("forget", purpose)
            wanted = {ids[role] for role in roles} if allowed else set()
            options = ["--purpose", purpose]
            png = path.with_name(f"{action}-{query}.png")
            if purpose == "create" and allowed:
                options.extend(["--output", str(png), "--size", "64", "--seed", "41"])
            result = journey(path, query, f"Review {query}", *options)
            brief = result["assistance"]
            assert set(brief["evidence_ids"]) == wanted, (action, query, purpose, brief)
            assert feedback(brief) == ({choices[query, purpose]} if query == "orchard" else set())
            if purpose == "create" and allowed:
                assert set(result["generation"]["evidence_ids"]) == wanted
                with Image.open(png) as image:
                    assert image.format == "PNG" and image.size == (64, 64)
                    image.verify()
            elif purpose == "create":
                try:
                    journey(path, query, f"Review {query}", *options, "--output", str(png))
                except RuntimeError as error:
                    assert "eligible" in str(error), error
                else:
                    raise AssertionError("An export with withdrawn visual evidence succeeded")
                assert not png.exists()


def verify_case(base, action, ids, choices):
    path = base.with_name(f"{action}.sqlite")
    command(base, ["backup", str(path)])
    selection = [
        "withdraw",
        *WINDOW,
        *(["--forget"] if action == "forget" else ["--revoke", action]),
    ]
    before, original = snapshot(path)
    preview = command(path, selection)
    known = {ids[role] for role in KNOWN}
    uncertain = {ids["cleared_group"]}
    assert preview["status"] == "preview" and preview["revision"] == before
    assert {r["id"] for r in preview["targets"]} == known
    assert {r["id"] for r in preview["uncertain"]} == uncertain
    assert snapshot(path) == (before, original)
    checks = {}
    if action == "recall":
        with Vault.open(path, PASSWORD) as second:
            late = second.add(observation("One additional note", occurred_at=at(3), uses=GRANTS))
        known.add(late)
        state = snapshot(path)
        try:
            command(path, [*selection, "--confirm", preview["confirmation"]])
        except RuntimeError as error:
            assert "Preview again" in str(error), error
            checks["stale_confirmation_rejected"] = True
        else:
            raise AssertionError("A stale confirmation changed the vault")
        assert snapshot(path) == state
        _, original = state
        fresh = command(path, selection)
        assert fresh["confirmation"] != preview["confirmation"]
        preview = fresh
    elif action == "forget":
        selection.extend(["--include", ids["cleared_group"]])
        fresh = command(path, selection)
        assert fresh["confirmation"] != preview["confirmation"]
        preview = fresh
        known.update(uncertain)
        uncertain.clear()
        checks["uncertain_group_explicitly_included"] = True

    assert {r["id"] for r in preview["targets"]} == known
    assert {r["id"] for r in preview["uncertain"]} == uncertain
    receipt = command(path, [*selection, "--confirm", preview["confirmation"]])
    dependent = {choices["harbor", purpose] for purpose in GRANTS}
    assert receipt["status"] == "applied" and set(receipt["changed_ids"]) == known
    assert set(receipt["removed_comparison_ids"]) == dependent
    assert set(receipt["unresolved_ids"]) == uncertain

    # Check the complete decrypted state after a new connection opens the committed vault.
    expected = deepcopy(original)
    for identifier in dependent:
        del expected[identifier]
    for identifier in known:
        if action == "forget":
            del expected[identifier]
        else:
            expected[identifier]["uses"].remove(action)
    assert snapshot(path)[1] == expected
    live_checks(path, action, ids, choices)
    return {
        "action": action,
        "changed_observations": len(known),
        "unresolved_groups": len(uncertain),
        "dependent_comparisons_removed": len(dependent),
        "unrelated_comparisons_retained": len(choices) - len(dependent),
        "unaffected_sources_verified_in_recall_and_generated_png": True,
        **checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="write the synthetic verification report as JSON"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="aitwin-withdrawal-") as temp:
        base = Path(temp) / "original.sqlite"
        ids, decisions = fixture(base)
        initial = snapshot(base)
        cases = [verify_case(base, action, ids, decisions) for action in (*GRANTS, "forget")]
        assert snapshot(base) == initial
    report = {
        "window": {"since": at(0), "before": at(10)},
        "initial_observations": len(ids),
        "initial_comparisons": len(decisions),
        "independent_original_unchanged": True,
        "definite_roles": sorted(KNOWN),
        "cases": cases,
    }
    serialized = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
