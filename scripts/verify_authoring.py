"""Rehearse matched authoring, owner release and blind judging using synthetic choices."""

import argparse
import hashlib
import io
import json
import tempfile
from collections import Counter
from contextlib import redirect_stderr
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import study_authoring
from PIL import Image, ImageDraw

from aitwin.authoring_packet import read_packet
from aitwin.authoring_protocol import CSI_FACTORS
from aitwin.authoring_session import AuthoringSession
from aitwin.capture import observation
from aitwin.preferences import comparison
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual
from aitwin.workflow import LiveTwin

BRIEFS = (
    "Design an original poster about a forest path.",
    "Design an original poster about a forest stream.",
)
CUES = ("rocky path", "broad stream")
CONTEXT = "nature posters"
APPARATUS = "procedural-rehearsal"
SEED = 812


def _feature(index):
    with Image.new("RGB", (48, 48), ("forestgreen", "steelblue")[index]) as image:
        draw = ImageDraw.Draw(image)
        for offset in range(0, 48, 8):
            coordinates = (offset, 0, offset + 2, 47) if index else (0, offset, 47, offset + 2)
            draw.rectangle(coordinates, fill="white")
        return encode_visual(image)


def _cli(*parts, private=False, expect=0):
    with patch(
        "study_authoring.getpass.getpass",
        side_effect=["owner", "study"] if private else AssertionError("Unexpected vault access"),
    ):
        error = io.StringIO()
        with redirect_stderr(error):
            result = study_authoring.main([str(value) for value in parts])
    if result != expect:
        raise AssertionError(f"{parts[0]} exited with {result}. {error.getvalue()}")


def _run_trial(root, index):
    owner = root / "owner.vault"
    journal_file = root / "study.vault"
    contribution = root / "contribution.zip"
    key = root / "facilitator.json"
    root.mkdir()
    with Vault.create(owner, "owner") as source, Vault.create(journal_file, "study") as journal:
        live = LiveTwin(source)
        for cue in CUES:
            ids = source.add_many(
                observation(
                    cue,
                    modality="image",
                    uses=["create", "recall"],
                    features={"visual_memory": _feature(style)},
                )
                for style in (0, 1)
            )
            offer = live.current().assist(cue, CONTEXT)
            if len(offer["alternatives"]) != 2:
                raise AssertionError("The synthetic trainer must offer both visual patterns.")
            comparison(source, offer, ids[index % 2])
        original_revision = source.revision()
        session = AuthoringSession.prepare(
            source,
            journal,
            briefs=BRIEFS,
            retrieval_cues=CUES,
            context=CONTEXT,
            index=index,
            seed=SEED,
            duration_seconds=30,
            attempt_limit=2,
            size=128,
            limit=2,
            apparatus=APPARATUS,
        )
        for _ in range(2):
            session.start()
            session.render(
                "A geometric layout in the manner of a print cutout.", apparatus=APPARATUS
            )
            session.render("Use a quiet composition and simple shapes.", apparatus=APPARATUS)
            session.finish(2, intention="Create a quiet composition for a nature poster.")
            session.survey(intention_fit=5)
        session = AuthoringSession.open(source, journal)
        pairs = [[left, right, left] for left, right in combinations(CSI_FACTORS, 2)]
        ratings = dict.fromkeys(CSI_FACTORS, [5, 5])
        session.record_csi(pairs, ratings, ratings)
        session.consent([1] if index == 3 else [1, 2])
        checks = {
            "owner_vault_revision_preserved": source.revision() == original_revision,
            "paired_attempt_seeds": (
                len(
                    {
                        tuple(attempt["seed"] for attempt in block["attempts"])
                        for block in journal.get(session.identifier)["blocks"]
                    }
                )
                == 1
            ),
        }
        score = [
            (block["brief"], block["condition"])
            for block in journal.get(session.identifier)["blocks"]
        ]
    _cli("release", "--source", owner, "--journal", journal_file, contribution, key, private=True)
    files = read_packet(contribution)
    checks["participant_controls_each_release"] = len(files) == (1 if index == 3 else 2)
    checks["owner_key_omits_private_prompt_and_ratings"] = all(
        text not in key.read_text(encoding="utf-8")
        for text in ("quiet composition", "csi_ratings", "evidence_ids", "source_revision")
    )
    # Withdrawing a source use stops fresh release from this session.
    with Vault.open(owner, "owner") as source:
        source.withdraw([source.records()[0]["id"]], revision=source.revision(), use="create")
    blocked = root / "blocked.zip"
    blocked_key = root / "blocked.json"
    _cli(
        "release",
        "--source",
        owner,
        "--journal",
        journal_file,
        blocked,
        blocked_key,
        private=True,
        expect=1,
    )
    checks["source_withdrawal_blocks_new_release"] = (
        not blocked.exists() and not blocked_key.exists()
    )
    return contribution, key, score, checks


def rehearse(root):
    trials = [_run_trial(root / str(i), i) for i in range(4)]
    contributions, keys, assignments, owner_checks = zip(*trials, strict=True)
    judge_path = root / "judge.zip"
    _cli("pack", judge_path, *contributions)
    packet = read_packet(judge_path)
    ratings_path = root / "ratings.json"
    ratings_path.write_text(
        json.dumps(
            [
                {"artifact": artifact, "creativity": 4, "sha256": item["sha256"]}
                for artifact, item in packet.items()
            ]
        ),
        encoding="utf-8",
    )
    decoded_path = root / "decoded.json"
    _cli("decode", judge_path, ratings_path, decoded_path, *keys)
    rows = json.loads(decoded_path.read_text(encoding="utf-8"))
    checks = {
        "four_distinct_crossed_sequences": len({tuple(order) for order in assignments}) == 4,
        "both_conditions_balanced_per_period_and_brief": all(
            count == 2
            for count in Counter(
                (period, cond) for order in assignments for period, (_, cond) in enumerate(order)
            ).values()
        )
        and all(
            count == 2
            for count in Counter(pair for order in assignments for pair in order).values()
        ),
        "pack_projects_only_blind_fields": all(
            set(item) == {"brief", "png", "sha256"} and item["brief"] in BRIEFS
            for item in packet.values()
        ),
        "approved_png_digests_survive_aggregation": len(packet) == 7
        and all(
            item["sha256"] == hashlib.sha256(item["png"]).hexdigest() for item in packet.values()
        )
        and {key: item["sha256"] for key, item in packet.items()}
        == {
            key: item["sha256"]
            for path in contributions
            for key, item in read_packet(path).items()
        },
        "verified_judge_scores_join_privately": len(rows) == 7
        and all(
            row["creativity"] == 4 and row["condition"] in ("feedback", "baseline")
            for row in rows
        ),
    }
    failures = [name for name, value in checks.items() if not value]
    failures.extend(
        f"owner_{index}:{name}"
        for index, trial in enumerate(owner_checks)
        for name, value in trial.items()
        if not value
    )
    return {
        "protocol": "synthetic-matched-authoring-rehearsal-v1",
        "owners": len(owner_checks),
        "released_finals": len(packet),
        "checks_passed": len(checks) + sum(map(len, owner_checks)) - len(failures),
        "failures": failures,
        "checks": checks,
        "owner_checks": owner_checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="aitwin-authoring-rehearsal-") as scratch:
        report = rehearse(Path(scratch))
    body = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(body, encoding="utf-8")
    else:
        print(body, end="")
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
