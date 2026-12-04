"""Run the fixed synthetic benchmark. Exit nonzero on a regression."""

import argparse
import hashlib
import itertools
import json
import platform
import tempfile
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from aitwin.model import PersonalModel, render_scene
from aitwin.semantic import MiniLMEncoder
from aitwin.vault import Vault

DATASET = Path(__file__).resolve().parents[1] / "research" / "experiences.json"


def observations(data, owner):
    records = []
    for phase, date in (("histories", "history_date"), ("unrated", "observation_date")):
        for row in data[phase]:
            reaction = "unspecified"
            if phase == "histories":
                reaction = "positive" if row["key"] in owner["positive"] else "negative"
            records.append(
                {
                    "id": f"{owner['id']}.{row['key']}",
                    "description": row["description"],
                    "modality": row["modality"],
                    "tags": row.get("tags", []),
                    "occurred_at": data[date],
                    "uses": ["recall", "create"],
                    "reaction": reaction,
                }
            )
    return records


def lifecycle(data, owner, directory, checks, encoder):
    word = owner["late_word"]
    record = {
        "description": f"The exhibit featured a {word}.",
        "modality": "note",
        "occurred_at": data["arrival_date"],
        "tags": [],
        "reaction": "positive",
        "uses": ["recall", "create"],
    }
    path = directory / f"{owner['id']}.sqlite"
    with Vault.create(path, "synthetic-benchmark-access") as vault:
        for item in observations(data, owner):
            vault.add({k: v for k, v in item.items() if k != "id"})
        initial_records = vault.records()
        earlier = PersonalModel(initial_records)
        checks["before_arrival"].append(
            not earlier.recall(word) and not earlier.brief(word)["evidence_ids"]
        )
        uid = vault.add(record)
        later = PersonalModel(vault.records())
        checks["after_arrival"].append(
            [r["id"] for r in later.recall(word)] == [uid]
            and later.brief(word)["evidence_ids"] == [uid]
        )
        for other in data["owners"]:
            if other != owner:
                foreign = other["late_word"]
                checks["foreign_owner_abstention"].append(
                    not later.recall(foreign) and not later.brief(foreign)["evidence_ids"]
                )
        vault.replace(uid, {**record, "uses": ["recall"]})
        restricted = PersonalModel(vault.records())
        checks["creation_revoked"].append(
            [r["id"] for r in restricted.recall(word)] == [uid]
            and not restricted.brief(word)["evidence_ids"]
        )
        if encoder is not None:
            sem_earlier = PersonalModel(initial_records, semantic_model=encoder)
            sem_restricted = PersonalModel(vault.records(), semantic_model=encoder)
            checks["semantic_permission_rebuild"].append(
                sem_earlier.brief(word) == sem_restricted.brief(word)
            )
        vault.forget(uid)
    with Vault.open(path, "synthetic-benchmark-access") as vault:
        final = PersonalModel(vault.records())
        checks["forgotten_after_reopen"].append(
            not final.recall(word) and not final.brief(word)["evidence_ids"]
        )
        if encoder is not None:
            sem_final = PersonalModel(vault.records(), semantic_model=encoder)
            checks["semantic_deleted_state_restored"].append(
                sem_final.recall(word) == sem_earlier.recall(word)
                and sem_final.brief(word) == sem_earlier.brief(word)
            )


def evaluate(data, directory, encoder=None):
    checks = defaultdict(list)
    rankings, frames = [], []
    for owner in data["owners"]:
        records = observations(data, owner)
        by_id = {r["id"]: r for r in records}
        model = PersonalModel(records)
        semantic = PersonalModel(records, semantic_model=encoder) if encoder is not None else None
        # This ablation keeps the encoder, IDF, data, tie policy and uses fixed.
        lexical = PersonalModel(records, preference_weight=0.0)
        for cue, key in zip(data["cues"], owner["targets"], strict=True):
            expected = owner["id"] + "." + key
            result = model.recall(cue, limit=1)[0]["id"]
            baseline = lexical.recall(cue, limit=1)[0]["id"]
            checks["personal_top1"].append(result == expected)
            checks["lexical_top1"].append(baseline == expected)
            if semantic is not None:
                sem_hits = semantic.recall(cue, limit=1)
                checks["semantic_top1"].append(bool(sem_hits) and sem_hits[0]["id"] == expected)
            brief = model.brief(cue, limit=1)
            evidence = brief["evidence"]
            checks["citation_and_text_match"].append(
                len(evidence) == 1
                and brief["evidence_ids"] == [evidence[0]["id"]]
                and evidence[0]["id"] in by_id
                and evidence[0]["description"] == by_id[evidence[0]["id"]]["description"]
                and brief["text"] == f"[{evidence[0]['id']}] {evidence[0]['description']}"
                and set(brief["scene"]["sources"].values()) <= set(brief["evidence_ids"])
            )
            rankings.append(
                {
                    "owner": owner["id"],
                    "cue": cue,
                    "expected": expected,
                    "personal": result,
                    "lexical": baseline,
                }
            )
            if cue == "forest stream":
                image = render_scene(brief, directory / f"{owner['id']}.png")
                frames.append((key, hashlib.sha256(image.read_bytes()).digest()))
        for cue in data["empty_queries"]:
            checks["unseen_topic_abstention"].append(
                not model.recall(cue) and not model.brief(cue)["evidence_ids"]
            )
            if semantic is not None:
                checks["semantic_unseen_topic_abstention"].append(
                    not semantic.recall(cue) and not semantic.brief(cue)["evidence_ids"]
                )
        for probe in data["challenge"]:
            relevant = {owner["id"] + "." + key for key in probe["candidate_keys"]}
            for name, retriever in (("", model), ("semantic_", semantic)):
                if retriever is None:
                    continue
                hits = retriever.recall(probe["query"])
                ok = (
                    not hits
                    if probe["outcome"] == "abstain"
                    else any(h["id"] in relevant for h in hits)
                )
                checks[name + "challenge_" + probe["outcome"]].append(ok)
        lifecycle(data, owner, directory, checks, encoder)
    for (key_a, frame_a), (key_b, frame_b) in itertools.combinations(frames, 2):
        checks["image_pair_agreement"].append((frame_a == frame_b) == (key_a == key_b))
    return (
        {k: {"passed": sum(scores), "total": len(scores)} for k, scores in checks.items()},
        rankings,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="Include per-query predictions.")
    parser.add_argument("--semantic-model", type=Path, help="Local all-MiniLM-L6-v2 directory.")
    args = parser.parse_args()
    raw = DATASET.read_bytes()
    data = json.loads(raw)
    encoder = MiniLMEncoder(args.semantic_model) if args.semantic_model else None
    with tempfile.TemporaryDirectory(prefix="aitwin-synthetic-") as folder:
        metrics, predictions = evaluate(data, Path(folder), encoder)
    report = {
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            **{
                name: version(name)
                for name in ("scikit-learn", "numpy", "Pillow", "cryptography")
            },
        },
        "metrics": metrics,
    }
    if args.details:
        report["predictions"] = predictions
    if encoder is not None:
        report["semantic"] = {
            "threshold": 0.4,
            "onnxruntime": version("onnxruntime"),
            "tokenizers": version("tokenizers"),
            "checkpoint": {
                name: hashlib.sha256((args.semantic_model / name).read_bytes()).hexdigest()
                for name in ("onnx/model.onnx", "tokenizer.json")
            },
        }
    print(json.dumps(report, indent=2))
    exploratory = {
        "lexical_top1",
        "challenge_abstain",
        "challenge_retrieve",
        "semantic_top1",
        "semantic_unseen_topic_abstention",
        "semantic_challenge_abstain",
        "semantic_challenge_retrieve",
    }
    return int(
        any(
            score["passed"] != score["total"]
            for key, score in metrics.items()
            if key not in exploratory
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
