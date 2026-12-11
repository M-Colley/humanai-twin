"""Compare separate MiniLM sessions against v0.8.0 on identical synthetic vaults.

Provision the pinned checkpoint with ``scripts/prepare_models.py``. Run the
benchmark with ``uv run --extra semantic python scripts/benchmark_semantic_reopen.py
--semantic-model .models/semantic`` from a clone with the v0.8.0 tag. Each timing
starts inside a fresh process and excludes imports, fixture creation and edits.
"""

import argparse
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from hashlib import file_digest
from importlib.metadata import version
from math import isclose
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from aitwin.capture import observation
from aitwin.vault import Vault
from aitwin.workflow import LiveTwin

ROOT = Path(__file__).resolve().parents[1]
PASSWORD = "synthetic semantic reopen benchmark"
ACTIVITY = "remembering local walks"
START = datetime(2026, 1, 1, tzinfo=UTC)
ORIGINAL = "Hollowford marker at the stream in a birch forest"
CORRECTED = "Blackstone sign at the stream in a birch forest"
WITHHELD = "Oakbright keys near the stream in a birch forest"
PHASES = ("first_fit", "reopened", "edited_then_reopened")
PAGE_OBSERVATIONS = 128
GRANTS = (("recall", "create"), ("recall",), ("recall", "create"), (), ("recall", "create"))
SCENARIOS = (
    ("birch forest", "Late afternoon light fell onto the stream beside a mossy bridge."),
    ("harbour", "A bell rang on a fishing boat as the crew pulled it toward the quay."),
    ("market", "A vendor stacked blue crates beside baskets of apples and pears."),
    ("gallery", "The sculpture under the high window cast a narrow shadow on the wall."),
    ("workshop", "The potter shaped wet clay while the kiln cooled by the door."),
    ("station", "The train rounded the bend and stopped next to a crowded platform."),
    ("courtyard", "A gardener watered wildflowers growing beneath a stone wall."),
    ("school performance", "A pianist rehearsed the melody while the singers found their parts."),
)


def git(*args):
    return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()


def walk(index):
    place, caption = SCENARIOS[index % len(SCENARIOS)]
    return observation(
        f"Walk {index} near the {place}. {caption}",
        modality=("image", "audio", "episode", "note")[index % 4],
        occurred_at=(START + timedelta(minutes=index)).isoformat(),
        tags=[place],
        uses=GRANTS[index % len(GRANTS)],
        reaction=("unspecified", "positive", "neutral", "negative")[index % 4],
    )


def fixture(path, count):
    with Vault.create(path, PASSWORD) as vault:
        for offset in range(0, count - 2, 512):
            vault.add_many(walk(i) for i in range(offset, min(count - 2, offset + 512)))
        return vault.add_many(
            [
                observation(ORIGINAL, occurred_at=START.isoformat(), uses=("recall", "create")),
                observation(WITHHELD, occurred_at=START.isoformat()),
            ]
        )


def milliseconds(since):
    return (perf_counter() - since) * 1000


def measure(path, model, phase, probe, withheld):
    edited = phase == PHASES[-1]
    if edited:
        with Vault.open(path, PASSWORD) as vault:
            replacement = observation(CORRECTED, occurred_at=START.isoformat(), uses=("recall",))
            vault.replace(probe, replacement)
    timings, encoded = {}, []
    started = perf_counter()
    with Vault.open(path, PASSWORD) as vault:
        timings["unlock_authenticate_ms"] = milliseconds(started)
        read_records = vault.records_with_revision

        def counted_read():
            t0 = perf_counter()
            result = read_records()
            timings["read_records_ms"] = milliseconds(t0)
            return result

        vault.records_with_revision = counted_read
        t0 = perf_counter()
        live = LiveTwin(vault, semantic_model=model)
        timings["encoder_startup_ms"] = milliseconds(t0)
        encoder = live.options["semantic_model"]
        original_encode = encoder.encode
        timings["fit_encoder_ms"] = 0.0

        def counted_encode(documents):
            encoded.extend(documents)
            t0 = perf_counter()
            vectors = original_encode(documents)
            timings["fit_encoder_ms"] += milliseconds(t0)
            return vectors

        encoder.encode = counted_encode
        t0 = perf_counter()
        twin = live.current()
        timings["fit_excluding_read_ms"] = milliseconds(t0) - timings["read_records_ms"]
        timings["fit_encoded_documents"] = len(encoded)
        encoder.encode = original_encode

        cue = CORRECTED if edited else ORIGINAL
        answers = {}
        for purpose in ("recall", "create"):
            t0 = perf_counter()
            response = twin.assist(cue, ACTIVITY, purpose=purpose, limit=3, _evaluated_at=START)
            timings[f"{purpose}_query_ms"] = milliseconds(t0)
            if purpose == "recall":
                timings["unlock_to_first_recall_ms"] = milliseconds(started)
            assert withheld not in response["evidence_ids"]
            assert (probe in response["evidence_ids"]) == (purpose == "recall" or not edited)
            if purpose == "recall":
                assert (
                    next(row for row in response["evidence"] if row["id"] == probe)["description"]
                    == cue
                )
            answers[purpose] = {
                key: response[key] for key in ("evidence", "ranking", "exclusions")
            }
        assert WITHHELD not in encoded
        if edited:
            assert CORRECTED in encoded and ORIGINAL not in encoded
    return {"timings": timings, "answers": answers}


def run_child(source, path, model, phase, probe, withheld):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH"))))
    output = subprocess.check_output(
        [sys.executable, __file__, "--worker", path, model, phase, probe, withheld], env=env
    )
    return json.loads(output)


def match_answers(old, new):
    for purpose, answer in old.items():
        current = new[purpose]
        assert answer["evidence"] == current["evidence"]
        assert answer["exclusions"] == current["exclusions"]
        for left, right in zip(answer["ranking"], current["ranking"], strict=True):
            assert left["id"] == right["id"] and left["feedback"] == right["feedback"]
            for key in ("score", "base_score", "choice_utility"):
                assert isclose(left[key], right[key], rel_tol=2e-6, abs_tol=2e-6)


def compare(folder, implementations, count, model, repeats):
    original = folder / f"fixture-{count}.vault"
    probe, withheld = fixture(original, count)
    trials = {name: {phase: [] for phase in PHASES} for name in implementations}
    paths = {name: folder / f"{name}.vault" for name in implementations}
    probe_index = count - 2
    page_start = probe_index // PAGE_OBSERVATIONS * PAGE_OBSERVATIONS
    edited_count = 1 + sum(bool(GRANTS[i % len(GRANTS)]) for i in range(page_start, probe_index))
    for trial in range(repeats):
        for path in paths.values():
            shutil.copyfile(original, path)
        for phase in PHASES:
            runs = {}
            order = list(implementations)
            if trial % 2:
                order.reverse()
            for name in order:
                result = run_child(
                    implementations[name], paths[name], model, phase, probe, withheld
                )
                trials[name][phase].append(result["timings"])
                runs[name] = result
            match_answers(runs["v0.8.0"]["answers"], runs["source"]["answers"])
            release_count = runs["v0.8.0"]["timings"]["fit_encoded_documents"]
            expected = {
                "first_fit": release_count,
                "reopened": 0,
                "edited_then_reopened": edited_count,
            }
            assert release_count > 0
            assert runs["source"]["timings"]["fit_encoded_documents"] == expected[phase]
    return {
        "observations": count,
        "runs": {
            name: {
                phase: {
                    "trials": [
                        {key: round(value, 3) for key, value in timing.items()}
                        for timing in series
                    ],
                    "median": {
                        key: round(median(timing[key] for timing in series), 3)
                        for key in series[0]
                    },
                }
                for phase, series in phases.items()
            }
            for name, phases in trials.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--semantic-model", type=Path, help="path to the local MiniLM checkpoint")
    parser.add_argument("--sizes", type=int, nargs="+", default=[128, 512, 2048])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", nargs=5, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        path, model, phase, probe, withheld = args.worker
        print(json.dumps(measure(Path(path), Path(model), phase, probe, withheld)))
        return
    if args.semantic_model is None or min(args.sizes) < 3 or args.repeats < 1:
        parser.error("choose a local --semantic-model, sizes of at least 3 and positive repeats")
    model = args.semantic_model.resolve()
    with TemporaryDirectory() as scratch:
        folder = Path(scratch)
        archive = folder / "release.zip"
        release = git("rev-parse", "v0.8.0^{commit}")
        git("archive", "--format=zip", f"--output={archive}", release, "src/aitwin")
        with ZipFile(archive) as zipped:
            zipped.extractall(folder)
        implementations = {"v0.8.0": folder / "src", "source": ROOT / "src"}
        cases = [
            compare(folder, implementations, count, model, args.repeats) for count in args.sizes
        ]
    artifacts = {}
    for name in ("onnx/model.onnx", "tokenizer.json"):
        with (model / name).open("rb") as source:
            artifacts[name] = file_digest(source, "sha256").hexdigest()
    print(
        json.dumps(
            {
                "baseline_revision": release,
                "source_head": git("rev-parse", "HEAD"),
                "source_has_uncommitted_changes": bool(git("status", "--porcelain", "--", "src")),
                "semantic_model_sha256": artifacts,
                "environment": {
                    "os": platform.system(),
                    "python": platform.python_version(),
                    "sqlite": sqlite3.sqlite_version,
                    **{
                        name: version(name)
                        for name in ("numpy", "scikit-learn", "onnxruntime", "tokenizers")
                    },
                },
                "evidence_and_scores_match": True,
                "correction_revocation_and_withholding_verified": True,
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
