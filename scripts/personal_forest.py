"""Teach opposite forest preferences and generate from held-out, shared synthetic stimuli."""

import argparse
import hashlib
import json
import os
import socket
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

from aitwin.capture import observation
from aitwin.journey import export
from aitwin.preferences import comparison
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual
from aitwin.workflow import LiveTwin

HERE = Path(__file__).resolve().parents[1]
CONTEXT = "illustrating my walks"
CUE = "Generate a photograph of a stream in a forest."
LESSON = "I stopped at a footbridge on my walk."
FORESTS = {
    "autumn": ("rowan.png", "A forest stream among birch trees, amber leaves and ochre stones."),
    "winter": ("linden.png", "A forest stream among pine trees, deep snow and blue shadows."),
}
FIRST = datetime(2026, 1, 6, 12, tzinfo=UTC)
NEXT = datetime(2026, 1, 7, 12, tzinfo=UTC)
CUTOFF = datetime(2026, 1, 8, 12, tzinfo=UTC).isoformat()


class LessonClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return FIRST.astimezone(tz)


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stimuli(destination):
    records, details = {"lesson": {}, "later": {}}, {}
    for season, (filename, caption) in FORESTS.items():
        path = HERE / "examples" / "forest-stream" / filename
        with Image.open(path) as im:
            first = im.convert("RGB")
        w, h = first.size
        later = ImageOps.mirror(first.crop((w // 10, h // 8, 9 * w // 10, 15 * h // 16)))
        later = ImageEnhance.Brightness(later).enhance(0.94)
        later_path = destination / f"later-{season}.png"
        later.save(later_path)
        for day, source, text, stamp in (
            ("lesson", first, LESSON, FIRST),
            ("later", later, caption, NEXT),
        ):
            records[day][season] = observation(
                text,
                occurred_at=stamp.isoformat(),
                modality="image",
                uses=["create"],
                features={"visual_memory": encode_visual(source)},
            )
        if records["lesson"][season]["features"] == records["later"][season]["features"]:
            raise AssertionError(
                "The held-out stimulus must have distinct encoded visual features."
            )
        details[season] = {
            "lesson_input": path.relative_to(HERE).as_posix(),
            "lesson_sha256": _hash(path),
            "later_input": later_path.name,
            "later_sha256": _hash(later_path),
            "lesson_description": LESSON,
            "later_description": caption,
        }
    return records, details


def _owner(vault, stimuli, choice):
    lesson = {key: vault.add(row) for key, row in stimuli["lesson"].items()}
    offer = LiveTwin(vault).current().assist("footbridge", CONTEXT, purpose="create", limit=2)
    if {a["source"]["id"] for a in offer["alternatives"]} != set(lesson.values()):
        raise AssertionError("Both earlier forest experiences must be available to compare.")
    # Fix the simulated observation and feedback clock across replications.
    with patch("aitwin.preferences.datetime", LessonClock):
        decision = comparison(vault, offer, lesson[choice])
    later = {key: vault.add(row) for key, row in stimuli["later"].items()}
    live = LiveTwin(vault, before=CUTOFF)
    twin = live.current()
    neutral = twin.assist(
        CUE, "an untaught activity", purpose="create", limit=2, require_guide=True
    )
    base = [r["base_score"] for r in neutral["ranking"]]
    if set(neutral["evidence_ids"]) != set(later.values()) or not np.allclose(base, base[0]):
        raise AssertionError("The two held-out stimuli must have equal evidence relevance.")
    brief = twin.assist(CUE, CONTEXT, purpose="create", limit=1, require_guide=True)
    if brief["evidence_ids"] != [later[choice]]:
        raise AssertionError(
            "The learned comparison did not select the expected held-out variant."
        )
    row = brief["ranking"][0]
    if {r["comparison_id"] for r in row["feedback"]} != {decision}:
        raise AssertionError("The selected episode needs the earlier comparison as provenance.")
    return (
        live,
        brief,
        {
            "lesson_ids": lesson,
            "later_ids": later,
            "comparison_id": decision,
            "lesson_winner": choice,
            "neutral_activity_base_scores": base,
            "selected_later_stimulus": choice,
            "selected_evidence": brief["evidence"],
            "ranking": brief["ranking"],
        },
    )


def run(model_dir, destination, *, device="cuda", seed=23, size=512):
    destination.mkdir(parents=True, exist_ok=False)
    stimuli, details = _stimuli(destination)
    owners, attempts = {}, []

    def deny(*_args, **_kwargs):
        attempts.append(True)
        raise OSError("Python networking is disabled during this experiment.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    with TemporaryDirectory() as work, ExitStack() as stack:
        for obj, attr in (
            (socket, "getaddrinfo"),
            (socket.socket, "connect"),
            (socket.socket, "connect_ex"),
        ):
            stack.enter_context(patch.object(obj, attr, deny))
        for owner, choice in (("rowan", "autumn"), ("linden", "winter")):
            with Vault.create(Path(work) / owner, "public synthetic study") as vault:
                live, brief, trace = _owner(vault, stimuli, choice)
                path = destination / f"{owner}.png"
                generation = export(
                    live, brief, path, seed=seed, size=size, neural_model=model_dir, device=device
                )
                if generation["evidence_ids"] != [trace["later_ids"][choice]]:
                    raise AssertionError("Generated evidence differs from the learned selection.")
                owners[owner] = {
                    **trace,
                    "generation": generation,
                    "output": path.name,
                    "sha256": _hash(path),
                }
    with Image.open(destination / "rowan.png") as a, Image.open(destination / "linden.png") as b:
        difference = np.abs(np.array(a, dtype=np.int16) - np.array(b, dtype=np.int16))
    report = {
        "synthetic": True,
        "cue": CUE,
        "activity": CONTEXT,
        "seed": seed,
        "observation_times": [FIRST.isoformat(), NEXT.isoformat()],
        "evaluation_cutoff": CUTOFF,
        "inputs": details,
        "owners": owners,
        "python_network_attempts": len(attempts),
        "changed_pixel_fraction": float(np.any(difference != 0, axis=2).mean()),
        "mean_absolute_channel_difference_0_255": float(difference.mean()),
    }
    (destination / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if attempts or not np.any(difference):
        raise RuntimeError(
            "Expected distinct generated images with zero attempted Python networking."
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument(
        "destination", type=Path, help="new directory for the public stimuli, images and trace"
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    result = run(
        args.model_dir, args.destination, device=args.device, seed=args.seed, size=args.size
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("changed_pixel_fraction", "mean_absolute_channel_difference_0_255")
            },
            indent=2,
        )
    )
