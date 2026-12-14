"""Create a blinded pair of personal images and a separate private facilitator key."""

import hashlib
import io
import json
import os
import secrets
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from .images import generated_png_bytes, write_new_files
from .journey import image_prompt
from .sensory_cue import SensoryCue
from .visual_memory import render_visual
from .workflow import paired_creation, paired_gaze_creation


def add_arguments(parser):
    parser.add_argument("query", nargs="?", help="creation cue shared by both images")
    parser.add_argument("--cue-image", type=Path, help="local image used as a private cue")
    parser.add_argument(
        "--cue-audio", type=Path, help="local mono PCM16 WAV used as a private cue"
    )
    parser.add_argument("--context", required=True, help="activity in which the choices apply")
    parser.add_argument(
        "--factor",
        choices=("feedback", "gaze"),
        default="feedback",
        help="vary owner feedback or vary appearance with the same sources",
    )
    parser.add_argument("--output", type=Path, required=True, help="new participant ZIP file")
    parser.add_argument("--key-file", type=Path, help="new private facilitator JSON file")
    parser.add_argument(
        "--seed", type=int, default=0, help="rendering seed shared by both images"
    )
    parser.add_argument("--size", type=int, default=512, help="width and height in pixels")
    parser.add_argument("--limit", type=int, default=3, help="source budget for each rendering")
    parser.add_argument("--semantic-model", type=Path, help="local MiniLM retrieval directory")
    parser.add_argument("--before", help="require observations to end before this ISO 8601 time")
    parser.add_argument(
        "--known-before", help="use retained versions approved before this ISO 8601 time"
    )
    parser.add_argument(
        "--klein-model",
        "--neural-model",
        dest="neural_model",
        type=Path,
        help="local FLUX.2 Klein generation directory",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps"],
        default="cpu",
        help="device for optional neural inference",
    )


def run(args, vault):
    """Publish the two PNGs under one revision guard. Return the facilitator key in memory."""
    key_file = getattr(args, "key_file", None)
    if key_file is not None and Path(args.output).resolve() == Path(key_file).resolve():
        raise ValueError("Choose separate paths for the participant ZIP and facilitator key.")
    for destination in (args.output, key_file):
        if destination is not None and os.path.lexists(destination):
            raise FileExistsError(destination)
    image_path = getattr(args, "cue_image", None)
    audio_path = getattr(args, "cue_audio", None)
    cue = (
        SensoryCue.from_files(image=image_path, audio=audio_path)
        if image_path or audio_path
        else None
    )
    query = args.query
    if query is None and cue is None:
        print("Creation cue: ", file=sys.stderr, end="", flush=True)
        query = input()
    if query is None:
        query = ""
    neural = args.neural_model is not None
    options = dict(
        limit=args.limit,
        semantic_model=args.semantic_model,
        before=getattr(args, "before", None),
        known_before=getattr(args, "known_before", None),
        cue=cue,
    )
    factor = getattr(args, "factor", "feedback")
    if factor == "gaze":
        pair = paired_gaze_creation(vault, query, args.context, **options)
        arms = {
            condition: (pair["brief"], records) for condition, records in pair["records"].items()
        }
        comparison = {"factor": "gaze", "selection": "whole-frame relevance"}
        context = pair["brief"]["context"]
    elif factor == "feedback":
        pair = paired_creation(
            vault, query, args.context, visual=not neural, require_guide=neural, **options
        )
        arms = {
            condition: (pair[condition], pair["records"])
            for condition in ("baseline", "personal")
        }
        comparison = {}
        context = pair["baseline"]["context"]
        if any(not brief["evidence_ids"] for brief, _ in arms.values()):
            raise ValueError("Both images need eligible personal evidence for this cue.")
    else:
        raise ValueError("Choose feedback or gaze for the comparison.")
    renderer = None
    if neural:
        from .neural import KleinRenderer

        renderer = KleinRenderer(args.neural_model, device=args.device)
    conditions = tuple(arms)
    if secrets.randbelow(2):
        conditions = conditions[::-1]
    trial_id = secrets.token_hex(16)
    key = {}
    with io.BytesIO() as packet:
        with ZipFile(packet, "w", compression=ZIP_STORED) as archive:
            archive.comment = trial_id.encode("ascii")
            for name, condition in zip(("A.png", "B.png"), conditions, strict=True):
                brief, records = arms[condition]
                settings = {"weights": brief["weights"], "seed": args.seed, "size": args.size}
                if renderer is None:
                    image, trace = render_visual(records, brief["evidence_ids"], **settings)
                else:
                    image, trace = renderer.generate(
                        {**brief, "query": image_prompt(brief)}, records, **settings
                    )
                try:
                    if image.size != (args.size, args.size):
                        raise ValueError("The renderer returned an unexpected image size.")
                    png = generated_png_bytes(image)
                finally:
                    image.close()
                # ZipInfo gives both slots identical fixed timestamps and no comments or extra fields.
                archive.writestr(ZipInfo(name), png)
                key[name] = {
                    "condition": condition,
                    "sha256": hashlib.sha256(png).hexdigest(),
                    "evidence_ids": brief["evidence_ids"],
                    "weights": brief["weights"],
                    "ranking": [
                        {k: v for k, v in row.items() if k != "cue_similarity"}
                        for row in brief["ranking"]
                    ],
                    "generation": trace,
                }
                if "preference_reset" in brief:
                    key[name]["preference_reset"] = brief["preference_reset"]
        packet_bytes = packet.getvalue()
    result = {
        "trial_id": trial_id,
        **comparison,
        "revision": pair["revision"],
        "evaluated_at": pair["evaluated_at"],
        "query": query,
        "context": context,
        "seed": args.seed,
        "size": args.size,
        "limit": args.limit,
        "device": args.device if neural else "cpu",
        "renderer": key["A.png"]["generation"]["model"],
        "retrieval": "hybrid MiniLM and TF-IDF" if args.semantic_model is not None else "TF-IDF",
        "images": key,
    }
    for filter_name in ("before", "known_before", "cue_modalities"):
        if filter_name in pair:
            result[filter_name] = pair[filter_name]
    outputs = []
    if key_file is not None:
        text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        outputs.append((key_file, text.encode("utf-8")))
    outputs.append((args.output, packet_bytes))
    with vault.guard_revision(pair["revision"]):
        write_new_files(outputs)
    return result
