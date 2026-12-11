"""Exercise downloaded checkpoints on public fixtures with Python socket access denied."""

import argparse
import json
import os
import socket
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from PIL import Image


def check_semantic(folder, record):
    from aitwin.semantic import MiniLMEncoder
    from aitwin.vault import Vault
    from aitwin.workflow import LiveTwin

    cue = "forest stream"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "semantic.vault"
        with Vault.create(path, "synthetic model check") as vault:
            uid = vault.add(record)
            cold = LiveTwin(vault, semantic_model=folder).current().model.recall(cue)
        with Vault.open(path, "synthetic model check") as vault:
            encoder = MiniLMEncoder(folder)
            with patch.object(encoder, "encode", wraps=encoder.encode) as calls:
                model = LiveTwin(vault, semantic_model=encoder).current().model
                warm = model.recall(cue)
                assert [call.args for call in calls.call_args_list] == [([cue],)]
            assert cold == warm and [row["id"] for row in warm] == [uid]
            vault.withdraw([uid], revision=vault.revision(), use="create")
            model = LiveTwin(vault, semantic_model=encoder).current().model
            assert model.recall(cue) == cold and model.brief(cue)["evidence_ids"] == []


def check(args):
    from aitwin.capture import encode_episode, observation
    from aitwin.model import PersonalModel

    summary = {}
    if args.caption:
        from aitwin.capture import encode_image

        row = encode_image(args.models / "fixtures/dog.jpg", args.caption, visual_memory=True)
        assert "dog" in row["description"].casefold()
        assert row["uses"] == [] and "visual_memory" in row["features"]
        summary["caption"] = row["description"]
    if args.sensing:
        row = encode_episode(
            args.models / "fixtures/dog.jpg",
            args.models / "fixtures/test.wav",
            vision_model=args.models / "vision",
            speech_model=args.models / "speech/vosk-model-small-en-us-0.15",
        )
        text = row["description"].casefold()
        assert "samoyed" in text and "one zero zero zero one" in text
        assert row["uses"] == [] and row["modality"] == "episode"
        summary["sensing"] = row["description"]
    if args.flux or args.semantic:
        rows = [
            dict(
                id="synthetic-walk",
                **observation(
                    "An amber forest stream passed below birch trees.",
                    tags=["birch", "autumn"],
                    uses=["recall", "create"],
                ),
            )
        ]
        model = PersonalModel(
            rows, semantic_model=args.models / "semantic" if args.semantic else None
        )
        brief = model.brief("forest stream")
        assert brief["evidence_ids"] == ["synthetic-walk"]
        if args.semantic:
            summary["semantic"] = model.recall("forest stream")[0]["id"]
            check_semantic(
                args.models / "semantic", {k: v for k, v in rows[0].items() if k != "id"}
            )
            summary["semantic_reopened"] = True
        if args.flux:
            from aitwin.generation import render_flux

            with tempfile.TemporaryDirectory() as folder:
                path = render_flux(
                    brief, args.models / "tiny-flux", Path(folder) / "test.png", steps=1, size=64
                )
                with Image.open(path) as generated:
                    assert generated.size == (64, 64) and generated.format == "PNG"
                summary["tiny_flux"] = {"width": 64, "height": 64, "bytes": path.stat().st_size}
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path)
    p.add_argument("--caption", type=Path, help="verified local SmolVLM-256M-Instruct folder")
    for name in ("sensing", "semantic", "flux"):
        p.add_argument("--" + name, action="store_true")
    args = p.parse_args()
    if not (args.sensing or args.semantic or args.flux or args.caption):
        p.error("Choose at least one check.")

    attempts = []

    def blocked(*_args, **_kwargs):
        attempts.append(True)
        raise OSError("Network disabled for this integration check.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    with ExitStack() as stack:
        for target, name in [
            (socket, "getaddrinfo"),
            (socket.socket, "connect"),
            (socket.socket, "connect_ex"),
        ]:
            stack.enter_context(patch.object(target, name, blocked))
        results = check(args)
    if attempts:
        raise RuntimeError(f"Observed {len(attempts)} Python network attempts during inference.")
    print(json.dumps({**results, "python_network_attempts": len(attempts)}, indent=2))


if __name__ == "__main__":
    main()
