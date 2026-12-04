"""Exercise the released owner workflow on public image, speech and model fixtures offline."""

import argparse
import hashlib
import json
import os
import shutil
import socket
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from evaluate_workflow import command
from PIL import Image, ImageOps


def check(models, caption, klein, destination, device):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    attempts = []

    def blocked(*args, **kwargs):
        attempts.append(True)
        raise OSError("Python networking disabled during verification.")

    destination.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as scratch, ExitStack() as stack:
        for obj, attr in [
            (socket, "getaddrinfo"),
            (socket.socket, "connect"),
            (socket.socket, "connect_ex"),
        ]:
            stack.enter_context(patch.object(obj, attr, blocked))
        folder = Path(scratch)
        photo, audio = models / "fixtures/dog.jpg", models / "fixtures/test.wav"
        shutil.copyfile(photo, folder / "first.jpg")
        shutil.copyfile(audio, folder / "speech.wav")
        with Image.open(photo) as image:
            ImageOps.mirror(image).save(folder / "mirrored.png")
        manifest = folder / "session.jsonl"
        manifest.write_text(
            "\n".join(
                json.dumps(row)
                for row in (
                    {"at": "2026-01-10T09:00:00Z", "image": "first.jpg", "audio": "speech.wav"},
                    {
                        "at": "2026-01-10T09:03:00Z",
                        "image": "mirrored.png",
                        "note": "The dog is beside a woodland stream.",
                    },
                )
            ),
            encoding="utf-8",
        )
        vault = folder / "synthetic.vault"
        command(vault, ["init"])
        options = [
            "journey",
            "white dog on grass",
            "--context",
            "illustrating my walk",
            "--limit",
            "2",
            "--semantic-model",
            str(models / "semantic"),
        ]
        reviewed = command(
            vault,
            [
                *options,
                "--manifest",
                str(manifest),
                "--stream",
                "public-fixtures",
                "--visual-memory",
                "--vision-model",
                str(caption),
                "--speech-model",
                str(models / "speech/vosk-model-small-en-us-0.15"),
                "--use",
                "create",
                "--use",
                "recall",
            ],
            answers=["s", "s"],
        )
        source, mirror = reviewed["review"]["saved_ids"]
        record = command(vault, ["show", source])
        assert (
            "dog" in record["description"].lower()
            and "one zero zero zero one" in record["description"]
        )
        evidence = reviewed["assistance"]["alternatives"]
        assert {item["source"]["id"] for item in evidence} == {source, mirror}
        preference = str(1 + [item["source"]["id"] for item in evidence].index(source))
        output = destination / "generated.png"
        args = [*options, "--teach", "--output", str(output), "--size", "512"]
        if klein:
            args.extend(["--klein-model", str(klein), "--device", device])
        result = command(vault, args, answers=[preference])
        assert source in result["generation"]["evidence_ids"]
        with Image.open(output) as rendered:
            assert rendered.size == (512, 512) and rendered.format == "PNG"
            assert all(uid not in str(rendered.info) for uid in (source, mirror))
        command(vault, ["edit", source, "--use", "recall"])
        after = command(vault, options)["assistance"]
        assert source not in after["evidence_ids"]
        assert not any(row["feedback"] for row in after["ranking"])
        assert not any(r.get("kind") == "comparison" for r in command(vault, ["list"]))
        assert not attempts
        report = {
            "fixture": "Public dog photo, its mirror, one invented owner note and an unrelated digit recording.",
            "photo_sha256": hashlib.sha256(photo.read_bytes()).hexdigest(),
            "wav_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
            "source_description": record["description"],
            "observations_approved": 2,
            "source_ids": [source, mirror],
            "comparison_id": result["comparison"],
            "ranking": result["assistance"]["ranking"],
            "generation": result["generation"],
            "png_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "after_withdrawal_ids": after["evidence_ids"],
            "dependent_choices_after_withdrawal": 0,
            "python_network_attempts": len(attempts),
        }
        (destination / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="prepared Vosk, MiniLM and public fixtures")
    parser.add_argument("caption", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--klein", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    options = parser.parse_args()
    check(options.models, options.caption, options.klein, options.destination, options.device)
