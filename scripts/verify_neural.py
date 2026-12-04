"""Measure an image-conditioned generator under an owner-geometry intervention."""

import argparse
import hashlib
import json
import os
import platform
import socket
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image

from aitwin.images import save_generated_png
from aitwin.model import PersonalModel
from aitwin.neural import render_neural
from aitwin.visual_memory import encode_visual, render_visual

QUERY = "A daylight photograph of a stream winding through a forest."
DESCRIPTION = "I walked beside a forest stream with green foliage, ochre banks and blue water."


def _source(transpose):
    _, x = np.indices((128, 128))
    colors = np.uint8([[68, 102, 68], [187, 136, 68], [85, 153, 170], [187, 187, 136]])
    source = colors[(x // 8) % 4]
    if transpose:
        source = source.transpose(1, 0, 2)
    return Image.fromarray(source)


def _records(source):
    descriptor = encode_visual(source)
    return [
        {
            "id": "walk",
            "description": DESCRIPTION,
            "uses": ["create"],
            "reaction": "positive",
            "modality": "image",
            "features": {"visual_memory": descriptor},
        }
    ]


def _pixels(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _horizontal_gradient_fraction(path):
    pixels = _pixels(path)
    dx = np.abs(np.diff(pixels, axis=1)).mean()
    dy = np.abs(np.diff(pixels, axis=0)).mean()
    return float(dx / (dx + dy)) if dx + dy else None


def check(model_dir, destination, *, device, size, seed):
    import torch

    destination.mkdir(parents=True, exist_ok=False)
    traces, measurements, sources, attempts = {}, {}, {}, []

    def deny(*_args, **_kwargs):
        attempts.append(True)
        raise OSError("The local image verification disabled Python networking.")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    with ExitStack() as stack:
        for target, attr in (
            (socket, "getaddrinfo"),
            (socket.socket, "connect"),
            (socket.socket, "connect_ex"),
        ):
            stack.enter_context(patch.object(target, attr, deny))
        for name, transpose in (("vertical", False), ("horizontal", True), ("repeat", False)):
            source = _source(transpose)
            records = _records(source)
            descriptor = records[0]["features"]["visual_memory"]
            sources[name] = {
                "rgb_128x128_sha256": hashlib.sha256(source.tobytes()).hexdigest(),
                "descriptor": descriptor,
                "descriptor_sha256": hashlib.sha256(
                    json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            }
            brief = PersonalModel(records).brief(QUERY)
            guide, trace = render_visual(records, brief["evidence_ids"], seed=seed, size=size)
            if name != "repeat":
                # These deterministic test patterns are public experimental stimuli.
                source.save(destination / f"{name}-stimulus.png", format="PNG")
                save_generated_png(guide, destination / f"{name}-guide.png")
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            tick = perf_counter()
            traces[name] = render_neural(
                brief,
                records,
                destination / f"{name}.png",
                model_dir,
                seed=seed,
                size=size,
                device=device,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            measurements[name] = {
                "seconds_including_model_load_and_png_export": round(perf_counter() - tick, 3),
                "peak_cuda_bytes_allocated": (
                    torch.cuda.max_memory_allocated() if device == "cuda" else None
                ),
            }
            assert traces[name]["guide"] == trace
    a, b, repeat = (_pixels(destination / f"{name}.png") for name in traces)
    intervention = float(np.abs(a - b).mean())
    noise = float(np.abs(a - repeat).mean())
    summary = {
        "cue": QUERY,
        "observation_text": DESCRIPTION,
        "synthetic_data": True,
        "sources": sources,
        "checkpoint_sha256": {
            path.relative_to(model_dir).as_posix(): _sha256(path)
            for path in sorted(model_dir.rglob("*"))
            if path.is_file() and not path.relative_to(model_dir).parts[0].startswith(".")
        },
        "png_sha256": {p.name: _sha256(p) for p in sorted(destination.glob("*.png"))},
        "horizontal_gradient_fraction": {
            p.name: _horizontal_gradient_fraction(p) for p in sorted(destination.glob("*.png"))
        },
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "device_memory_bytes": (
            torch.cuda.get_device_properties(0).total_memory if device == "cuda" else None
        ),
        "cuda_runtime": torch.version.cuda,
        "measurements": measurements,
        "packages": {
            lib: version(lib)
            for lib in (
                "torch",
                "diffusers",
                "transformers",
                "accelerate",
                "safetensors",
                "numpy",
                "Pillow",
            )
        },
        "python_network_attempts": len(attempts),
        "changed_pixel_fraction": float(np.any(a != b, axis=-1).mean()),
        "mean_absolute_channel_difference_0_255": intervention,
        "same_guide_repeat_difference_0_255": noise,
        "passes_sensitivity_check": bool(
            not attempts and intervention > noise and intervention > 0
        ),
        "traces": traces,
    }
    (destination / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not summary["passes_sensitivity_check"]:
        raise RuntimeError("Geometry sensitivity did not exceed the repeat difference offline.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("destination", type=Path, help="new directory for synthetic outputs")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    print(
        json.dumps(
            check(
                args.model_dir,
                args.destination,
                device=args.device,
                size=args.size,
                seed=args.seed,
            ),
            indent=2,
        )
    )
