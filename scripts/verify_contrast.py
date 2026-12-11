"""Verify blinded image pairs and feedback withdrawal through the installed CLI."""

import argparse
import hashlib
import io
import json
import os
import socket
import tempfile
import zipfile
from contextlib import ExitStack
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
from evaluate_workflow import StudyClock, command
from personal_forest import CONTEXT, CUE, FIRST, FORESTS, HERE, LESSON, NEXT
from PIL import Image
from prepare_neural import MANIFEST, verify
from study_contrast import decode, read_pair

NEUTRAL = "an activity with no taught preferences"
EVALUATION = NEXT + timedelta(days=1)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _capture(vault, path, description, at, grant):
    return command(
        vault,
        [
            "capture",
            "--image",
            str(path),
            "--visual-memory",
            "--accept",
            "--description",
            description,
            "--at",
            at.isoformat(),
            "--use",
            grant,
        ],
    )["id"]


def _prepare(vault):
    command(vault, ["init"])
    lesson, later, sources = {}, {}, {}
    for season, (name, description) in FORESTS.items():
        first = HERE / "examples" / "forest-stream" / name
        next_day = HERE / "examples" / "personal-forest" / f"later-{season}.png"
        lesson[season] = _capture(vault, first, LESSON, FIRST, "create")
        later[season] = _capture(vault, next_day, description, NEXT, "create")
        sources[season] = {
            "lesson_input": first.relative_to(HERE).as_posix(),
            "lesson_id": lesson[season],
            "later_input": next_day.relative_to(HERE).as_posix(),
            "later_id": later[season],
            "later_description": description,
        }
    decoy = _capture(vault, first, CUE, NEXT, "recall")
    untreated = command(vault, ["journey", CUE, "--context", NEUTRAL, "--limit", "2"])[
        "assistance"
    ]
    base = untreated["ranking"]
    if {r["id"] for r in base} != set(later.values()) or base[0]["base_score"] != base[1][
        "base_score"
    ]:
        raise AssertionError(
            "The two eligible held-out scenes must have equal untrained relevance."
        )
    # Establish a discriminating test even though the vault assigns fresh IDs to otherwise tied stimuli.
    baseline = next(k for k, uid in later.items() if uid == base[0]["id"])
    preferred = next(k for k in later if k != baseline)
    teaching = ["journey", "footbridge", "--context", CONTEXT, "--limit", "2"]
    offer = command(vault, teaching)["assistance"]
    ids = [alt["source"]["id"] for alt in offer["alternatives"]]
    if set(ids) != set(lesson.values()):
        raise AssertionError("Only first-day illustrations may enter the synthetic lesson.")
    with patch.object(StudyClock, "current", FIRST):
        decision = command(
            vault, [*teaching, "--teach"], answers=[str(1 + ids.index(lesson[preferred]))]
        )["comparison"]
    return {
        "sources": sources,
        "lesson_description": LESSON,
        "lesson_winner": preferred,
        "neutral_top_source": baseline,
        "tied_base_score": base[0]["base_score"],
        "recall_only_decoy": decoy,
        "comparison_id": decision,
    }


def _verify_pair(
    vault, destination, scratch, name, lesson, *, model_dir, device, size, seed, withdrawn
):
    options = ["--seed", str(seed), "--size", str(size), "--limit", "1"]
    if model_dir is not None:
        options.extend(["--klein-model", str(model_dir), "--device", device])
    targets = {
        "baseline": lesson["neutral_top_source"],
        "personal": lesson["neutral_top_source"] if withdrawn else lesson["lesson_winner"],
    }
    references = {}
    for role, activity in (("baseline", NEUTRAL), ("personal", CONTEXT)):
        output = scratch / f"{name}-{role}.png"
        journey = command(
            vault, ["journey", CUE, "--context", activity, *options, "--output", str(output)]
        )
        uid = lesson["sources"][targets[role]]["later_id"]
        if journey["generation"]["evidence_ids"] != [uid]:
            raise AssertionError("An independent journey selected unexpected evidence.")
        references[role] = _sha(output.read_bytes())
    if (references["baseline"] == references["personal"]) != withdrawn:
        raise AssertionError(
            "Only the withdrawn comparison should yield identical reference images."
        )

    path = destination / f"{name}.zip"
    key_path = scratch / f"{name}.private.json"
    receipt = command(
        vault,
        [
            "contrast",
            CUE,
            "--context",
            CONTEXT,
            *options,
            "--output",
            str(path),
            "--key-file",
            str(key_path),
        ],
    )
    private = json.loads(key_path.read_bytes())
    if receipt != {"trial_id": private["trial_id"], "status": "saved"}:
        raise AssertionError(
            "The export receipt must identify the trial without revealing its allocation."
        )
    if private["evaluated_at"] != EVALUATION.isoformat() or (
        private["seed"],
        private["size"],
        private["limit"],
    ) != (seed, size, 1):
        raise AssertionError(
            "The paired retrieval time, seed, dimensions or source budget changed."
        )
    expected_names = {"A.png", "B.png"}
    if set(private["images"]) != expected_names or {
        i["condition"] for i in private["images"].values()
    } != set(targets):
        raise AssertionError("The private key must describe two different conditions.")
    shown, pixels = {}, []
    with zipfile.ZipFile(path) as packet:
        if (
            len(packet.infolist()) != 2
            or set(packet.namelist()) != expected_names
            or len(private["trial_id"]) != 32
            or packet.comment != private["trial_id"].encode("ascii")
        ):
            raise AssertionError("Participant packet contains additional entries or metadata.")
        for filename in sorted(expected_names):
            raw = packet.read(filename)
            digest = _sha(raw)
            with Image.open(io.BytesIO(raw)) as image:
                if (
                    image.format != "PNG"
                    or image.size != (size, size)
                    or image.info != {"Description": "Generated scene from HumanAI Twin"}
                ):
                    raise AssertionError("Unexpected generated PNG size, format or metadata.")
                pixels.append(np.array(image.convert("RGB"), dtype=np.int16))
            entry = private["images"][filename]
            role = entry["condition"]
            source = lesson["sources"][targets[role]]["later_id"]
            if digest != references[role] or entry["sha256"] != digest:
                raise AssertionError(
                    "Packet differs from the independently rendered role reference."
                )
            if (
                entry["evidence_ids"] != [source]
                or entry["weights"] != {source: 1.0}
                or entry["generation"]["evidence_ids"] != [source]
            ):
                raise AssertionError(
                    "Source authorization, ranking or generation provenance disagrees."
                )
            effects = [f for row in entry["ranking"] for f in row["feedback"]]
            if role == "personal" and not withdrawn:
                if not any(
                    f["comparison_id"] == lesson["comparison_id"] and f["effect"] != 0
                    for f in effects
                ):
                    raise AssertionError(
                        "The personal source must have a nonzero learned comparison effect."
                    )
            elif effects:
                raise AssertionError("Unexpected learned contribution to this condition.")
            shown[filename] = {
                "condition_from_private_key": role,
                "matching_independent_roles": sorted(
                    r for r, h in references.items() if h == digest
                ),
                "png_sha256": digest,
                "selected_source": targets[role],
                "source_id": source,
                "weight": entry["weights"][source],
                "comparison_effects": effects,
            }
            if model_dir is not None:
                for public in ("rowan.png", "linden.png"):
                    existing = HERE / "examples" / "personal-forest" / public
                    if _sha(existing.read_bytes()) == digest:
                        shown[filename]["identical_public_image"] = existing.relative_to(
                            HERE
                        ).as_posix()
    diff = np.abs(pixels[0] - pixels[1])
    study_key = {
        "trial_id": private["trial_id"],
        "images": {
            slot: {"condition": entry["condition"], "sha256": entry["sha256"]}
            for slot, entry in private["images"].items()
        },
    }
    token, hashes, images = read_pair(path)
    for slot, image in images.items():
        image.close()
        response = {
            "trial_id": token,
            "images": hashes,
            "intention": "Synthetic verification",
            "response": slot[0],
        }
        result = decode(response, study_key)
        if (
            result["selected_condition"] != shown[slot]["condition_from_private_key"]
            or result["byte_identical"] != withdrawn
        ):
            raise AssertionError(
                "The research viewer did not decode the verified packet and key."
            )
    if model_dir is not None:
        (destination / f"{name}.key.json").write_text(
            json.dumps(study_key, indent=2) + "\n", encoding="utf-8"
        )
    return {
        "packet": path.name,
        "packet_sha256": _sha(path.read_bytes()),
        "trial_id": private["trial_id"],
        "vault_revision": private["revision"],
        "evaluated_at": private["evaluated_at"],
        "renderer": private["renderer"],
        "device": private["device"],
        "size": private["size"],
        "seed": private["seed"],
        "limit": private["limit"],
        "images": shown,
        "independent_role_sha256": references,
        "assignment_distinguishable_by_pixels": not withdrawn,
        "changed_pixel_fraction": float(np.any(diff != 0, axis=2).mean()),
        "mean_absolute_channel_difference_0_255": float(diff.mean()),
    }


def run(destination, model_dir=None, *, device="cpu", seed=23, size=512):
    destination.mkdir(parents=True, exist_ok=False)
    checkpoint = None
    if model_dir is not None:
        import torch

        manifest = json.loads(MANIFEST.read_bytes())["klein"]
        checkpoint = {
            "repo": manifest["repo"],
            "revision": manifest["revision"],
            "license": manifest["license"],
            "verified_files": verify(model_dir, manifest),
            "denoising_steps": 4,
            "guidance_scale": 1.0,
            "accelerator": torch.cuda.get_device_name() if device == "cuda" else device,
            "cuda_runtime": torch.version.cuda,
        }
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    attempts = []

    def deny(*_args, **_kwargs):
        attempts.append(True)
        raise OSError("Python networking is disabled during this synthetic rehearsal.")

    with tempfile.TemporaryDirectory() as work, ExitStack() as stack:
        scratch = Path(work)
        vault = scratch / "owner.vault"
        for target, method in (
            (socket, "getaddrinfo"),
            (socket.socket, "connect"),
            (socket.socket, "connect_ex"),
        ):
            stack.enter_context(patch.object(target, method, deny))
        stack.enter_context(patch("aitwin.preferences.datetime", StudyClock))
        stack.enter_context(patch.object(StudyClock, "current", EVALUATION))
        lesson = _prepare(vault)

        def pair(name, model, withdrawn=False):
            return _verify_pair(
                vault,
                destination,
                scratch,
                name,
                lesson,
                model_dir=model,
                device=device,
                size=size,
                seed=seed,
                withdrawn=withdrawn,
            )

        results = {"appearance_before": pair("appearance-before", None)}
        if model_dir is not None:
            results["neural_before"] = pair("neural-before", model_dir)
        if (
            command(vault, ["forget", lesson["comparison_id"]])["forgotten"]
            != lesson["comparison_id"]
        ):
            raise AssertionError("Explicit comparison withdrawal failed.")
        results["appearance_withdrawn"] = pair("appearance-withdrawn", None, True)
        before, after = results["appearance_before"], results["appearance_withdrawn"]
        if (
            before["independent_role_sha256"]["baseline"]
            != after["independent_role_sha256"]["personal"]
            or before["vault_revision"] == after["vault_revision"]
        ):
            raise AssertionError(
                "Withdrawal must restore the original control image from a new revision."
            )
        if (
            model_dir is not None
            and results["neural_before"]["vault_revision"] != before["vault_revision"]
        ):
            raise AssertionError("The two instruments must use the same pre-withdrawal revision.")
        remaining = command(vault, ["list"])
        if any(r.get("kind") == "comparison" for r in remaining) or len(remaining) != 5:
            raise AssertionError(
                "Withdrawal must remove the comparison and retain all five observations."
            )
    if attempts:
        raise AssertionError("The offline rehearsal attempted Python networking.")
    report = {
        "data": "synthetic",
        "cue": CUE,
        "activity": CONTEXT,
        "python_network_attempts": len(attempts),
        "fixture": lesson,
        "verified_neural_checkpoint": checkpoint,
        "conditions": results,
        "versions": {
            p: version(p)
            for p in (
                ("numpy", "Pillow", "torch", "diffusers", "transformers")
                if model_dir
                else ("numpy", "Pillow")
            )
        },
        "interpretation": "The simulated owner deliberately chose the source opposite the untaught tie-break. This tests feedback transfer and withdrawal on these illustrations. Human preference and cognitive benefit require participant data.",
    }
    (destination / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "destination",
        type=Path,
        help="new directory for the synthetic packets and public evaluation report",
    )
    parser.add_argument(
        "--klein-model", type=Path, help="also verify a local trained FLUX.2 Klein pair"
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    summary = run(
        args.destination, args.klein_model, device=args.device, seed=args.seed, size=args.size
    )
    print(
        json.dumps(
            {
                k: v["mean_absolute_channel_difference_0_255"]
                for k, v in summary["conditions"].items()
            },
            indent=2,
        )
    )
