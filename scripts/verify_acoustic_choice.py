"""Exercise two-day transfer of explicit acoustic choices through the real CLI."""

import argparse
import io
import json
import platform
import tempfile
import wave
from copy import deepcopy
from datetime import timedelta
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from evaluate_workflow import (
    LAYOUTS,
    TEST_TIME,
    TRAIN_TIME,
    StudyClock,
    command,
    gradient_balance,
    journey,
)
from PIL import Image

CONTEXT = "making a print"
LESSON = "harbor"
HELD_OUT = "exhibit"
SOUNDS = ("low", "high")
FREQUENCIES = {"training": (250, 1250), "held_out": (290, 1380)}
SEED = 773
SIZE = 128
TRIALS = tuple(product((False, True), SOUNDS))


def tone(path, hz, *, rate, amplitude, phase):
    samples = np.rint(
        amplitude * np.sin(2 * np.pi * hz * np.arange(rate // 2) / rate + phase)
    ).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())
    bins = np.fft.rfftfreq(len(samples), 1 / rate)
    assert bins[np.abs(np.fft.rfft(samples)).argmax()] == hz


def fixtures(folder):
    for day, hz_pair in FREQUENCIES.items():
        settings = (
            {"rate": 16000, "amplitude": 2500, "phase": 0.0}
            if day == "training"
            else {"rate": 24000, "amplitude": 1700, "phase": np.pi / 7}
        )
        for sound, hz in zip(SOUNDS, hz_pair, strict=True):
            tone(folder / f"{day}-{sound}.wav", hz, **settings)
    Image.new("RGB", (128, 128), (36, 68, 96)).save(folder / "training.png")
    y, x = np.indices((128, 128))
    colors = np.array([(34, 51, 68), (204, 221, 170)], dtype=np.uint8)
    for layout, axis in zip(LAYOUTS, (x, y), strict=True):
        Image.fromarray(colors[(axis + 1) // 8 % 2]).save(folder / f"{layout}.png")
    manifests = {}
    for swap in (False, True):
        labels = LAYOUTS[::-1] if swap else LAYOUTS
        manifest = folder / f"held-out-{int(swap)}.jsonl"
        manifest.write_text(
            "".join(
                json.dumps(
                    {
                        "at": (TEST_TIME - timedelta(hours=1) + timedelta(minutes=i)).isoformat(),
                        "image": f"{layout}.png",
                        "audio": f"held_out-{sound}.wav",
                    }
                )
                + "\n"
                for i, (sound, layout) in enumerate(zip(SOUNDS, labels, strict=True))
            ),
            encoding="utf-8",
        )
        manifests[swap] = manifest, dict(zip(SOUNDS, labels, strict=True))
    return manifests


def capture_training(vault, folder, *, acoustic):
    records = {}
    options = ["--audio-memory"] if acoustic else []
    for i, sound in enumerate(SOUNDS):
        result = command(
            vault,
            [
                "capture",
                "--image",
                str(folder / "training.png"),
                "--with-audio",
                str(folder / f"training-{sound}.wav"),
                "--visual-memory",
                *options,
                "--description",
                LESSON,
                "--use",
                "recall",
                "--use",
                "create",
                "--at",
                (TRAIN_TIME - timedelta(hours=1) + timedelta(minutes=i)).isoformat(),
                "--accept",
            ],
        )
        records[sound] = result["id"]
    return records


def inspect_rows(vault, ids):
    rows = {row["id"]: row for row in command(vault, ["list"])}
    return [rows[ids[sound]] for sound in SOUNDS]


def expect_without_acoustic_data(row):
    expected = deepcopy(row)
    del expected["id"]
    features = expected["features"]
    del features["audio_memory"]
    episode = features["episode"]
    del episode["max_distance_from_representative"]["audio_cosine"]
    episode["boundary"].get("distances", {}).pop("audio_cosine", None)
    return expected


def offer_teaching(vault, preferred, training, purpose):
    offer = journey(vault, LESSON, CONTEXT, "--purpose", purpose)["assistance"]
    alternatives = offer["alternatives"]
    ids = [row["source"]["id"] for row in alternatives]
    assert set(ids) == set(training.values()) and len(ids) == len(SOUNDS)
    summaries = {row["sound"] for row in alternatives}
    assert len(summaries) == 2 and all(summaries)
    owner_response = str(ids.index(training[preferred]) + 1)
    result = journey(
        vault, LESSON, CONTEXT, "--teach", "--purpose", purpose, answers=(owner_response,)
    )
    return result["comparison"]


def ingest_holdout(vault, manifest):
    review = journey(
        vault,
        HELD_OUT,
        CONTEXT,
        "--manifest",
        str(manifest),
        "--stream",
        "held-out sounds",
        "--visual-memory",
        "--audio-memory",
        "--use",
        "recall",
        "--use",
        "create",
        answers=("e", HELD_OUT, "s", "e", HELD_OUT, "s"),
    )["review"]
    assert review["added"] == 2 and len(set(review["saved_ids"])) == 2
    return dict(zip(SOUNDS, review["saved_ids"], strict=True))


def contrast(vault, folder, name):
    packet = folder / f"{name}.zip"
    key_path = folder / f"{name}.json"
    command(
        vault,
        [
            "contrast",
            HELD_OUT,
            "--context",
            CONTEXT,
            "--output",
            str(packet),
            "--key-file",
            str(key_path),
            "--size",
            str(SIZE),
            "--seed",
            str(SEED),
            "--limit",
            "2",
        ],
    )
    key = json.loads(key_path.read_text(encoding="utf-8"))
    with ZipFile(packet) as archive:
        images = {
            entry["condition"]: (entry, archive.read(name))
            for name, entry in key["images"].items()
        }
    assert set(images) == {"baseline", "personal"} and key["seed"] == SEED
    for trace, png in images.values():
        assert sha256(png).hexdigest() == trace["sha256"]
        assert trace["weights"].keys() == trace["generation"]["weights"].keys()
        assert all(
            abs(mass - trace["generation"]["weights"][uid]) < 1e-9
            for uid, mass in trace["weights"].items()
        )
    return images


def tied(brief, ids):
    return set(brief["weights"]) == set(ids.values()) and all(
        abs(weight - 0.5) < 1e-9 for weight in brief["weights"].values()
    )


def attributed_to(brief, comparison):
    return {item["comparison_id"] for hit in brief["ranking"] for item in hit["feedback"]} == {
        comparison
    }


def withdraw_creation(vault):
    options = [
        "withdraw",
        "--since",
        (TRAIN_TIME - timedelta(hours=1)).isoformat(),
        "--before",
        (TRAIN_TIME - timedelta(hours=1) + timedelta(seconds=30)).isoformat(),
        "--revoke",
        "create",
    ]
    preview = command(vault, options)
    (target,) = preview["targets"]
    receipt = command(vault, [*options, "--confirm", preview["confirmation"]])
    return target["id"], receipt


def trial(folder, media, manifest, layouts, preferred, swap):
    folder.mkdir()
    vault = folder / "owner.vault"
    ablated = folder / "no-held-out-descriptor.vault"
    command(vault, ["init"])
    checks = {}
    with patch.object(StudyClock, "current", TRAIN_TIME):
        train = capture_training(vault, media, acoustic=True)
        training = inspect_rows(vault, train)
        features = [
            {key: value for key, value in row["features"].items() if key != "audio_memory"}
            for row in training
        ]
        checks["only_training_sound_differs"] = (
            features[0] == features[1]
            and training[0]["description"] == training[1]["description"] == LESSON
            and training[0]["features"]["audio_memory"] != training[1]["features"]["audio_memory"]
        )
        create_choice = offer_teaching(vault, preferred, train, "create")
        command(vault, ["backup", str(ablated)])

    alternate = next(sound for sound in SOUNDS if sound != preferred)
    with patch.object(StudyClock, "current", TEST_TIME):
        probe = ingest_holdout(vault, manifest)
        without_descriptor = ingest_holdout(ablated, manifest)
        for uid in without_descriptor.values():
            command(ablated, ["edit", uid, "--clear-audio-memory"])
        checks["held_out_observations_absent_on_day_one"] = (
            not set(train.values()).intersection(probe.values())
            and journey(vault, HELD_OUT, CONTEXT, "--before", TRAIN_TIME.isoformat())[
                "assistance"
            ]["evidence_ids"]
            == []
        )
        new = inspect_rows(vault, probe)
        controls = inspect_rows(ablated, without_descriptor)
        checks["held_out_control_preserves_non_acoustic_payload"] = all(
            kept["description"] == control["description"] == HELD_OUT
            and {key: value for key, value in control.items() if key != "id"}
            == expect_without_acoustic_data(kept)
            for kept, control in zip(new, controls, strict=True)
        )

        compared = contrast(vault, folder, "choice")
        base, baseline_png = compared["baseline"]
        personal, personal_png = compared["personal"]
        # Compare without retraining or changing the approved evidence in a separate encrypted copy.
        ablation = contrast(ablated, folder, "no-held-out-descriptor")
        ablated_base, ablated_base_png = ablation["baseline"]
        ablated_choice, ablated_choice_png = ablation["personal"]
        checks["feedback_off_has_equal_weights"] = tied(base, probe)
        checks["choice_tracks_held_out_sound"] = (
            personal["evidence_ids"] == [probe[preferred], probe[alternate]]
            and personal["weights"][probe[preferred]] > 0.5
            and attributed_to(personal, create_choice)
        )
        checks["omitting_held_out_descriptor_restores_baseline"] = (
            tied(ablated_base, without_descriptor)
            and tied(ablated_choice, without_descriptor)
            and ablated_choice_png == ablated_base_png
        )
        balance = gradient_balance(io.BytesIO(personal_png))
        checks["pixels_track_acoustic_choice"] = personal_png != baseline_png and (
            balance > 0 if layouts[preferred] == "vertical" else balance < 0
        )
        current = journey(vault, HELD_OUT, CONTEXT, "--purpose", "recall")["assistance"]
        checks["creation_choice_stays_out_of_recall"] = tied(current, probe)
        recall_choice = offer_teaching(vault, alternate, train, "recall")
        recalled = journey(vault, HELD_OUT, CONTEXT, "--purpose", "recall")["assistance"]
        checks["recall_learns_its_own_acoustic_choice"] = recalled["evidence_ids"][0] == probe[
            alternate
        ] and attributed_to(recalled, recall_choice)
        creation = journey(vault, HELD_OUT, CONTEXT)["assistance"]
        checks["recall_choice_stays_out_of_creation"] = creation["evidence_ids"][0] == probe[
            preferred
        ] and attributed_to(creation, create_choice)

        removed, receipt = withdraw_creation(vault)
        withdrawn = contrast(vault, folder, "withdrawn")["personal"]
        checks["withdrawal_removes_choices_and_restores_baseline_pixels"] = (
            removed == train["low"]
            and set(receipt["removed_comparison_ids"]) == {create_choice, recall_choice}
            and tied(withdrawn[0], probe)
            and withdrawn[1] == baseline_png
            and not any(row["feedback"] for row in withdrawn[0]["ranking"])
        )
        still_recalled = journey(vault, LESSON, CONTEXT, "--purpose", "recall")["assistance"]
        checks["withdrawn_creation_keeps_independently_permitted_recall"] = command(
            vault, ["show", removed]
        )["uses"] == ["recall"] and set(still_recalled["evidence_ids"]) == set(train.values())
    return {
        "mapping_swapped": swap,
        "preferred_sound": preferred,
        "expected_orientation": layouts[preferred],
        "preferred_weight": round(personal["weights"][probe[preferred]], 6),
        "gradient_balance": round(balance, 6),
        "feedback_off_gradient_balance": round(gradient_balance(io.BytesIO(baseline_png)), 6),
        "checks": checks,
    }


def descriptor_off_baseline(folder):
    vault = folder / "descriptor-off.vault"
    command(vault, ["init"])
    with patch.object(StudyClock, "current", TRAIN_TIME):
        ids = capture_training(vault, folder, acoustic=False)
        records = inspect_rows(vault, ids)
        result = journey(vault, LESSON, CONTEXT, "--teach", answers=("1",))
    brief = result["assistance"]
    assert records[0]["features"] == records[1]["features"]
    assert all("audio_memory" not in row["features"] for row in records)
    assert brief["alternatives"] == [] and tied(brief, ids) and "comparison" not in result
    return {"alternatives": 0, "equal_evidence_weights": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the JSON report to this file")
    parser.add_argument(
        "--check", action="store_true", help="exit unsuccessfully on failed checks"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="aitwin-acoustic-choice-") as scratch:
        root = Path(scratch)
        manifests = fixtures(root)
        control = descriptor_off_baseline(root)
        trials = [
            trial(root / f"{int(swap)}-{sound}", root, *manifests[swap], sound, swap)
            for swap, sound in TRIALS
        ]
    failures = [
        [i, key]
        for i, result in enumerate(trials)
        for key, ok in result["checks"].items()
        if not ok
    ]
    report = {
        "protocol": "synthetic-acoustic-choice-v1",
        "runtime": {
            "os": platform.system(),
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "Pillow", "scipy", "scikit-learn")},
        },
        "frequencies_hz": FREQUENCIES,
        "render_seed": SEED,
        "descriptor_off_training_control": control,
        "synthetic_owners": len(trials),
        "trials": trials,
        "failures": failures,
    }
    data = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf-8")
    else:
        print(data, end="")
    return int(args.check and bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
