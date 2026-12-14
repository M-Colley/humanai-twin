"""Compare prospective reminders on synthetic paired cues through the installed CLI.

A left marker and a tone between 230 and 300 Hz define two target identities. Training
and probe files differ. A decoy can have the same retained summary as a target.
The labels come from stimulus construction, independently of similarity scores.
"""

import argparse
import io
import json
import sys
import tempfile
import wave
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from aitwin.capture import encode_episode
from aitwin.cli import main as cli
from aitwin.sensory_cue import SensoryCue
from aitwin.vault import Vault

PASSWORD = "disposable synthetic reminder test only"
START = datetime(2026, 1, 1, 12, tzinfo=UTC)
MODES = ("image", "audio", "paired")
CONDITIONS = ("target_only", "with_counterexamples", "plus_variation")
CLASSES = ("clear", "changed_target", "near_decoy", "mimic", "distant")
POSITIVES = {"clear", "changed_target"}
REFERENCE = Path(__file__).resolve().parents[1] / "research" / "intentions.json"


def require(test, message):
    if not test:
        raise RuntimeError(message)


def command(vault, *args):
    """Parse and run the real command, unlocking the vault anew for each call."""
    out = io.StringIO()
    with patch.object(sys, "stdin", io.StringIO(PASSWORD + "\n")), redirect_stdout(out):
        code = cli(["--vault", str(vault), "--password-stdin", "remind", *args])
    require(code == 0, f"Reminder command {args[0]} failed")
    return json.loads(out.getvalue())


def panel(path, width, offset, left, horizontal=False):
    """Vary the stripe width, orientation and phase independently of marker identity."""
    y, x = np.indices((128, 128))
    palette = np.array([[17, 34, 51], [204, 221, 170], [221, 102, 34]], dtype=np.uint8)
    axis = y if horizontal else x
    labels = np.where((axis + offset) % 16 < width, 1, 0)
    start = 16 if left else 96
    labels[50:66, start : start + 16] = 2
    Image.fromarray(palette[labels]).save(path)
    return path


def chime(path, frequency, share):
    """Change tone identity and relative power separately in mono 16-bit PCM."""
    t = 2 * np.pi * np.arange(4000) / 8000
    signal = np.sqrt(share) * np.sin(frequency * t) + np.sqrt(1 - share) * np.sin(1400 * t)
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        stream.writeframes((signal * 9000).astype("<i2").tobytes())
    return path


def sources(folder, vault):
    """Only these five owner-approved reference episodes enter persistent storage."""
    image = panel(folder / "train.png", 5, 0, True)
    sound = chime(folder / "train.wav", 260, 0.80)
    pairs = {
        "target": (image, sound),
        "avoid_image": (panel(folder / "other.png", 10, 0, False), sound),
        "avoid_audio": (image, chime(folder / "other.wav", 200, 0.40)),
        "more_image": (panel(folder / "change.png", 7, 0, True), sound),
        "more_audio": (image, chime(folder / "change.wav", 260, 0.55)),
    }
    ids = {}
    with Vault.create(vault, PASSWORD) as owner:
        for name, pair in pairs.items():
            row = encode_episode(*pair, visual_memory=True, audio_memory=True)
            row.update(uses=["recall"], occurred_at=START.isoformat())
            ids[name] = owner.add(row)
    return ids


def create(vault, text, mode, targets, avoid=(), *, expires=None, replace=None):
    args = ["set", "--mode", mode, "--text", text]
    for uid in targets:
        args.extend(["--target", uid])
    for uid in avoid:
        args.extend(["--avoid", uid])
    if expires:
        args.extend(["--expires-at", expires.isoformat()])
    if replace:
        args.extend(["--replace", replace])
    review = command(vault, *args)
    require(
        set(review["targets"]) == set(targets) and set(review["avoid"]) == set(avoid),
        "The preview differs from the selected example sets",
    )
    saved = command(vault, *args, "--confirm", review["preview_id"])
    require(saved["status"] == "saved", "The reviewed reminder was not saved")
    return saved["id"]


def enroll(vault, ids):
    """Paired variations differ from the target on only one channel at a time."""
    rules = {}
    for mode in MODES:
        channels = MODES[:2] if mode == "paired" else [mode]
        avoid = [ids["avoid_" + m] for m in channels]
        more = [ids["more_" + m] for m in channels]
        for condition in CONDITIONS:
            targets = [ids["target"]]
            if condition == "plus_variation":
                targets.extend(more)
            text = f"Return the library books ({mode}, {condition})"
            rules[mode, condition] = create(
                vault, text, mode, targets, () if condition == "target_only" else avoid
            )
    require(len(set(rules.values())) == len(rules), "Reminder IDs unexpectedly overlapped")
    return rules


def probes(folder, variant):
    """Each block uses a fresh stripe phase and fresh frequencies within coarse bands."""
    high, low = ((240, 180), (280, 220))[variant]
    offset = (1, 3)[variant]
    images, sounds = {}, {}
    for name, width, hz, share in zip(
        CLASSES,
        (5, 7, 10, 4, 5),
        (high, high, low, low, 2800 + variant * 100),
        (0.85, 0.60, 0.35, 0.85, 1.0),
        strict=True,
    ):
        images[name] = panel(
            folder / f"{name}-{variant}.png", width, offset, name in POSITIVES, name == "distant"
        )
        sounds[name] = chime(folder / f"{name}-{variant}.wav", hz, share)
    require(
        sounds["clear"].read_bytes() != sounds["mimic"].read_bytes()
        and SensoryCue.from_files(audio=sounds["clear"]).audio
        == SensoryCue.from_files(audio=sounds["mimic"]).audio,
        "The acoustic mimic must sound different and retain equal band energy",
    )
    return images, sounds


def check(vault, image=None, audio=None):
    args = ["check"]
    if image:
        args.extend(["--image", str(image)])
    if audio:
        args.extend(["--audio", str(audio)])
    response = command(vault, *args)
    ids = {item["id"] for item in response["matches"]}
    require(len(ids) == len(response["matches"]), "Duplicate reminder in one check")
    return ids, response["revision"]


def observe(vault, rules, images, sounds, revision):
    """Run all 25 pairings. Count each isolated channel once per unique probe."""
    alerts = {key: set() for key in rules}
    isolated = {}
    for mode, probes_by_name in [("image", images), ("audio", sounds)]:
        for name, path in probes_by_name.items():
            active, token = check(vault, **{mode: path})
            require(token == revision, "A transient cue changed the vault")
            require(
                active <= {rules[mode, c] for c in CONDITIONS},
                "An absent channel triggered a reminder",
            )
            isolated[mode, name] = active
            for condition in CONDITIONS:
                if rules[mode, condition] in active:
                    alerts[mode, condition].add(name)
    paired = {rules["paired", c] for c in CONDITIONS}
    for image, sound in product(CLASSES, repeat=2):
        active, token = check(vault, images[image], sounds[sound])
        require(token == revision, "A paired cue changed the vault")
        require(
            active - paired == isolated["image", image] | isolated["audio", sound],
            "A second channel changed a single-channel decision",
        )
        for condition in CONDITIONS:
            if rules["paired", condition] in active:
                alerts["paired", condition].add(f"{image}/{sound}")
    return alerts


def summarize(blocks):
    report = {}
    for mode in MODES:
        paired = mode == "paired"
        positives = {f"{a}/{b}" for a, b in product(POSITIVES, repeat=2)} if paired else POSITIVES
        negatives = len(CLASSES) ** (2 if paired else 1) - len(positives)
        report[mode] = {}
        for condition in CONDITIONS:
            hits = [b[mode, condition] for b in blocks]
            tp = sum(len(h & positives) for h in hits)
            fp = sum(len(h - positives) for h in hits)
            report[mode][condition] = {
                "true_alerts": tp,
                "false_alerts": fp,
                "missed_targets": len(blocks) * len(positives) - tp,
                "correct_silences": len(blocks) * negatives - fp,
                "alerts_per_block": [sorted(h) for h in hits],
            }
    return report


def correct(vault, ids, rules, images, audio):
    """After scoring, correct one false reminder and replay the same probe."""
    key = rules["paired", "target_only"]
    before, _ = check(vault, images["near_decoy"], audio)
    require(key in before, "Expected a false alert from the uncorrected rule")
    updated = create(
        vault,
        "Return the library books (paired, target_only)",
        "paired",
        [ids["target"]],
        [ids["avoid_image"]],
        replace=key,
    )
    rows = command(vault, "list")["reminders"]
    require(
        key == updated
        and len(rows) == len(rules)
        and {r["id"] for r in rows} == set(rules.values()),
        "Correction duplicated or displaced a reminder",
    )
    after, _ = check(vault, images["near_decoy"], audio)
    require(after == before - {key}, "Correction did not suppress just the intended false alert")
    clear, _ = check(vault, images["clear"], audio)
    require(key in clear, "Correction lost the clear target")
    mimic, _ = check(vault, images["mimic"], audio)
    return {
        "near_decoy_alert_before": key in before,
        "near_decoy_alert_after": key in after,
        "clear_target_after": key in clear,
        "mimic_decoy_alert_after": key in mimic,
        "reminder_ids_unchanged": True,
    }


def lifecycle(vault, ids, rules, image, audio):
    """Complete an active reminder and revoke both types of source in a fresh vault handle."""
    deadline = START + timedelta(days=3)
    timed = create(vault, "Return the books today", "paired", [ids["target"]], expires=deadline)
    active, _ = check(vault, image, audio)
    require(active == {timed, *rules.values()}, "Positive control did not fire before expiry")
    with patch("aitwin.intentions._now", return_value=deadline):
        listing = command(vault, "list")
        states = {row["id"]: row["status"] for row in listing["reminders"]}
        expired, revision = check(vault, image, audio)
        require(
            states[timed] == "expired" and expired == set(rules.values()),
            "A reminder stayed active at its expiry",
        )
        done = rules["paired", "target_only"]
        result = command(vault, "finish", done, "--revision", revision)
        require(result == {"id": done, "status": "forgotten"}, "Unexpected completion receipt")
        completed, revision = check(vault, image, audio)
        require(completed == set(rules.values()) - {done}, "A completed reminder fired again")
        with Vault.open(vault, PASSWORD) as owner:
            require(
                done not in {r["id"] for r in owner.records()},
                "Completion retained the private reminder",
            )
            owner.withdraw([ids["avoid_image"]], revision=revision, use="recall")
        after, revision = check(vault, image, audio)
        survivors = {
            uid
            for (mode, condition), uid in rules.items()
            if mode == "audio" or (mode == "image" and condition == "target_only")
        }
        require(
            after == survivors,
            "Counterexample withdrawal changed unrelated reminders or weakened a rule",
        )
        with Vault.open(vault, PASSWORD) as owner:
            owner.withdraw([ids["target"]], revision=revision, use="recall")
        final, _ = check(vault, image, audio)
        require(
            not command(vault, "list")["reminders"] and not final,
            "Target withdrawal left a dependent reminder",
        )
    return {
        "before_expiry": len(active),
        "at_expiry": len(expired),
        "after_completion": len(completed),
        "after_counterexample_withdrawal": len(after),
        "after_target_withdrawal": len(final),
    }


def evaluate(folder):
    vault = folder / "owner.vault"
    ids = sources(folder, vault)
    rules = enroll(vault, ids)
    listing = command(vault, "list")
    require(
        {r["id"] for r in listing["reminders"]} == set(rules.values()),
        "The reopened vault lost a reminder",
    )
    blocks = []
    for variant in range(2):
        with patch("aitwin.intentions._now", return_value=START + timedelta(days=variant + 1)):
            images, sounds = probes(folder, variant)
            blocks.append(observe(vault, rules, images, sounds, listing["revision"]))
    with patch("aitwin.intentions._now", return_value=START + timedelta(days=2)):
        replay = correct(vault, ids, rules, images, sounds["clear"])
        observed = lifecycle(vault, ids, rules, images["clear"], sounds["clear"])
    return {
        "protocol": "prospective-memory-v1",
        "synthetic": True,
        "reference_episodes": len(ids),
        "probe_blocks": len(blocks),
        "classes_per_channel": list(CLASSES),
        "target_classes": sorted(POSITIVES),
        "image_target": "A marker on the left, regardless of stripe width.",
        "audio_target": "A tone between 230 and 300 Hz, regardless of relative power.",
        "paired_target_rule": "Both channels must be targets. Labels list image first.",
        "counting": "Count each isolated cue once per block. Pair all images with all sounds within a block.",
        "interpretation": "The same controlled cues recur across conditions. Counts describe this fixture. They cannot estimate field performance.",
        "conditions": summarize(blocks),
        "post_test_correction_replay": replay,
        "completed_checks": {
            "isolated_cue_checks": 2 * len(CLASSES) * len(blocks),
            "paired_cue_checks": len(CLASSES) ** 2 * len(blocks),
            "distinct_audio_mimic_retains_target_bands": True,
            "vault_revision_unchanged_for_all_probes": True,
            "single_channel_decisions_stable_with_second_channel": True,
            "missing_channel_suppressed_paired_reminders": True,
        },
        "lifecycle_alert_counts": observed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare with the published synthetic results"
    )
    parser.add_argument(
        "--stimuli", type=Path, help="copy the synthetic PNG and WAV fixtures to a new directory"
    )
    parser.add_argument("--output", type=Path, help="write the JSON report to this path")
    args = parser.parse_args()
    with (
        tempfile.TemporaryDirectory() as root,
        patch("aitwin.intentions._now", return_value=START),
    ):
        report = evaluate(Path(root))
        if args.check:
            require(
                report == json.loads(REFERENCE.read_text(encoding="utf-8")),
                "The prospective reminder results changed",
            )
        if args.stimuli:
            media = [path for path in Path(root).iterdir() if path.suffix in {".png", ".wav"}]
            require(len(media) == 26, "Unexpected synthetic media count")
            args.stimuli.mkdir()
            for path in media:
                (args.stimuli / path.name).write_bytes(path.read_bytes())
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
