"""Rehearse a matched, blinded gaze comparison with a synthetic owner vault."""

import argparse
import csv
import hashlib
import io
import json
import tempfile
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import study_contrast
from evaluate_workflow import PASSWORD, command
from PIL import Image

from aitwin import contrast
from aitwin import vault as storage
from aitwin.capture import observation
from aitwin.images import generated_png_bytes
from aitwin.vault import Vault
from aitwin.visual_memory import GAZE_VISUAL_MEMORY, encode_visual, render_visual

_QUERY = "Forest stream at the synthetic bend"
_CONTEXT = "illustrating the synthetic walk"
_INTENTION = "Reproduce the contrast in the synthetic stream banks."
_EARLY = "2026-01-02T10:00:00+00:00"
_LATER_EVENT = "2026-01-04T10:00:00+00:00"
_LATER_APPROVAL = "2026-01-05T10:00:00+00:00"
_BEFORE = "2026-01-03T10:00:00+00:00"
_KNOWN_LATE = "2026-01-06T10:00:00+00:00"
_SEED = 23
_SIZE = 96
_ROLES = {"whole_frame": "visual_memory", "gaze_region": GAZE_VISUAL_MEMORY}


def _seed(path, cue):
    y, x = np.indices((128, 128))
    colors = np.array([(34, 51, 68), (204, 221, 170)], dtype=np.uint8)
    with (
        Image.fromarray(colors[x // 8 % 2]) as vertical,
        Image.fromarray(colors[y // 8 % 2]) as horizontal,
    ):
        whole, region = encode_visual(vertical), encode_visual(horizontal)
    with Image.fromarray(colors[(x + 1) // 8 % 2]) as probe:
        probe.save(cue)
    if whole["colors"] != region["colors"] or whole["spectrum"] == region["spectrum"]:
        raise RuntimeError("Expected equal palettes and different texture directions.")
    both = {"visual_memory": whole, GAZE_VISUAL_MEMORY: region}
    ordinary = ("create", "recall")
    with Vault.create(path, PASSWORD) as vault:

        def add(features, *, event=_EARLY, approval=_EARLY, uses=ordinary, reaction="neutral"):
            row = observation(
                _QUERY,
                modality="image",
                occurred_at=event,
                uses=uses,
                reaction=reaction,
                features=features,
            )
            with patch.object(
                storage, "_knowledge_now", lambda: datetime.fromisoformat(approval)
            ):
                return vault.add(row)

        early = add(both)
        backdated = add(both, approval=_LATER_APPROVAL)
        newer = add(both, event=_LATER_EVENT, approval=_LATER_EVENT)
        add({"visual_memory": region, GAZE_VISUAL_MEMORY: whole})
        add({"visual_memory": whole})
        add({GAZE_VISUAL_MEMORY: region})
        add(both, uses=("recall",))
        add(both, reaction="negative")
        return early, backdated, newer, vault.records_with_revision()


def _arguments(cue, packet, key, *, before=_BEFORE, known_before=_KNOWN_LATE):
    return [
        "contrast",
        _QUERY,
        "--factor",
        "gaze",
        "--context",
        _CONTEXT,
        "--cue-image",
        str(cue),
        "--before",
        before,
        "--known-before",
        known_before,
        "--limit",
        "4",
        "--seed",
        str(_SEED),
        "--size",
        str(_SIZE),
        "--output",
        str(packet),
        "--key-file",
        str(key),
    ]


def _trial(folder, vault, cue, name, **cutoffs):
    packet, keyfile = folder / f"{name}.zip", folder / f"{name}.key.json"
    receipt = command(vault, _arguments(cue, packet, keyfile, **cutoffs))
    key = json.loads(keyfile.read_text(encoding="utf-8"))
    if receipt != {"status": "saved", "trial_id": key["trial_id"]}:
        raise RuntimeError("The public export receipt exposed private assignment details.")
    return packet, keyfile, key


def _matched(key, expected):
    arms = {arm["condition"]: arm for arm in key["images"].values()}
    if key.get("factor") != "gaze" or arms.keys() != _ROLES.keys():
        raise RuntimeError("The facilitator key must name the gaze factor and both conditions.")
    whole, gaze = arms["whole_frame"], arms["gaze_region"]
    return (
        whole["evidence_ids"] == gaze["evidence_ids"]
        and set(whole["evidence_ids"]) == expected
        and whole["weights"] == gaze["weights"]
        and set(whole["weights"]) == expected
        and abs(sum(whole["weights"].values()) - 1.0) < 1e-12
        and all(not row["feedback"] for arm in arms.values() for row in arm["ranking"])
        and key["seed"] == _SEED
        and key["size"] == _SIZE
        and key["cue_modalities"] == ["image"]
    )


def _independent_references(key, records):
    references = {}
    for arm in key["images"].values():
        condition = arm["condition"]
        ids = arm["evidence_ids"]
        # Use the standard whole-frame renderer with a separately projected fixture for each arm.
        inputs = [
            {
                **records[uid],
                "features": {"visual_memory": records[uid]["features"][_ROLES[condition]]},
            }
            for uid in ids
        ]
        image, _ = render_visual(inputs, ids, seed=_SEED, size=_SIZE, weights=arm["weights"])
        with image:
            digest = hashlib.sha256(generated_png_bytes(image)).hexdigest()
        references[condition] = digest
    return references


def _orientation(image):
    with image.convert("L") as gray:
        pixels = np.asarray(gray, dtype=float)
    dx, dy = [np.abs(np.diff(pixels, axis=axis)).mean() for axis in (1, 0)]
    return round(float((dx - dy) / (dx + dy)), 6) if dx + dy else 0.0


def _study_output(*arguments):
    out = io.StringIO()
    with redirect_stdout(out):
        status = study_contrast.main([str(argument) for argument in arguments])
    if status:
        raise RuntimeError("The blinded study command failed.")
    return json.loads(out.getvalue())


def _write_response(trial, hashes, slot, destination):
    record = {
        "trial_id": trial,
        "images": hashes,
        "response": slot[0],
        "intention": _INTENTION,
    }
    destination.write_text(json.dumps(record), encoding="utf-8")


def _inspect(packet, keyfile, key, records, folder):
    trial, hashes, images = study_contrast.read_pair(packet)
    thresholds, results = {}, {}
    try:
        for slot, image in images.items():
            role = key["images"][slot]["condition"]
            thresholds[role] = _orientation(image)
            response = folder / f"response-{slot[0]}.json"
            _write_response(trial, hashes, slot, response)
            results[role] = _study_output("decode", response, keyfile)
    finally:
        for image in images.values():
            image.close()
    references = _independent_references(key, records)
    raw = packet.read_bytes()
    private = (_QUERY, _CONTEXT, _INTENTION, *records, "whole_frame", "gaze_region")
    return (
        {
            "blinded_packet_has_no_private_labels": trial == key["trial_id"]
            and not any(value.encode() in raw for value in private),
            "both_images_match_independent_references": all(
                hashes[slot] == arm["sha256"] == references[arm["condition"]]
                for slot, arm in key["images"].items()
            ),
            "same_palette_yields_distinct_texture_directions": (
                thresholds["whole_frame"] > 0.5 and thresholds["gaze_region"] < -0.5
            ),
            "both_blinded_assignments_decode_correctly": all(
                result["selected_condition"] == role and result["byte_identical"] is False
                for role, result in results.items()
            ),
        },
        thresholds,
    )


def _analyze(folder, trials):
    manifest = folder / "facilitator-manifest.csv"
    assignments = (
        ("private-synthetic-participant-one", "gaze_region"),
        ("private-synthetic-participant-one", "whole_frame"),
        ("private-synthetic-participant-two", "gaze_region"),
    )
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("participant", "response", "facilitator"))
        for (packet, keyfile, key), (participant, condition) in zip(
            trials, assignments, strict=True
        ):
            trial, hashes, images = study_contrast.read_pair(packet)
            for image in images.values():
                image.close()
            slot = next(
                filename
                for filename, entry in key["images"].items()
                if entry["condition"] == condition
            )
            response = folder / f"{packet.stem}.response.json"
            _write_response(trial, hashes, slot, response)
            writer.writerow((participant, response.name, keyfile.name))
    return _study_output("analyze", manifest) == {
        "factor": "gaze",
        "participants": 2,
        "trials": 3,
        "byte_identical_pairs": 0,
        "byte_identical_responses": {"image_selected": 0, "equal": 0, "neither": 0},
        "nonidentical_outcomes": {"gaze_region": 2, "whole_frame": 1, "equal": 0, "neither": 0},
        "participants_with_decisive_nonidentical_trials": 2,
        "mean_participant_gaze_choice_share": 0.75,
    }


def _rejected(vault, arguments, message=None):
    try:
        command(vault, arguments)
    except RuntimeError as error:
        return message is None or message in str(error)
    return False


def verify(folder):
    vault, cue = folder / "synthetic.vault", folder / "private-image-cue.png"
    early, backdated, newer, snapshot = _seed(vault, cue)
    records = {row["id"]: row for row in snapshot[1]}
    packet, keyfile, key = _trial(folder, vault, cue, "matched")
    checked, orientations = _inspect(packet, keyfile, key, records, folder)
    checks = {
        "whole_frame_matching_and_create_permissions_hold_sources_constant": _matched(
            key, {early, backdated}
        ),
        **checked,
    }
    tight_trial = _trial(folder, vault, cue, "known-before", known_before=_LATER_EVENT)
    later_trial = _trial(folder, vault, cue, "event-before", before=_KNOWN_LATE)
    checks["event_and_approval_cutoffs_apply_to_both_arms"] = _matched(
        tight_trial[2], {early}
    ) and _matched(later_trial[2], {early, backdated, newer})
    checks["analysis_weights_participants_equally_without_publishing_private_responses"] = (
        _analyze(folder, ((packet, keyfile, key), tight_trial, later_trial))
    )
    original_key = keyfile.read_bytes()
    unused = folder / "collision.zip"
    checks["existing_key_cannot_be_replaced"] = (
        _rejected(vault, _arguments(cue, unused, keyfile))
        and not unused.exists()
        and keyfile.read_bytes() == original_key
    )
    with Vault.open(vault, PASSWORD) as owner:
        checks["the_study_does_not_edit_memories"] = owner.records_with_revision() == snapshot

    stale_packet, stale_key = folder / "stale.zip", folder / "stale.key.json"
    draw = contrast.render_visual
    withdrew = False

    def withdraw_during_render(*args, **kwargs):
        nonlocal withdrew
        if not withdrew:
            with Vault.open(vault, PASSWORD) as owner:
                owner.withdraw([early], revision=snapshot[0], use="create")
            withdrew = True
        return draw(*args, **kwargs)

    with patch.object(contrast, "render_visual", withdraw_during_render):
        checks["concurrent_withdrawal_publishes_neither_file"] = (
            _rejected(vault, _arguments(cue, stale_packet, stale_key), "The vault changed")
            and withdrew
            and not stale_packet.exists()
            and not stale_key.exists()
        )
    blocked_packet, blocked_key = folder / "blocked.zip", folder / "blocked.key.json"
    with Vault.open(vault, PASSWORD) as owner:
        after = next(row for row in owner.records() if row["id"] == early)
    checks["withdrawn_creation_leaves_recall_and_blocks_future_stimuli"] = (
        after["uses"] == ["recall"]
        and after["features"] == records[early]["features"]
        and _rejected(
            vault,
            _arguments(cue, blocked_packet, blocked_key, known_before=_LATER_EVENT),
            "No matching creation-approved observation has both appearance summaries.",
        )
        and not blocked_key.exists()
        and not blocked_packet.exists()
    )
    return {
        "protocol": "matched-gaze-comparison-v1",
        "checks": checks,
        "checks_passed": sum(checks.values()),
        "failures": [name for name, passed in checks.items() if not passed],
        "gradient_balance": orientations,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if an expected check differs")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="aitwin-gaze-contrast-") as temporary:
        report = verify(Path(temporary))
    print(json.dumps(report, indent=2))
    return int(args.check and bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
