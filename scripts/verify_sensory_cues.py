"""Exercise privacy, matching and generation from later image and sound cues."""

import argparse
import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from evaluate_workflow import LAYOUTS, PASSWORD, command, gradient_balance
from PIL import Image
from verify_acoustic_choice import tone

from aitwin import vault as storage
from aitwin.vault import Vault

_CAPTION = "A forest stream with patterned banks."
_EARLY = "2026-01-03T10:00:00Z"
_LATE = "2026-01-05T10:00:00Z"
_CUTOFF = "2026-01-04T10:00:00Z"


def make_media(folder):
    palette = np.array([(34, 51, 68), (204, 221, 170)], dtype=np.uint8)
    y, x = np.indices((128, 128))
    sources, cues = [], []
    for i, (axis, layout) in enumerate(zip((x, y), LAYOUTS, strict=True)):
        picture = folder / f"{layout}.png"
        sound = folder / f"sound-{i}.wav"
        image_cue = folder / f"private-cue-{i}.png"
        audio_cue = folder / f"private-cue-{i}.wav"
        Image.fromarray(palette[axis // 8 % 2]).save(picture)
        Image.fromarray(palette[(axis + 1) // 8 % 2]).save(image_cue)
        tone(sound, (250, 1250)[i], rate=16000, amplitude=2500, phase=0.0)
        tone(audio_cue, (290, 1380)[i], rate=24000, amplitude=1700, phase=np.pi / 7)
        sources.append((picture, sound))
        cues.append((image_cue, audio_cue))
    return sources, cues


def capture(vault_path, files, stamp, *, uses=("recall", "create")):
    image, audio = files
    args = [
        "capture",
        "--image",
        str(image),
        "--with-audio",
        str(audio),
        "--visual-memory",
        "--audio-memory",
        "--description",
        _CAPTION,
        "--at",
        _EARLY,
        "--accept",
    ]
    for use in uses:
        args.extend(("--use", use))
    with patch.object(storage, "_knowledge_now", lambda: datetime.fromisoformat(stamp)):
        return command(vault_path, args)["id"]


def verify(folder):
    path = folder / "owner.vault"
    command(path, ["init"])
    sources, cues = make_media(folder)
    first = capture(path, sources[0], _EARLY)
    second = capture(path, sources[1], _LATE)
    capture(path, sources[0], _EARLY, uses=())
    with Vault.open(path, PASSWORD) as vault:
        original_revision, original_rows = vault.records_with_revision()

    image1, image2 = (["--cue-image", str(cue[0])] for cue in cues)
    audio1, audio2 = (["--cue-audio", str(cue[1])] for cue in cues)

    def recall_ids(*args):
        return [row["id"] for row in command(path, ["recall", *args])]

    checks = {
        "same_text_cannot_disambiguate_the_two_sources": set(recall_ids("forest stream"))
        == {first, second},
        "shifted_image_cues_select_each_approved_source": recall_ids(*image1) == [first]
        and recall_ids(*image2) == [second],
        "later_sound_cues_select_each_approved_source": recall_ids(*audio1) == [first]
        and recall_ids(*audio2) == [second],
        "matching_image_and_sound_require_both_channels": recall_ids(*image1, *audio1) == [first]
        and recall_ids(*image1, *audio2) == [],
        "optional_text_must_also_match": recall_ids("forest stream", *image2) == [second]
        and recall_ids("parking meter", *image2) == [],
        "a_backdated_capture_obeys_approval_cutoff": recall_ids(*image2, "--before", _CUTOFF)
        == [second]
        and recall_ids(*image2, "--known-before", _CUTOFF) == [],
    }
    output = folder / "scene.png"
    activity = ["journey", "--context", "illustrating my walks", "--purpose", "create"]
    report = command(path, [*activity, *audio2, "--size", "96", "--output", str(output)])
    orientation = gradient_balance(output)
    checks["audio_alone_selects_an_approved_image_for_generation"] = (
        report["assistance"]["evidence_ids"] == [second] and orientation < -0.5
    )
    report_text = json.dumps(report)
    checks["query_media_paths_do_not_enter_the_report"] = (
        report["assistance"].get("cue_modalities") == ["audio"]
        and "private-cue" not in report_text
    )
    with Vault.open(path, PASSWORD) as vault:
        checks["cue_use_creates_no_records_or_edits"] = vault.records_with_revision() == (
            original_revision,
            original_rows,
        )
        vault.withdraw([second], revision=original_revision, use="create")
    checks["creation_withdrawal_preserves_only_recall"] = (
        recall_ids(*audio2) == [second]
        and command(path, [*activity, *audio2])["assistance"]["evidence_ids"] == []
    )
    command(path, ["forget", second])
    checks["forgetting_removes_the_only_matching_source"] = recall_ids(*audio2) == []
    return {
        "protocol": "private-sensory-cues-v1",
        "checks": checks,
        "checks_passed": sum(checks.values()),
        "failures": [name for name, passed in checks.items() if not passed],
        "generated_horizontal_image_gradient_balance": round(orientation, 6),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if an expected check differs")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="aitwin-cue-") as temporary:
        report = verify(Path(temporary))
    print(json.dumps(report, indent=2))
    return int(args.check and bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
