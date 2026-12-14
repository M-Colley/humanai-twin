"""Build a self-contained visual and acoustic rehearsal from the synthetic experiment."""

import argparse
import base64
import json
import tempfile
from pathlib import Path

import evaluate_intentions as study

from aitwin.intentions import explain
from aitwin.sensory_cue import SensoryCue
from aitwin.vault import Vault


def media(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def decision(vault, uid, cue):
    """Omit task text, volatile record IDs and absolute times from the public example."""
    trace = explain(vault, uid, cue)
    sources = trace["sources"]
    return {
        "reason": trace["reason"],
        "scores": [None if src["score"] is None else round(src["score"], 5) for src in sources],
    }


def collect(folder):
    reference = json.loads(study.REFERENCE.read_text(encoding="utf-8"))
    cases = reference["conditions"]["paired"]
    path = folder / "synthetic.vault"
    sources = study.sources(folder, path)
    rules = study.enroll(path, sources)
    blocks = []
    with Vault.open(path, study.PASSWORD) as vault:
        for variant in range(2):
            images, sounds = study.probes(folder, variant)
            entries = []
            for image in study.CLASSES:
                for audio in study.CLASSES:
                    cue = SensoryCue.from_files(image=images[image], audio=sounds[audio])
                    decisions = []
                    for name in study.CONDITIONS:
                        call = decision(vault, rules["paired", name], cue)
                        expected = f"{image}/{audio}" in cases[name]["alerts_per_block"][variant]
                        if (call["reason"] == "matched") != expected:
                            raise ValueError("Rehearsal disagrees with the recorded CLI result.")
                        decisions.append(call)
                    entries.append(
                        {
                            "expected": image in study.POSITIVES and audio in study.POSITIVES,
                            "decisions": decisions,
                        }
                    )
            blocks.append(
                {
                    "images": [media(images[k], "image/png") for k in study.CLASSES],
                    "samples": [
                        {
                            "file": media(sounds[k], "audio/wav"),
                            "bands": SensoryCue.from_files(audio=sounds[k]).audio["bands"],
                        }
                        for k in study.CLASSES
                    ],
                    "cases": entries,
                }
            )
    return {
        "blocks": blocks,
        "labels": list(study.CLASSES),
        "metrics": [
            {k: v for k, v in cases[c].items() if k != "alerts_per_block"}
            for c in study.CONDITIONS
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reminder-lab.html"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        data = json.dumps(collect(Path(tmp)), separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("reminder_lab.html").read_text(encoding="utf-8")
    page = template.replace("__STUDY__", data.replace("<", "\\u003c"))
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"Saved 150 verified decisions to {args.output}")


if __name__ == "__main__":
    main()
