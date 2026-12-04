"""A reproducible, entirely synthetic two-owner demonstration."""

import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

from .capture import observation
from .model import PersonalModel, render_scene
from .vault import Vault


def demonstration(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    query = "Generate a picture of a stream in a forest"
    owners = {
        "rowan": (
            "An autumn forest stream ran past birch trees and ochre stones.",
            ["autumn", "birch", "rocks"],
            ["#c88c4d", "#9b7541", "#617e76"],
        ),
        "linden": (
            "At dusk the forest stream cut through snow beneath tall pines.",
            ["snow", "pine", "dusk", "rapids"],
            ["#cbdde1", "#33534b", "#728ca6"],
        ),
    }
    report = {"data": "synthetic", "query": query, "owners": {}}
    with TemporaryDirectory() as tmp:
        for owner, (description, tags, palette) in owners.items():
            with Vault.create(Path(tmp) / owner, secrets.token_urlsafe(32)) as vault:
                saved = vault.add(
                    observation(
                        description,
                        modality="image",
                        tags=tags,
                        uses=["create", "recall"],
                        reaction="positive",
                        features={"palette": palette},
                        encoder="synthetic",
                        occurred_at="2026-01-01T12:00:00+00:00",
                    )
                )
                vault.add(
                    observation(
                        "The bicycle was parked outside the station.", uses=["create", "recall"]
                    )
                )
                brief = PersonalModel(vault.records()).brief(query)
                render_scene(brief, directory / f"{owner}.png")
                vault.forget(saved)
                after = PersonalModel(vault.records()).brief(query)
                report["owners"][owner] = {"brief": brief, "after_forgetting": after["text"]}
    (directory / "evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return directory
