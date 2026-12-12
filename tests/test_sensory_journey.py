"""Private media cues through the activity workflow and blinded creation export."""

import io
import json
import wave
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from aitwin import contrast, journey
from aitwin.audio_memory import encode_audio_memory
from aitwin.capture import observation
from aitwin.cli import parser
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual


def _frame(color):
    return Image.new("RGB", (32, 32), color)


def _tone(frequency):
    samples = 0.3 * np.sin(2 * np.pi * frequency * np.arange(4800) / 16000)
    return (samples * 32767).astype("<i2")


def _source(color, *, pitch=200, **options):
    return observation(
        features={
            "visual_memory": encode_visual(_frame(color)),
            "audio_memory": encode_audio_memory(_tone(pitch) / 32768, 16000),
        },
        **options,
    )


def test_image_cue_filters_old_activity_and_teaches_without_retaining_input(
    tmp_path, monkeypatch
):
    cue_path = tmp_path / "private-crimson-swatch.png"
    _frame("red").save(cue_path)
    command = [
        "journey",
        "--cue-image",
        str(cue_path),
        "--context",
        "review memories",
        "--purpose",
        "recall",
    ]
    with Vault.create(tmp_path / "owner.db", "pass") as vault:
        cliff = vault.add(_source("red", description="Cliff", uses=["recall"]))
        cabin = vault.add(_source("red", description="Cabin", uses=["recall"]))
        omitted = vault.add(_source("blue", description="Pond", uses=["recall"]))
        restricted = vault.add(_source("red", description="Garden", uses=["create"]))
        prompts = []

        def choose(prompt):
            prompts.append(prompt)
            return "1"

        monkeypatch.setattr("builtins.input", choose)
        result = journey.run(parser().parse_args([*command, "--teach"]), vault)
        assert len(prompts) == 1 and "prefer source" in prompts[0]
        brief = result["assistance"]
        assert brief["query"] == "" and brief["cue_modalities"] == ["image"]
        assert set(brief["evidence_ids"]) == {cliff, cabin}
        assert all(row["cue_similarity"]["image"] == pytest.approx(1) for row in brief["ranking"])
        assert any(row["feedback"] for row in brief["ranking"])
        assert cue_path.name not in json.dumps(result)
        assert restricted not in json.dumps(result) and omitted not in json.dumps(result)
        comparison = vault.get(result["comparison"])
        assert "cue_modalities" not in comparison
        assert cue_path.name not in json.dumps(comparison)
        assert "features" not in comparison

        grouped = journey.run(
            parser().parse_args([*command, "--group-repeats-within", "10"]), vault
        )["assistance"]
        assert grouped["nearby_repeats"]["within_seconds"] == 10
        assert set(grouped["evidence_ids"]) == {cliff, cabin}
        assert all(
            row["cue_similarity"]["image"] == pytest.approx(1) for row in grouped["ranking"]
        )


@pytest.mark.parametrize("neural", [False, True])
def test_media_only_journey_can_render_approved_memory(tmp_path, monkeypatch, neural):
    cue = tmp_path / "private-local-palette.png"
    _frame("red").save(cue)
    output = tmp_path / "remembered.png"
    command = [
        "journey",
        "--cue-image",
        str(cue),
        "--context",
        "illustrate memories",
        "--output",
        str(output),
        "--size",
        "64",
    ]
    if neural:
        command += ["--klein-model", str(tmp_path / "local-checkpoint")]

    def generate(brief, _records, _checkpoint, *, size, **_kwargs):
        assert brief["query"] == "Create a scene grounded in the selected experiences."
        assert brief["cue_modalities"] == ["image"]
        return Image.new("RGB", (size, size), "red"), {}

    monkeypatch.setattr("aitwin.neural.generate_neural", generate)
    with Vault.create(tmp_path / "owner.db", "pass") as vault:
        barn = vault.add(_source("red", description="Barn", uses=["create"]))
        disliked = vault.add(
            _source("red", description="Truck", uses=["create"], reaction="negative")
        )
        result = journey.run(parser().parse_args(command), vault)
        assert result["assistance"]["query"] == ""
        assert result["assistance"]["evidence_ids"] == [barn]
        assert [row["id"] for row in result["assistance"]["exclusions"]] == [disliked]
        assert result["generation"]["cue_modalities"] == ["image"]
        assert cue.name not in json.dumps(result) and len(vault.records()) == 2
    with Image.open(output) as rendered:
        assert rendered.size == (64, 64)


def test_blind_contrast_uses_both_cues_and_keeps_them_out_of_metadata(tmp_path, monkeypatch):
    image_path = tmp_path / "private-paired-image.png"
    audio_path = tmp_path / "private-paired-audio.wav"
    _frame("red").save(image_path)
    with wave.open(str(audio_path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(_tone(200).tobytes())
    packet_path, key_path = tmp_path / "pair.zip", tmp_path / "facilitator.json"
    command = [
        "contrast",
        "--cue-image",
        str(image_path),
        "--cue-audio",
        str(audio_path),
        "--context",
        "illustrate memories",
        "--output",
        str(packet_path),
        "--key-file",
        str(key_path),
        "--size",
        "64",
    ]
    monkeypatch.setattr("builtins.input", lambda: pytest.fail("Media-only cue requested text"))
    with Vault.create(tmp_path / "owner.db", "pass") as vault:
        both = vault.add(_source("red", description="Barn", uses=["create"]))
        image_only = vault.add(_source("red", pitch=1500, description="Truck", uses=["create"]))
        audio_only = vault.add(_source("blue", description="Stream", uses=["create"]))
        withheld = vault.add(_source("red", description="Door", uses=["recall"]))
        revision = vault.revision()
        result = contrast.run(parser().parse_args(command), vault)
        assert vault.revision() == revision
    assert result == json.loads(key_path.read_text(encoding="utf-8"))
    assert result["cue_modalities"] == ["image", "audio"] and result["query"] == ""
    assert {arm["condition"] for arm in result["images"].values()} == {"baseline", "personal"}
    assert all(arm["evidence_ids"] == [both] for arm in result["images"].values())
    for private in (
        image_path.name,
        audio_path.name,
        image_only,
        audio_only,
        withheld,
        "cue_similarity",
    ):
        assert private not in json.dumps(result)
    with ZipFile(packet_path) as packet:
        assert packet.namelist() == ["A.png", "B.png"]
        for name in packet.namelist():
            with Image.open(io.BytesIO(packet.read(name))) as rendered:
                assert rendered.info == {"Description": "Generated scene from HumanAI Twin"}
    for private in (b"cue_modalities", image_path.name.encode(), audio_path.name.encode()):
        assert private not in packet_path.read_bytes()
