"""Exercise approved gaze-derived appearance through retrieval and image creation."""

import json
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from aitwin import contrast, journey, neural, sensory_cue
from aitwin.capture import observation
from aitwin.cli import parser
from aitwin.model import PersonalModel
from aitwin.preferences import comparison
from aitwin.sensory_cue import SensoryCue
from aitwin.vault import Vault
from aitwin.visual_memory import GAZE_VISUAL_MEMORY, encode_visual, render_visual
from aitwin.workflow import LiveTwin


def _striped(vertical):
    row, column = np.indices((64, 64))
    luminance = np.where(((column if vertical else row) // 4) % 2, 238, 17)
    return encode_visual(Image.fromarray(luminance.astype(np.uint8)).convert("RGB"))


def _source(full_frame, region=None, **options):
    features = {"visual_memory": full_frame}
    if region is not None:
        features[GAZE_VISUAL_MEMORY] = region
    return observation("Forest stream", features=features, **options)


def test_gaze_cue_and_render_follow_current_approval_and_removal(tmp_path):
    vertical, horizontal = _striped(True), _striped(False)
    cue = SensoryCue(image=horizontal)
    with Vault.create(tmp_path / "owner.db", "pass") as vault:
        owner = vault.add(_source(vertical, horizontal, uses=["create", "recall"]))
        recall_only = vault.add(_source(vertical, horizontal, uses=["recall"]))
        vault.add(_source(vertical, horizontal))
        negative = vault.add(_source(vertical, horizontal, reaction="negative", uses=["create"]))
        live = LiveTwin(vault)
        twin = live.current()
        brief = twin.assist("forest", "draw", cue=cue, visual=True)
        assert brief["evidence_ids"] == [owner]
        assert brief["evidence"][0]["appearance_scope"] == "gaze-selected region"
        assert brief["ranking"][0]["cue_similarity"] == {"image": pytest.approx(1)}
        assert [item["id"] for item in brief["exclusions"]] == [negative]
        assert "spectrum" not in json.dumps(brief)
        recall = twin.assist("", "remember", purpose="recall", cue=cue)
        assert set(recall["evidence_ids"]) == {owner, recall_only}

        record = vault.get(owner)
        original = {**record, "features": {"visual_memory": vertical}}
        gaze_pattern, _ = render_visual([record], [owner], size=64, seed=17)
        ordinary_pattern, _ = render_visual([original], [owner], size=64, seed=17)
        assert gaze_pattern.tobytes() != ordinary_pattern.tobytes()
        guide, _, _, _ = neural._conditions(
            brief, vault.records(), weights=brief["weights"], seed=17, size=64
        )
        assert guide.tobytes() == gaze_pattern.tobytes()

        vault.replace(owner, {key: value for key, value in original.items() if key != "id"})
        assert live.current().assist("forest", "draw", cue=cue)["evidence_ids"] == []
        with pytest.raises(ValueError, match="vault or activity changed"):
            journey.export(live, brief, tmp_path / "stale.png", seed=17, size=64)
        assert not (tmp_path / "stale.png").exists()
        replacement = live.current().assist("forest", "draw", visual=True)
        assert "appearance_scope" not in replacement["evidence"][0]
        output = tmp_path / "ordinary.png"
        journey.export(live, replacement, output, seed=17, size=64)
        with Image.open(output) as image:
            assert image.tobytes() == ordinary_pattern.tobytes()
            assert image.info == {"Description": "Generated scene from HumanAI Twin"}

        vault.withdraw([owner], revision=vault.revision(), use="create")
        assert live.current().assist("forest", "draw", visual=True)["evidence_ids"] == []
        assert (
            owner in live.current().assist("forest", "remember", purpose="recall")["evidence_ids"]
        )


def test_lazy_gaze_vector_skips_invalid_descriptors_and_detaches_valid_copy(monkeypatch):
    vertical, horizontal = _striped(True), _striped(False)
    held = {**_source(vertical, horizontal, uses=["recall"]), "id": "held"}
    invalid = {
        **_source(vertical, {**horizontal, "spectrum": [-1] * 56}, uses=["recall"]),
        "id": "invalid",
    }
    extra = {
        **_source(vertical, {**horizontal, "coordinate": [1, 2]}, uses=["recall"]),
        "id": "extra",
    }
    gaze_cue, whole_cue = SensoryCue(image=horizontal), SensoryCue(image=vertical)
    calls = []
    original = sensory_cue._VECTORS["image"]

    def vector(descriptor):
        calls.append(descriptor["version"])
        return original(descriptor)

    monkeypatch.setitem(sensory_cue._VECTORS, "image", vector)
    model = PersonalModel([held, invalid, extra])
    assert len(model.recall("forest")) == 3 and not calls
    horizontal["spectrum"][:] = vertical["spectrum"]
    assert [row["id"] for row in model.recall(cue=gaze_cue)] == ["held"]
    assert {row["id"] for row in model.recall(cue=whole_cue)} == {"extra", "invalid"}
    assert calls == [1, 1, 1, 1]


def test_activity_choice_uses_approved_gaze_appearance_and_ordinary_fallback(tmp_path):
    vertical, horizontal = _striped(True), _striped(False)
    with Vault.create(tmp_path / "owner.db", "pass") as vault:
        winner = vault.add(_source(vertical, horizontal, uses=["create"]))
        vault.add(_source(vertical, vertical, uses=["create"]))
        live = LiveTwin(vault)
        teaching = live.current().assist("forest", "draw", visual=True)
        comparison(vault, teaching, winner)
        matching = vault.add(_source(vertical, horizontal, uses=["create"]))
        different = vault.add(_source(vertical, vertical, uses=["create"]))
        recalled = live.current().assist("forest", "draw", visual=True, limit=4)
        utilities = {row["id"]: row["choice_utility"] for row in recalled["ranking"]}
        assert utilities[matching] > utilities[different]
        record = _source(vertical, uses=["create"])
        vault.replace(matching, record)
        updated = live.current().assist("forest", "draw", visual=True, limit=4)
        utilities = {row["id"]: row["choice_utility"] for row in updated["ranking"]}
        assert utilities[matching] == pytest.approx(utilities[different])


def test_contrast_participant_packet_has_no_gaze_evidence(tmp_path):
    vertical, horizontal = _striped(True), _striped(False)
    bundle = tmp_path / "packet.zip"
    arguments = parser().parse_args(
        ["contrast", "forest", "--context", "draw", "--output", str(bundle), "--size", "64"]
    )
    with Vault.create(tmp_path / "owner.db", "pass") as vault:
        owner = vault.add(_source(vertical, horizontal, uses=["create"]))
        contrast.run(arguments, vault)
    with ZipFile(bundle) as packet:
        assert packet.namelist() == ["A.png", "B.png"]
        assert owner.encode() not in packet.comment
        for name in packet.namelist():
            with packet.open(name) as member, Image.open(member) as image:
                assert image.info == {"Description": "Generated scene from HumanAI Twin"}


def test_activity_worker_gets_only_effective_appearance(tmp_path):
    ui = pytest.importorskip("aitwin.activity_ui")
    vertical, horizontal = _striped(True), _striped(False)
    with Vault.create(tmp_path / "owner.db", "pass") as vault:
        eligible = _source(vertical, horizontal, uses=["create"])
        eligible["features"]["private-control"] = "unrelated data"
        approved = vault.add(eligible)
        vault.add(_source(vertical, horizontal, uses=["recall"]))
        twin = LiveTwin(vault).current()
        brief = twin.assist("forest", "draw", require_guide=True)
        brief_input, records = json.loads(ui._generation_input(twin, brief))
        assert brief_input["evidence_ids"] == [approved]
        assert records[0]["features"] == {GAZE_VISUAL_MEMORY: horizontal}
        assert len(records) == 1
