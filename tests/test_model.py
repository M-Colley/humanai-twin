import numpy as np
import pytest
from PIL import Image

from aitwin import model as model_module
from aitwin.model import PersonalModel, grounded_brief, render_scene
from aitwin.semantic import MiniLMEncoder


def episode(
    key, description, *, reaction="unspecified", tags=None, uses=("recall", "create"), **extra
):
    return dict(
        id=key,
        occurred_at="2026-03-06T12:00:00Z",
        modality="text",
        description=description,
        reaction=reaction,
        tags=tags or [],
        uses=uses,
        **extra,
    )


def test_reactions_change_ranking_for_unrated_episodes():
    a = episode("a", "forest amber")
    b = episode("b", "forest copper")
    ratings = [
        episode("c", "copper", reaction="positive"),
        episode("d", "amber", reaction="negative"),
    ]
    hits = PersonalModel([a, b, *ratings]).recall("show me a picture of the forest")
    assert [h["id"] for h in hits] == ["b", "a"]
    assert hits[0]["lexical_similarity"] == hits[1]["lexical_similarity"]
    assert hits[0]["preference_score"] > 0 > hits[1]["preference_score"]
    assert all(h["matched_terms"] == ["forest"] for h in hits)
    assert [h["id"] for h in PersonalModel([a, b]).recall("forest")] == ["a", "b"]
    baseline = PersonalModel([a, b, *ratings], preference_weight=0.0)
    assert [h["id"] for h in baseline.recall("forest")] == ["a", "b"]
    assert baseline.brief("amber")["exclusions"][0]["id"] == "d"


def test_use_permissions_and_exclusions_apply_before_fitting():
    common = episode("both", "forest moss")
    recall = episode("recall", "forest moss", reaction="positive", uses=["recall"])
    create = episode("create", "forest moss", reaction="negative", uses=["create"])
    denied = episode("denied", "forest moss", uses=[])
    unknown = {k: v for k, v in episode("unknown", "forest moss").items() if k != "uses"}
    model = PersonalModel([common, recall, create, denied, unknown])
    assert model.recall("woodland") == PersonalModel([common, recall]).recall("woodland")
    assert model.brief("woodland") == PersonalModel([common, create]).brief("woodland")
    assert model.brief("woodland")["evidence_ids"] == ["both"]
    assert model.brief("woodland")["exclusions"][0]["id"] == "create"
    removed = PersonalModel([common, recall, create], excluded_ids=["recall", "create"])
    assert removed.recall("forest") == PersonalModel([common]).recall("forest")
    assert removed.brief("forest") == PersonalModel([common]).brief("forest")


def test_brief_quotes_citations_and_suppresses_negative_or_unrelated_details():
    records = [
        episode("keep", "A brook passed the limestone hut.", tags=["rocks"]),
        episode(
            "dislike", "The stream crossed a private address.", reaction="negative", tags=["snow"]
        ),
        episode("irrelevant", "I took a train to Bristol.", reaction="positive"),
    ]
    b = PersonalModel(records).brief("stream")
    assert b["text"] == "[keep] A brook passed the limestone hut."
    assert b["evidence_ids"] == ["keep"]
    assert b["exclusions"] == [
        {"id": "dislike", "reason": "Owner recorded a negative reaction to this episode."}
    ]
    assert "private address" not in str(b)
    assert "Bristol" not in str(b)
    assert b["scene"]["controls"] == {"rocks": True}
    assert b["scene"]["sources"] == {"rocks": "keep"}


@pytest.mark.parametrize("negative_count", [0, 1, 11])
@pytest.mark.parametrize("semantic", [False, True])
def test_brief_matches_full_ranking_while_copying_only_chosen_evidence(
    monkeypatch, negative_count, semantic
):
    class Encoder(MiniLMEncoder):
        def __init__(self):
            self.calls = []

        def encode(self, texts):
            self.calls.append(list(texts))
            return np.array([[0.0, 1.0] if "indoor" in t else [1.0, 0.0] for t in texts])

    encoder = Encoder() if semantic else None
    records = [
        episode(
            f"bridge-{i:03}",
            "bridge under trees" if i % 3 else "bridge",
            reaction="positive" if i % 7 == 0 else "unspecified",
            tags=["rocks"],
        )
        for i in reversed(range(160))
    ]
    records.extend(
        episode(f"disliked-{i:02}", "bridge" if i % 2 else "railway bridge", reaction="negative")
        for i in reversed(range(negative_count))
    )
    records.extend(
        [
            episode("unrelated", "indoor kitchen", reaction="negative"),
            episode("semantically-blocked", "indoor bridge"),
            episode("semantic-only", "outdoor crossing"),
            episode("withheld", "bridge", reaction="negative", uses=["recall"]),
        ]
    )
    model = PersonalModel(records, semantic_model=encoder)
    query, limit = "bridge", 3
    # Reconstruct the original brief from the complete score/ID order in each category.
    hits = model.candidates(query, "create", limit=len(records))
    selected = [row for row in hits if row["reaction"] != "negative"][:limit]
    excluded = [row["id"] for row in hits if row["reaction"] == "negative"][:limit]
    expected = grounded_brief(query, selected, excluded)

    copies = []
    copy_record = model_module.deepcopy

    def counted(row):
        copies.append(row["id"])
        return copy_record(row)

    monkeypatch.setattr(model_module, "deepcopy", counted)
    if encoder:
        encoder.calls.clear()
    assert model.brief(query, limit) == expected
    assert copies == expected["evidence_ids"]
    if encoder:
        assert encoder.calls == [[query]]


def test_empty_unknown_negative_only_and_unsupported(tmp_path):
    for records in (
        [],
        [episode("stop", "the")],
        [episode("x", "kitchen")],
        [episode("neg", "forest", reaction="negative")],
    ):
        b = PersonalModel(records).brief("forest")
        assert not b["evidence_ids"]
        assert "No eligible" in b["text"]
        with pytest.raises(ValueError, match="evidence"):
            render_scene(b, tmp_path / "empty.png")
    b = PersonalModel([episode("k", "kitchen")]).brief("kitchen")
    assert b["evidence_ids"] == ["k"]
    with pytest.raises(ValueError, match="forest and stream"):
        render_scene(b, tmp_path / "unsupported.png")
    assert not list(tmp_path.iterdir())


def test_personalized_pixels_deletion_and_no_private_png_metadata(tmp_path):
    cue = "a stream through a forest"
    generic = episode("base", "A forest stream.")
    personal = episode(
        "color",
        "The forest stream beyond my private hut.",
        reaction="positive",
        tags=["autumn", "pine", "rocks", "rapids"],
        features={"palette": ["#DB9112", "invalid"]},
    )
    b = PersonalModel([generic, personal]).brief(cue)
    assert set(b["scene"]["sources"].values()) == {"color"}
    assert b["scene"]["controls"]["palette"] == ["#db9112"]
    p = render_scene(b, tmp_path / "owner.png")
    with Image.open(p) as img:
        assert img.format == "PNG"
        assert img.size == (768, 512)
        assert img.info == {"Description": "Generated scene from HumanAI Twin"}
    assert b"private hut" not in p.read_bytes()
    with pytest.raises(FileExistsError):
        render_scene(b, p)
    g = render_scene(
        PersonalModel([generic]).brief(cue), tmp_path / "baseline.png", allow_generic=True
    )
    assert g.read_bytes() != p.read_bytes()
    deleted = PersonalModel([personal, generic], excluded_ids=["color"])
    d = render_scene(deleted.brief(cue), tmp_path / "after.png", allow_generic=True)
    assert g.read_bytes() == d.read_bytes()


def test_export_requires_an_applicable_visual_control(tmp_path):
    record = episode("one", "A forest and stream", tags=["rapids"])
    brief = PersonalModel([record]).brief("forest")
    assert not brief["scene"]["sources"]
    with pytest.raises(ValueError, match="scene tag"):
        render_scene(brief, tmp_path / "unused.png")


def test_recall_returns_immutable_snapshot_and_rejects_bad_arguments():
    source = episode("r", "forest", tags=["pine"])
    model = PersonalModel([source])
    source["tags"].append("mist")
    model.recall("forest")[0]["tags"].append("rocks")
    assert model.recall("forest")[0]["tags"] == ["pine"]
    for query, limit in [("", 5), ("forest", 0), ("forest", True)]:
        with pytest.raises(ValueError):
            model.recall(query, limit)
    with pytest.raises(ValueError):
        PersonalModel([source, source])
    with pytest.raises(ValueError):
        PersonalModel([episode("r", "forest", uses="create")])


def test_semantic_gate_and_use_permissions(tmp_path):
    class FixedEncoder(MiniLMEncoder):
        def __init__(self):
            self.encoded = []

        def encode(self, texts):
            self.encoded.extend(texts)
            return np.array([[1.0, 0.0] if "video" not in t else [0.0, 1.0] for t in texts])

    encoder = FixedEncoder()
    records = [
        episode("x", "brook"),
        episode("y", "creek", uses=["recall"]),
        episode("z", "hidden", uses=[]),
    ]
    model = PersonalModel(records, semantic_model=encoder)
    assert [h["id"] for h in model.recall("watercourse")] == ["x", "y"]
    assert model.brief("watercourse")["evidence_ids"] == ["x"]
    assert model.recall("video brook") == []
    assert all("hidden" not in s for s in encoder.encoded)
    with pytest.raises(ValueError, match="threshold"):
        PersonalModel(records, semantic_threshold=float("nan"))
    with pytest.raises(ValueError, match="onnx/model.onnx"):
        PersonalModel(records, semantic_model=tmp_path)
