from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from PIL import Image

from aitwin import neural
from aitwin.visual_memory import encode_visual


def experience(uid, description, color, **extra):
    return {
        "id": uid,
        "description": description,
        "reaction": "positive",
        "uses": ["create"],
        "features": {"visual_memory": encode_visual(Image.new("RGB", (8, 8), color))},
        **extra,
    }


def brief_for(records):
    return {
        "query": "Depict a clearing",
        "evidence_ids": [r["id"] for r in records],
        "evidence": [{k: r[k] for k in ("id", "description", "reaction")} for r in records],
    }


@pytest.fixture
def backend(tmp_path, monkeypatch):
    (tmp_path / "model_index.json").write_text("{}")
    traces = []

    class Tokenizer:
        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, enable_thinking
        ):
            assert not tokenize and add_generation_prompt and not enable_thinking
            return "<user> " + messages[0]["content"] + " <assistant>"

        def __call__(self, text, *, truncation, verbose):
            assert not truncation and not verbose
            return {"input_ids": text.split()}

    class Pipeline:
        tokenizer = Tokenizer()

        def __call__(self, **options):
            traces.append(options)
            # The stub returns its reference image so edits in guide construction stay observable.
            return SimpleNamespace(images=[options["image"]])

    torch = SimpleNamespace(
        inference_mode=nullcontext,
        Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: seed),
    )
    monkeypatch.setattr(neural, "_load", lambda folder, device: (Pipeline(), torch))
    return tmp_path, traces


def test_neural_uses_only_active_reviewed_evidence(backend):
    folder, calls = backend
    rows = [
        experience("a", "pine path", "#335533"),
        experience("b", "willow path", "#448855"),
        experience("hidden", "private-crossing", "#dd7744", uses=["recall"]),
        experience("omit", "irrelevant-private", "#112233"),
        experience("heard", "rippling water", "#112233", modality="audio", features={}),
    ]
    brief = brief_for(rows)
    out = folder / "generated.png"
    info = neural.render_neural(
        brief, rows, out, folder, weights={"a": 3, "b": 1, "hidden": 100, "heard": 1}
    )
    assert info["evidence_ids"] == ["a", "b", "heard"]
    assert info["guide"]["evidence_ids"] == ["a", "b"] and info["weights"] == {
        "a": 0.75,
        "b": 0.25,
    }
    assert len(calls) == 1
    opts = calls[0]
    assert all(
        phrase in opts["prompt"]
        for phrase in ("pine path", "willow path", "rippling water", brief["query"])
    )
    assert "private" not in opts["prompt"]
    assert opts["image"].size == (512, 512) and opts["num_inference_steps"] == 4
    assert opts["guidance_scale"] == 1.0 and opts["generator"] == 0
    with Image.open(out) as im:
        assert im.info == {"Description": "Generated scene from HumanAI Twin"}
    with pytest.raises(FileExistsError):
        neural.render_neural(brief, rows, out, folder)


def test_changed_observation_and_long_input_prevent_export(backend, capsys):
    folder, calls = backend
    rows = [experience("a", "private-old-place", "#ffaa88")]
    brief = brief_for(rows)
    with pytest.raises(ValueError, match="creation brief"):
        neural.render_neural({**brief, "purpose": "recall"}, rows, folder / "a.png", folder)
    with pytest.raises(ValueError, match="changed"):
        neural.render_neural(
            brief, [{**rows[0], "description": "different"}], folder / "a.png", folder
        )
    rows[0]["description"] = "private-word " * 520
    with pytest.raises(ValueError, match="512 tokens"):
        neural.render_neural(brief_for(rows), rows, folder / "b.png", folder)
    assert not calls and not list(folder.glob("*.png"))
    assert "private" not in repr(capsys.readouterr())


def test_repeated_draws_share_checkpoint_and_reset_the_seed(backend, monkeypatch):
    folder, calls = backend
    load = neural._load
    loads = []

    def count_loads(folder, device):
        loads.append((folder, device))
        return load(folder, device)

    monkeypatch.setattr(neural, "_load", count_loads)
    renderer = neural.KleinRenderer(folder)
    for description in ("pine path", "willow path"):
        rows = [experience("a", description, "#335533")]
        renderer.generate(brief_for(rows), rows, seed=7)
    assert loads == [(folder, "cpu")]
    assert [call["generator"] for call in calls] == [7, 7]
    assert "willow path" in calls[1]["prompt"] and "pine path" not in calls[1]["prompt"]
