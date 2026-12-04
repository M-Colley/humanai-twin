import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from PIL import Image

from aitwin.generation import render_flux


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    (tmp_path / "model_index.json").write_text("{}")
    conditions = []

    def tokenize(text, *, truncation, verbose):
        assert truncation is False and verbose is False
        return {"input_ids": [0, *text.split(), 1]}

    class Pipeline:
        tokenizer = staticmethod(tokenize)
        tokenizer_2 = staticmethod(tokenize)
        tokenizer_max_length = 77

        @classmethod
        def from_pretrained(cls, path, **opts):
            assert path == str(tmp_path.resolve())
            assert opts["local_files_only"] and opts["use_safetensors"]
            return cls()

        def to(self, device):
            return self

        def __call__(self, **opts):
            conditions.append(opts)
            return SimpleNamespace(images=[Image.new("RGB", (64, 64))])

    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(FluxPipeline=Pipeline))
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            float32="float32",
            inference_mode=nullcontext,
            Generator=lambda device: SimpleNamespace(manual_seed=lambda seed: seed),
        ),
    )
    return tmp_path, conditions


@pytest.mark.parametrize(
    ("cue", "description"),
    [
        ("synthetic-private " * 80, "short"),
        ("short", "synthetic-private " * 260),
    ],
)
def test_oversized_condition_reports_only_length_guidance(checkpoint, cue, description, capsys):
    folder, calls = checkpoint
    brief = {"query": cue, "evidence": [{"id": "private-id", "description": description}]}
    with pytest.raises(ValueError, match="Shorten") as failure:
        render_flux(brief, folder, folder / "output.png")
    assert "synthetic-private" not in str(failure.value)
    assert not capsys.readouterr().err
    assert not calls and not (folder / "output.png").exists()


def test_every_selected_description_reaches_the_encoder(checkpoint):
    folder, calls = checkpoint
    brief = {
        "query": "forest",
        "evidence": [
            {"id": "private-one", "description": "I encountered birches."},
            {"id": "private-two", "description": "I followed a stream."},
        ],
        "exclusions": [{"id": "private-three", "reason": "unwanted secret"}],
        "scene": {"controls": {"mist": True}},
    }
    out = render_flux(brief, folder, folder / "output.png")
    assert out.is_file() and len(calls) == 1
    assert calls[0]["prompt"] == "forest"
    assert calls[0]["prompt_2"] == "forest. mist. I encountered birches. I followed a stream."
