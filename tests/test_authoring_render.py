import io
from copy import deepcopy

import numpy as np
import pytest
from PIL import Image

from aitwin import authoring_render
from aitwin.authoring_render import render_attempt, warm_authoring
from aitwin.capture import observation
from aitwin.preferences import comparison, reset_preferences
from aitwin.vault import Vault, VaultError
from aitwin.visual_memory import descriptor_from, encode_visual
from aitwin.workflow import LiveTwin

CUE = "bracken stream"
PROMPT = "angular geometry"
CONTEXT = "stream illustration"
PASSPHRASE = "test-authoring"
DISCLOSURE = {"Description": "Generated scene from HumanAI Twin"}


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "owner.vault"
    with Vault.create(path, PASSPHRASE) as vault:
        y, x = np.indices((32, 32))
        features = []
        for axis in (x, y):
            with Image.fromarray(np.uint8(axis // 4 % 2 * 255)) as image:
                features.append({"visual_memory": encode_visual(image)})
        allowed = vault.add_many(
            observation(f"{CUE} {tree}", uses=("create",), features=features[i])
            for i, tree in enumerate(("cedar", "birch"))
        )
        excluded = vault.add_many(
            [
                observation(CUE, uses=("recall",), features=features[0]),
                observation(CUE, uses=("create",), reaction="negative", features=features[0]),
                observation(PROMPT, uses=("create",), features=features[1]),
            ]
        )
        yield vault, path, allowed, excluded


def attempt(vault, **overrides):
    options = {
        "source_revision": vault.revision(),
        "retrieval_cue": CUE,
        "authored_prompt": PROMPT,
        "context": CONTEXT,
        "condition": "feedback",
        "seed": 7,
        "size": 64,
        "limit": 2,
    }
    return render_attempt(vault, **{**options, **overrides})


class Renderer:
    def __init__(self):
        self.calls = []
        self.image = None

    def generate(self, brief, records, *, weights, seed, size):
        self.calls.append((deepcopy(brief), [row["id"] for row in records], weights, seed, size))
        self.image = Image.new("RGB", (size, size), color="#18293a")
        self.image.info["icc_profile"] = brief["query"].encode("utf-8")
        self.image.info["note"] = CUE
        return self.image, {"model": "probe"}


def test_warmup_uses_only_a_synthetic_guide_and_closes_the_image():
    class GuideRenderer(Renderer):
        def generate(self, brief, records, **controls):
            [record] = records
            assert record["uses"] == ["create"] and descriptor_from(record) is not None
            assert brief["evidence"] == [
                {key: record[key] for key in ("id", "description", "reaction")}
            ]
            return super().generate(brief, records, **controls)

    renderer = GuideRenderer()
    warm_authoring(renderer, 64)
    [(brief, records, weights, seed, size)] = renderer.calls
    assert brief["query"] == "Draw a simple geometric composition."
    assert brief["evidence_ids"] == records == ["warm-up-guide"]
    assert weights == {"warm-up-guide": 1.0} and (seed, size) == (0, 64)
    with pytest.raises(ValueError, match="closed"):
        renderer.image.getpixel((0, 0))


def test_prompt_edits_reach_neural_generation_after_fixed_retrieval(source):
    vault, path, allowed, excluded = source
    renderer = Renderer()
    options = {"renderer": renderer, "condition": "baseline"}
    first, first_trace = attempt(vault, **options)
    revised_prompt = "alternating red and silver polygons"
    second, second_trace = attempt(vault, authored_prompt=revised_prompt, **options)

    assert first_trace["retrieval_cue"] == second_trace["retrieval_cue"] == CUE
    assert first_trace["authored_prompt"] == PROMPT
    assert second_trace["authored_prompt"] == revised_prompt
    assert first_trace["ranking"] == second_trace["ranking"]
    ids = first_trace["evidence_ids"]
    assert ids == second_trace["evidence_ids"] and set(ids) == set(allowed)
    assert first_trace["weights"] == second_trace["weights"]
    for call, prompt in zip(renderer.calls, (PROMPT, revised_prompt), strict=True):
        brief, records, weights, seed, size = call
        assert brief["query"] == prompt and brief["purpose"] == "create"
        assert brief["evidence_ids"] == records == ids
        assert [row["id"] for row in brief["evidence"]] == ids
        assert not set(records) & set(excluded)
        assert weights == first_trace["weights"] and (seed, size) == (7, 64)
    for png in first, second:
        with Image.open(io.BytesIO(png)) as image:
            image.load()
            assert image.format == "PNG" and image.size == (64, 64)
            assert image.info == DISCLOSURE
        assert PROMPT.encode() not in png and CUE.encode() not in png
        assert revised_prompt.encode() not in png
    assert set(path.parent.iterdir()) == {path}


def test_rehearsal_uses_retrieval_and_feedback_without_text_conditioning(source):
    vault, _, allowed, _ = source
    baseline, control = attempt(vault, condition="baseline")
    edited, rehearsal = attempt(vault, condition="baseline", authored_prompt="different words")
    assert baseline == edited
    assert rehearsal["generation"] == control["generation"]
    offer = LiveTwin(vault).current().assist(CUE, CONTEXT, visual=True, limit=2)
    decision = comparison(vault, offer, allowed[0])
    _, learned = attempt(vault)
    assert learned["weights"][allowed[0]] > control["weights"][allowed[0]]
    assert {item["comparison_id"] for row in learned["ranking"] for item in row["feedback"]} == {
        decision
    }
    _, after_comparison = attempt(vault, condition="baseline")
    assert after_comparison["ranking"] == control["ranking"]

    marker = reset_preferences(vault, CONTEXT, "create", expected_revision=vault.revision())
    _, after_reset = attempt(vault)
    assert after_reset["preference_reset"]["id"] == marker
    assert after_reset["weights"] == control["weights"]
    _, baseline_after_reset = attempt(vault, condition="baseline")
    assert "preference_reset" not in baseline_after_reset


def test_source_edit_during_render_rejects_bytes(source):
    vault, path, allowed, _ = source

    class WithdrawingRenderer(Renderer):
        def generate(self, *args, **kwargs):
            image, trace = super().generate(*args, **kwargs)
            with Vault.open(path, PASSPHRASE) as another:
                another.withdraw([allowed[0]], revision=another.revision(), use="create")
            return image, trace

    renderer = WithdrawingRenderer()
    with pytest.raises(VaultError, match="changed"):
        attempt(vault, renderer=renderer)
    assert len(renderer.calls) == 1
    with pytest.raises(ValueError, match="closed"):
        renderer.image.getpixel((0, 0))


def test_stale_source_revision_fails_before_fitting(source, monkeypatch):
    vault, _, allowed, _ = source
    revision = vault.revision()
    vault.forget(allowed[0])

    def unexpected_fit(*_args, **_options):
        pytest.fail("Fitting read a revision other than the one reviewed for this session.")

    monkeypatch.setattr(authoring_render, "Twin", unexpected_fit)
    with pytest.raises(VaultError, match="changed"):
        attempt(vault, source_revision=revision)


@pytest.mark.parametrize("prompt", [None, 12, " \t"])
def test_invalid_authored_prompt_fails_before_render(source, prompt):
    vault, _, _, _ = source
    renderer = Renderer()
    with pytest.raises(ValueError, match="authored prompt"):
        attempt(vault, authored_prompt=prompt, renderer=renderer)
    assert not renderer.calls


def test_mismatched_dimensions_fail_and_close_renderer_image(source):
    vault, _, _, _ = source

    class WrongSizeRenderer(Renderer):
        def generate(self, *args, **kwargs):
            return super().generate(*args, **{**kwargs, "size": 80})

    renderer = WrongSizeRenderer()
    with pytest.raises(ValueError, match="unexpected image size"):
        attempt(vault, renderer=renderer)
    with pytest.raises(ValueError, match="closed"):
        renderer.image.getpixel((0, 0))
