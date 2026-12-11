import numpy as np
import pytest
from PIL import Image

from aitwin import preferences
from aitwin.capture import observation
from aitwin.preferences import source_ref
from aitwin.visual_memory import encode_visual
from aitwin.workflow import Twin


def image_features(axis):
    pixels = ((axis // 4) % 2 * 255).astype(np.uint8)
    return {"visual_memory": encode_visual(Image.fromarray(pixels))}


def source(uid, cue, features, *, uses=("create",)):
    return {
        "id": uid,
        **observation(cue, occurred_at="2026-01-01T10:00:00Z", uses=uses, features=features),
    }


@pytest.mark.parametrize("visual_distractors", [True, False])
def test_preferred_last_of_40_tied_observations_is_first_for_any_limit(
    monkeypatch, visual_distractors
):
    y, x = np.indices((64, 64))
    good, other = image_features(x), image_features(y)
    a, b = source("a", "lesson", good), source("b", "lesson", other)
    decision = {
        "kind": "comparison",
        "purpose": "create",
        "id": "choice",
        "context": "print",
        "references": [source_ref(a), source_ref(b)],
        "winner": a["id"],
        "occurred_at": "2026-01-02T10:00:00Z",
    }
    distractor = other if visual_distractors else {}
    candidates = [source(f"new-{n:02}", "exhibit", distractor) for n in range(39)]
    candidates.append(source("new-39", "exhibit", good))
    # This matching visual source must remain ineligible even when a guide is required.
    prohibited = source("00-private", "exhibit", good, uses=("recall",))
    twin = Twin([a, b, decision, prohibited, *candidates], before="2026-01-03T10:00:00Z")
    monkeypatch.setattr(preferences, "_BATCH_SIZE", 12)
    sizes = []
    vectors = preferences._vectors

    def observe(rows):
        sizes.append(len(rows))
        return vectors(rows)

    monkeypatch.setattr(preferences, "_vectors", observe)
    short = twin.assist("exhibit", "print", limit=1)
    long = twin.assist("exhibit", "print", limit=16)
    guided = twin.assist("exhibit", "print", limit=1, require_guide=True)
    assert (
        short["evidence_ids"] == guided["evidence_ids"] == long["evidence_ids"][:1] == ["new-39"]
    )
    assert short["ranking"][0]["feedback"][0]["comparison_id"] == "choice"
    assert short["alternatives"] == long["alternatives"]
    assert "00-private" not in str((short, long, guided))
    assert sizes.count(12) >= 3 and max(sizes) <= 16  # Batched scoring plus final output vectors.


def test_mixed_modality_guide_after_first_batch_uses_one_fit(monkeypatch):
    y, x = np.indices((64, 64))
    good, other = image_features(x), image_features(y)
    a, b = source("a", "lesson", good), source("b", "lesson", other)
    choice = {
        "id": "decision",
        "kind": "comparison",
        "context": "print",
        "purpose": "create",
        "references": [source_ref(a), source_ref(b)],
        "winner": a["id"],
        "occurred_at": "2026-01-02T10:00:00Z",
    }
    records = [source(f"note-{i}", "exhibit", {}) for i in range(40)]
    records += [source("last-guide", "exhibit at harbour cargo crane pier", other)]
    twin = Twin([a, b, choice, *records], before="2026-01-03T10:00:00Z")
    monkeypatch.setattr(preferences, "_BATCH_SIZE", 12)
    calls = []
    fit = preferences._fit

    def counted(valid, sources):
        calls.append(len(valid))
        return fit(valid, sources)

    monkeypatch.setattr(preferences, "_fit", counted)
    result = twin.assist("exhibit", "print", limit=2, require_guide=True)
    assert calls == [1]
    assert result["evidence_ids"] == ["note-0", "last-guide"]
    assert result["ranking"][1]["feedback"][0]["comparison_id"] == "decision"


def test_repeated_and_opposing_choices_keep_individual_attribution():
    from sklearn.linear_model import LogisticRegression

    a, b = source("a", "pine forest", {}), source("b", "birch forest", {})
    sources = {"a": a, "b": b}
    decisions = [("one", "a", "b", 0.9), ("two", "b", "a", 0.3), ("three", "a", "b", 0.7)]
    fit = preferences._fit(decisions, sources)
    assert fit.differences.shape[0] == 2
    x, y = preferences._vectors([a, b])
    differences = np.vstack([x - y, y - x, x - y])
    weights = np.array([0.9, 0.3, 0.7])
    # Independent expanded teaching set supplies the numerical reference for pooled training.
    expanded = LogisticRegression(C=4, fit_intercept=False, tol=1e-9, max_iter=250).fit(
        np.vstack([differences, -differences]),
        [1, 1, 1, 0, 0, 0],
        sample_weight=np.tile(weights / 2, 2),
    )
    np.testing.assert_allclose(fit.coefficients, expanded.coef_[0], atol=1e-8)
    effects = fit.effects(x)
    assert effects[0] > effects[2] > 0 > effects[1]
    assert effects.sum() == pytest.approx(x @ fit.coefficients, abs=1e-7)


def test_selector_sees_final_learned_order_and_distinct_alternatives(monkeypatch):
    a = source("a", "birch bark", {}, uses=["recall"])
    b = source("b", "pine needles", {}, uses=["recall"])
    choice = {
        "id": "owner-choice",
        "purpose": "recall",
        "context": "walk",
        "references": [source_ref(a), source_ref(b)],
        "winner": "a",
        "occurred_at": "2026-01-02T10:00:00Z",
    }
    rows = [source(f"burst-{i:02}", "pine needles", {}, uses=["recall"]) for i in range(72)]
    rows += [source("next-visit", "pine needles", {}, uses=["recall"])]
    rows += [source("preferred", "birch bark", {}, uses=["recall"])]
    sources = {r["id"]: r for r in [*rows, a, b]}
    # Relevance scores tie at the input. The learned winner starts after nine batches.
    candidates = [{**row, "score": 0.5, "palette": ["#aabbcc"]} for row in rows]
    options = dict(
        context="walk", purpose="recall", at=preferences.instant("2026-01-03T00:00:00Z")
    )
    monkeypatch.setattr(preferences, "_BATCH_SIZE", 8)
    full, _ = preferences.rank(candidates, sources, [choice], limit=len(rows), **options)
    offered = []

    def select(ordered, capacity):
        assert capacity == 8
        offered.extend(ordered)
        representatives = {}
        for hit in offered:
            representatives.setdefault(hit["id"].split("-")[0], hit)
        return list(representatives.values())

    selected, alternatives = preferences.rank(
        candidates, sources, [choice], limit=3, select_representatives=select, **options
    )
    assert [r["id"] for r in offered] == [r["id"] for r in full]
    assert [r["score"] for r in offered] == pytest.approx([r["score"] for r in full])
    assert [r["id"] for r in selected] == ["preferred", "burst-00", "next-visit"]
    assert selected[0]["feedback"] == full[0]["feedback"]
    assert selected[0]["feedback"][0]["comparison_id"] == "owner-choice"
    assert all(r["palette"] == ["#aabbcc"] for r in selected)
    assert len(alternatives) == 2
    assert set(r["id"] for r in alternatives) <= {"preferred", "burst-00", "next-visit"}


def test_selector_without_teaching_reads_until_distinct_capacity(monkeypatch):
    rows = [source(f"burst-{i:02}", "same capture", {}, uses=["recall"]) for i in range(72)]
    rows += [
        source(f"visit-{i:02}", f"station visit {i}", {}, uses=["recall"]) for i in range(32)
    ]
    sources = {r["id"]: r for r in rows}
    examined = []

    def candidates():
        for row in rows:
            examined.append(row["id"])
            yield {**row, "score": 0.5}

    def select(ordered, capacity):
        chosen = {}
        for row in ordered:
            key = "burst" if row["id"].startswith("burst") else row["id"]
            chosen.setdefault(key, row)
            if len(chosen) == capacity:
                break
        return list(chosen.values())

    monkeypatch.setattr(preferences, "_BATCH_SIZE", 8)
    selected, alternatives = preferences.rank(
        candidates(),
        sources,
        [],
        context="walk",
        purpose="recall",
        at=preferences.instant(),
        limit=2,
        select_representatives=select,
    )
    assert [row["id"] for row in selected] == ["burst-00", "visit-00"]
    assert 79 <= len(examined) <= 80
    assert len(alternatives) == 2
    assert all(r["id"] == "burst-00" or r["id"].startswith("visit") for r in alternatives)


def test_selector_empty_input_and_incompatible_generation_guide():
    calls = []

    def select(ordered, capacity):
        calls.append((list(ordered), capacity))
        return []

    options = dict(
        at=preferences.instant(), limit=1, context="walk", select_representatives=select
    )
    assert preferences.rank([], {}, [], purpose="recall", **options) == ([], [])
    assert calls == [([], 8)]
    for purpose, guide_ids in [("create", None), ("recall", {"guide"})]:
        with pytest.raises(ValueError, match="Representative selection requires recall"):
            preferences.rank([], {}, [], purpose=purpose, guide_ids=guide_ids, **options)
