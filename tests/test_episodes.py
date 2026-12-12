from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from PIL import Image

from aitwin.capture import observation
from aitwin.episodes import (
    EpisodeSegmenter,
    ReviewSplit,
    remove_gaze_memory,
    review,
    segment,
    segment_field,
)
from aitwin.field_drafts import FieldDrafts
from aitwin.vault import Vault
from aitwin.visual_memory import GAZE_VISUAL_MEMORY, encode_visual


def sample(
    second, color="#204020", level=-30, description="Observed image colors: #204020.", **kwargs
):
    return observation(
        description,
        occurred_at=(datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=second)).isoformat(),
        modality="episode",
        features={"palette": [color], "rms_dbfs": level, "duration_seconds": 0.5},
        encoder="palette-v1 + pcm-summary-v1",
        **kwargs,
    )


def ranges(records):
    return [
        (r["features"]["episode"]["first_slot"], r["features"]["episode"]["last_slot"])
        for r in records
    ]


def test_one_sample_transition_and_distinct_gap_are_retained():
    drafts = [
        sample(0),
        sample(1),
        sample(2, color="#eeeefa"),
        sample(3),
        sample(4),
        sample(5, level=-5),
        sample(6, level=-6),
        sample(80, level=-6),
    ]
    events = segment(drafts, max_gap_seconds=5)
    assert ranges(events) == [(0, 1), (2, 2), (3, 4), (5, 6), (7, 7)]
    details = [r["features"]["episode"] for r in events]
    assert details[1]["boundary"]["distances"]["palette_rgb"] > 0.2
    assert details[3]["boundary"]["distances"]["rms_db"] == 25
    assert details[4]["boundary"] == {
        "reason": "sampling_gap",
        "between_starts_seconds": 74,
        "missing_slots": 0,
    }
    assert all(r["uses"] == [] and r["reaction"] == "unspecified" for r in events)


def test_field_reactions_are_singletons_even_when_neighboring_ratings_agree(tmp_path):
    drafts = [sample(i, description="Wooded stream") for i in range(5)]
    marks = [{"value": "positive", "slot": i, "offset_ms": 10 + i} for i in (1, 2)]
    for mark in marks:
        draft = drafts[mark["slot"]]
        draft["reaction"] = mark["value"]
        draft["features"]["field_reaction"] = mark
    report = {"slots": [{"status": "completed"} for _ in drafts]}
    plan = SimpleNamespace(aria=None, interval=1.0)

    with Vault.create(tmp_path / "owner.vault", "synthetic owner") as vault:
        review = FieldDrafts(vault, plan, None, drafts, report, grouped=True)
        assert ranges([review.preview()[0]]) == [(0, 0)]
        review.discard()
        for mark in marks:
            draft, originals, _ = review.preview()
            assert draft["features"]["episode"]["boundary"] == {"reason": "owner_reaction"}
            assert list(originals) == [mark["slot"]]
            assert draft["features"]["field_reaction"] == mark
            assert draft["reaction"] == "positive" and draft["uses"] == []
            assert len(vault.records()) == mark["slot"] - 1
            identifier, _ = review.save(draft)
            assert vault.get(identifier)["features"]["field_reaction"] == mark
        remaining, _, _ = review.preview()
        assert ranges([remaining]) == [(3, 4)] and remaining["reaction"] == "unspecified"
        assert "field_reaction" not in remaining["features"]


def test_episode_rejects_reaction_mark_for_another_sample():
    draft = sample(0, reaction="neutral")
    draft["features"]["field_reaction"] = {"value": "neutral", "slot": 1, "offset_ms": 2}
    with pytest.raises(ValueError, match="identify its own sample"):
        segment([draft])


def test_slow_drift_and_pcm_silence():
    drafts = [
        sample(i, color=f"#{v:02x}{v:02x}{v:02x}", level=None)
        for i, v in enumerate([0, 20, 40, 60, 80])
    ]
    events = segment(drafts + [sample(5, color="#505050", level=-40)])
    assert ranges(events) == [(0, 2), (3, 4), (5, 5)]
    assert events[0]["features"]["rms_dbfs"] is None
    assert events[0]["features"]["episode"]["representative_slot"] == 1


def test_user_words_survive_compression_and_owner_decisions_remain_separate():
    drafts = [
        sample(i, description=t, reaction=r, uses=u)
        for i, (t, r, u) in enumerate(
            [
                ("Speech transcript: I saw five trees today", "neutral", ["recall"]),
                ("Speech transcript: I saw ten trees today", "neutral", ["recall"]),
                ("Speech transcript: I saw ten trees today", "negative", ["recall"]),
                ("Speech transcript: I saw ten trees today", "negative", ["create"]),
            ]
        )
    ]
    events = segment(drafts)
    assert ranges(events) == [(0, 1), (2, 2), (3, 3)]
    assert events[0]["description"].splitlines() == [d["description"] for d in drafts[:2]]
    assert events[0]["features"]["episode"]["description_line_slots"] == [0, 1]
    assert events[1]["reaction"] == "negative"
    assert all(not e["uses"] for e in events)
    assert drafts[2]["uses"] == ["recall"]
    assert events[2]["features"]["episode"]["boundary"]["reason"] == "proposed_uses_changed"


def test_missing_fields_do_not_authorize_or_fuse_unobserved_intervals():
    drafts = [sample(t) for t in (0, 1, 2)]
    report = {
        "slots": [
            {"status": s} for s in ("failed", "completed", "completed", "missed", "completed")
        ]
    }
    events = segment_field(drafts, report)
    assert ranges(events) == [(1, 2), (4, 4)]
    assert events[0]["features"]["episode"]["boundary"]["missing_slots"] == 1
    assert events[1]["features"]["episode"]["boundary"]["missing_slots"] == 1
    with pytest.raises(ValueError):
        segment_field(drafts[1:], report)


def test_capacity_limits_state_bad_order_rejected_and_flush_resets():
    stream = EpisodeSegmenter(max_samples=2)
    assert stream.push(sample(5)) is None
    with pytest.raises(ValueError, match="event-time"):
        stream.push(sample(4))
    assert stream.push(sample(6)) is None
    done = stream.push(sample(7))
    assert ranges([done, stream.finish()]) == [(0, 1), (2, 2)]
    assert stream.finish() is None
    assert stream.push(sample(1)) is None
    assert ranges([stream.finish()]) == [(0, 0)]


def test_persisted_records_and_invalid_captures_rejected():
    with pytest.raises(ValueError, match="unsaved"):
        segment([dict(sample(0), id="saved")])
    with pytest.raises(ValueError, match="unsaved"):
        segment(segment([sample(0)]))
    with pytest.raises(ValueError, match="palette"):
        segment([dict(sample(0), features={"palette": ["invalid"]})])
    assert not segment([])
    raw = sample(0)
    raw["features"]["file_path"] = "not retained"
    assert "file_path" not in segment([raw])[0]["features"]


def test_a_long_annotation_cannot_make_an_unsavable_event():
    left = sample(0, description=("forest tree " * 1800).strip())
    right = sample(1, description=("tree forest " * 1800).strip())
    events = segment([left, right])
    assert ranges(events) == [(0, 0), (1, 1)]
    assert all(len(e["description"]) <= 32000 for e in events)


def test_owner_context_change_delimits_equivalent_sensory_samples():
    drafts = [
        sample(i, description="Speech transcript: We crossed the bridge.\nOwner note: " + note)
        for i, note in enumerate(("Do remember this", "Do remember this", "Do not remember this"))
    ]
    events = segment(drafts)
    assert ranges(events) == [(0, 1), (2, 2)]
    assert (
        events[1]["features"]["episode"]["boundary"]["reason"] == "annotation_or_encoder_changed"
    )


def test_split_then_skip_private_piece_and_save_edited_piece(monkeypatch):
    captured = [
        sample(i, description=label)
        for i, label in enumerate(
            ("forest calm pond", "forest calm pond east", "forest calm pond friend")
        )
    ]
    saved = []

    def save(draft, original):
        saved.append((draft, original))
        return "approved"

    answers = iter(
        [
            "x",
            "2",
            "n",
            "e",
            "A walk with my friend",
            "r",
            "positive",
            "t",
            "walk",
            "u",
            "create",
            "s",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    outcome = review(iter(captured), None, save=save)
    assert outcome == {
        "reviewed": 3,
        "episode_count": 2,
        "saved_ids": ["approved"],
        "slot_ids": {2: "approved"},
        "quit": False,
    }
    ((edited, source),) = saved
    assert edited["reaction"] == "positive" and edited["tags"] == ["walk"]
    assert edited["uses"] == ["create"] and source["uses"] == []
    assert edited["features"]["episode"]["description_line_slots"] == []
    assert source["features"]["episode"]["description_line_slots"] == [2]
    assert source["features"]["episode"]["boundary"]["reason"] == "owner_boundary"
    assert source["description"] == captured[2]["description"]
    assert "east" not in str(saved) and "episode" not in captured[0]["features"]


def test_early_quit_releases_stream_with_at_most_one_lookahead(monkeypatch):
    consumed = []

    def drafts():
        for index in range(50):
            consumed.append(index)
            yield sample(index)

    monkeypatch.setattr("builtins.input", lambda prompt: "q")
    assert review(drafts(), None, max_samples=3)["quit"]
    assert consumed == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="captured sample"):
        segment([sample(0)], cuts=[1])


def test_middle_descriptor_has_single_frame_provenance_and_strips_unknown_fields():
    descriptors = [encode_visual(Image.new("RGB", (16, 16), (v, v, v))) for v in (2, 17, 34)]
    drafts = [sample(i) for i in range(3)]
    for index, draft in enumerate(drafts):
        draft["features"].update(
            visual_memory=descriptors[index] | {"raw_pixels": [1, 2]}, rgb_offset_ns=100 * index
        )
    (event,) = segment(drafts)
    features = event["features"]
    assert features["visual_memory"] == descriptors[1]
    assert features["rgb_offset_ns"] == 100
    assert (
        features["episode"]["first_rgb_offset_ns"],
        features["episode"]["last_rgb_offset_ns"],
    ) == (0, 200)
    for malformed in [
        None,
        {"rgb_offset_ns": []},
        {"duration_seconds": {"pcm": [1]}},
        {"audio_status": "invalid"},
    ]:
        with pytest.raises(ValueError):
            segment([dict(sample(0), features=malformed)])


@pytest.mark.parametrize("split_on_save", [False, True])
def test_gaze_region_review_retains_the_representative_and_carries_removal_through_splits(
    monkeypatch, capsys, split_on_save
):
    drafts = [sample(i) for i in range(3)]
    view = encode_visual(Image.new("RGB", (8, 8), "green"))
    for draft, gaze_color in zip(drafts, ("red", "blue", "yellow"), strict=True):
        draft["features"].update(
            {
                "visual_memory": view,
                GAZE_VISUAL_MEMORY: encode_visual(Image.new("RGB", (8, 8), gaze_color)),
            }
        )
    plan = SimpleNamespace(aria=None, interval=1)
    report = {"slots": [{"status": "completed"} for _ in drafts]}
    field = FieldDrafts(None, plan, None, drafts, report, grouped=True)
    representative, _, _ = field.preview()
    assert (
        representative["features"][GAZE_VISUAL_MEMORY]
        == drafts[1]["features"][GAZE_VISUAL_MEMORY]
    )
    representative["features"] = remove_gaze_memory(representative["features"])
    requested_split = ReviewSplit((1,), "Review the two pieces.")
    if split_on_save:
        field._options["save"] = lambda _edited, _original: requested_split
        assert field.save(representative)[0] == requested_split
    else:
        field.split((1,), representative)
    for _ in range(2):
        features = field.preview()[0]["features"]
        assert GAZE_VISUAL_MEMORY not in features and features["visual_memory"] == view
        field.discard()

    answers = iter(("g", "s", "s", "s") if split_on_save else ("g", "x", "1", "s", "s"))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    saved = []

    def save(record, _original):
        if split_on_save and ranges([record]) == [(0, 2)]:
            return requested_split
        saved.append(record)
        return str(len(saved))

    result = review(drafts, None, save=save)
    assert result["saved_ids"] == ["1", "2"]
    assert all(
        GAZE_VISUAL_MEMORY not in row["features"] and row["features"]["visual_memory"] == view
        for row in saved
    )
    assert all(row["uses"] == [] for row in saved)
    output = capsys.readouterr().out
    assert output.count("Wearer gaze region appearance") == 1
    assert GAZE_VISUAL_MEMORY not in output
    assert all(GAZE_VISUAL_MEMORY in row["features"] for row in drafts)


def test_grouping_rejects_an_extra_gaze_descriptor_field():
    draft = sample(0)
    gaze = encode_visual(Image.new("RGB", (8, 8), "green"))
    draft["features"][GAZE_VISUAL_MEMORY] = {**gaze, "coordinates": [2, 3]}
    with pytest.raises(ValueError, match="Invalid gaze region appearance summary"):
        segment([draft])
