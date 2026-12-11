import pytest

from aitwin.history import select_history, timeline, withdrawal_scope
from aitwin.model import PersonalModel


def test_time_slicing_precedes_fit_and_respects_grants():
    rows = [
        {
            "id": "late",
            "modality": "image",
            "description": "winter forest",
            "occurred_at": "2026-02-01T00:00:00Z",
            "uses": ["recall", "create"],
        },
        {
            "id": "early",
            "modality": "note",
            "description": "summer forest",
            "occurred_at": "2025-08-01T12:00:00+02:00",
            "uses": ["recall", "create"],
        },
        {
            "id": "private",
            "modality": "note",
            "description": "memory",
            "occurred_at": "2025-08-01T09:00:00Z",
            "uses": ["create"],
        },
    ]
    earlier = select_history(rows, since="2025-08-01T10:00:00Z", before="2026-02-01T00:00:00Z")
    assert PersonalModel(earlier).recall("winter") == []
    assert [r["id"] for r in timeline(rows)] == ["early", "late"]
    assert select_history(rows, modality="image") == [rows[0]]
    with pytest.raises(ValueError, match="precede"):
        select_history(rows, since="2026-01-02T00:00:00Z", before="2026-01-01T00:00:00Z")


def test_aria_microphone_tail_counts_for_withdrawal_and_held_out_time():
    row = {
        "id": "native-group",
        "modality": "episode",
        "encoder": "episode-segment-v1",
        "occurred_at": "2026-01-01T12:00:00.100000Z",
        "uses": ["recall", "create"],
        "features": {
            "aria_coverage_us": 180000,
            "episode": {"last_sample_at": "2026-01-01T12:00:00.249994Z"},
        },
    }
    tail = {"since": "2026-01-01T12:00:00.260000Z", "before": "2026-01-01T12:00:00.265000Z"}
    targets, uncertain = withdrawal_scope([row], **tail, use="create")
    assert not uncertain
    assert [target["id"] for target in targets] == [row["id"]]
    assert targets[0]["last_sample_at"] == "2026-01-01T12:00:00.280000+00:00"
    assert select_history([row], before=tail["since"]) == []
    assert select_history([row], before="2026-01-01T12:00:00.280001Z") == [row]

    old_episode = row["features"]["episode"] | {"representative_encoder": "aria-rgb-mic+owner"}
    legacy = {**row, "features": {"episode": old_episode}}
    targets, uncertain = withdrawal_scope([legacy], **tail, use="create")
    assert not targets and [item["id"] for item in uncertain] == [row["id"]]
    assert select_history([legacy], before=tail["since"]) == []


def test_unknown_aria_microphone_end_requires_review_and_stays_out_of_held_out_fit():
    row = {
        "id": "features-cleared",
        "modality": "episode",
        "encoder": "aria-rgb-mic+owner",
        "occurred_at": "2026-01-01T12:00:00.100000Z",
        "uses": ["recall"],
        "features": {},
    }
    left = "2026-01-01T12:00:00.120000Z"
    right = "2026-01-01T12:00:00.125000Z"
    targets, uncertain = withdrawal_scope([row], since=left, before=right)
    assert not targets
    assert [item["id"] for item in uncertain] == [row["id"]]
    assert select_history([row], before=right) == []
    assert select_history([row]) == [row]

    legacy = {**row, "features": {"rgb_offset_ns": 100000625, "audio_last_offset_ns": 129993829}}
    targets, uncertain = withdrawal_scope([legacy], since=left, before=right)
    assert not uncertain
    assert targets[0]["last_sample_at"] == "2026-01-01T12:00:00.129994+00:00"
