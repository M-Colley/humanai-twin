import pytest

from aitwin.history import select_history, timeline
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
