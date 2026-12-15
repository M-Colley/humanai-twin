import pytest

from aitwin.history import select_history, timeline, withdrawal_scope
from aitwin.model import PersonalModel


@pytest.mark.parametrize("key", ["since", "before"])
def test_blank_history_boundary_never_falls_back_to_full_history(key):
    with pytest.raises(ValueError):
        select_history([{"id": "unbounded"}], **{key: ""})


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


@pytest.mark.parametrize("basis", ["first_rgb_host_receipt", "owner_edited_wall_time"])
def test_unbounded_aria_clock_is_eligible_for_recall_but_uncertain_at_either_cutoff(basis):
    row = {
        "id": "host-receipt",
        "description": "forest stream",
        "modality": "episode",
        "encoder": "aria-rgb-mic+owner",
        "occurred_at": "2026-01-01T12:00:00Z",
        "uses": ["recall"],
        "features": {
            "aria_wall_time_basis": basis,
            "aria_coverage_us": 100_000,
        },
    }
    verified = {
        **row,
        "id": "device-anchor",
        "features": {**row["features"], "aria_wall_time_basis": "explicit_device_anchor"},
    }
    recorded = {
        **row,
        "id": "recording-anchor",
        "features": {**row["features"], "aria_wall_time_basis": "recording_rgb_anchor"},
    }
    since, before = "2026-01-01T11:59:59Z", "2026-01-01T12:00:01Z"
    assert select_history([row, verified, recorded]) == [row, verified, recorded]
    assert select_history([row, verified, recorded], since=since) == [verified, recorded]
    assert select_history([row, verified, recorded], before=before) == [verified, recorded]
    assert select_history([row, verified, recorded], since=since, before=before) == [
        verified,
        recorded,
    ]
    targets, uncertain = withdrawal_scope([row, verified, recorded], since=since, before=before)
    assert {target["id"] for target in targets} == {verified["id"], recorded["id"]}
    assert [item["id"] for item in uncertain] == [row["id"]]


def _calibrated_capture(**features):
    return {
        "id": "calibrated",
        "modality": "episode",
        "encoder": "aria-rgb-mic+owner",
        "occurred_at": "2026-01-01T12:00:00.100000Z",
        "uses": ["recall"],
        "features": {
            "aria_wall_time_basis": "calibrated_device_anchor",
            "aria_coverage_us": 300_000,
            **features,
        },
    }


def test_calibrated_history_uses_earliest_start_and_latest_inclusive_end():
    row = _calibrated_capture(aria_wall_time_uncertainty_us=25_000)
    since = "2026-01-01T12:00:00.075000Z"
    before = "2026-01-01T12:00:00.425001Z"
    assert select_history([row], since=since, before=before) == [row]
    assert select_history([row], since="2026-01-01T12:00:00.075001Z") == []
    assert select_history([row], before="2026-01-01T12:00:00.425000Z") == []


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("360000", "380000", "definite"),
        ("400000", "450000", "uncertain"),
        ("420000", "450000", "uncertain"),
        ("425000", "450000", "uncertain"),
        ("425001", "450000", "disjoint"),
        ("050000", "075000", "disjoint"),
        ("050000", "080000", "uncertain"),
        ("050000", "125000", "uncertain"),
        ("050000", "125001", "definite"),
    ],
)
def test_calibrated_withdrawal_distinguishes_certain_possible_and_disjoint_overlap(
    left, right, expected
):
    row = _calibrated_capture(aria_wall_time_uncertainty_us=25_000)
    targets, uncertain = withdrawal_scope(
        [row], since=f"2026-01-01T12:00:00.{left}Z", before=f"2026-01-01T12:00:00.{right}Z"
    )
    assert len(targets) == (expected == "definite")
    assert len(uncertain) == (expected == "uncertain")


@pytest.mark.parametrize(
    "error",
    [
        {},
        {"aria_wall_time_uncertainty_us": None},
        {"aria_wall_time_uncertainty_us": True},
        {"aria_wall_time_uncertainty_us": "10"},
        {"aria_wall_time_uncertainty_us": -1},
        {"aria_wall_time_uncertainty_us": 10**100},
    ],
)
def test_invalid_calibration_is_unknown_even_when_nominal_window_is_disjoint(error):
    row = _calibrated_capture(**error)
    assert select_history([row]) == [row]
    assert select_history([row], before="2026-01-01T12:00:01Z") == []
    targets, uncertain = withdrawal_scope(
        [row], since="2026-01-01T11:00:00Z", before="2026-01-01T11:01:00Z"
    )
    assert not targets and [item["id"] for item in uncertain] == [row["id"]]
