from datetime import UTC, datetime, timedelta, timezone

import pytest

from aitwin.recall_groups import NearbyRepeats, check_repeat_window

START = datetime(2026, 1, 2, 23, 59, 58, tzinfo=UTC)
CAPTION = "The guide pointed to the birch trees beside the old forest trail"


def observation(uid, seconds, description=CAPTION, *, modality="image", end=None):
    row = {
        "id": uid,
        "modality": modality,
        "description": description,
        "occurred_at": (START + timedelta(seconds=seconds)).isoformat(),
    }
    if end is not None:
        row["features"] = {
            "episode": {"last_sample_at": (START + timedelta(seconds=end)).isoformat()}
        }
    return row


def hits(rows):
    return [{"id": row["id"], "score": 1 / (i + 1)} for i, row in enumerate(rows)]


def test_ranked_representatives_keep_order_shape_identity_and_stop_at_capacity():
    rows = [
        observation("first", 0),
        observation("repeat", 1, CAPTION.upper() + "!"),
        observation("near", 2, CAPTION + " outside"),
        observation("heard", 2, modality="audio"),
        observation("next-day", 86400),
    ]
    ranked = hits(rows)

    def stream():
        yield from ranked
        pytest.fail("Looked beyond the last requested representative")

    selector = NearbyRepeats({r["id"]: r for r in rows}, 10)
    chosen, suppressed = selector.select(stream(), 3)
    assert suppressed == selector.suppressed_count == 2
    assert chosen == [ranked[0], ranked[3], ranked[4]]
    assert all(
        source is original
        for source, original in zip(chosen, (ranked[0], ranked[3], ranked[4]), strict=True)
    )
    assert selector(stream(), 1) == [ranked[0]] and selector.suppressed_count == 0


@pytest.mark.parametrize(
    "first,second,window,expected",
    [
        ((0, 500), (510, 540), 10, 1),
        ((510, 540), (0, 500), 10, 1),
        ((0, 500), (510.000001, 540), 10, 2),
        ((0, 75), (74, 170), 1, 1),
        ((0, None), (172800, None), 86400, 2),
    ],
)
def test_utc_interval_gap_overlap_and_inclusive_endpoint(first, second, window, expected):
    rows = [observation("x", first[0], end=first[1]), observation("y", second[0], end=second[1])]
    # Change only the second item's time zone. This also crosses midnight in several cases.
    rows[1]["occurred_at"] = (
        datetime.fromisoformat(rows[1]["occurred_at"])
        .astimezone(timezone(timedelta(hours=5, minutes=30)))
        .isoformat()
    )
    result, suppressed = NearbyRepeats({r["id"]: r for r in rows}, window).select(hits(rows), 3)
    assert len(result) == expected and suppressed == 2 - expected


def test_a_suppressed_sample_cannot_bridge_two_distinct_retained_observations():
    rows = [observation(str(i), i) for i in (0, 9, 18)]
    choose = NearbyRepeats({r["id"]: r for r in rows}, 10)
    assert [r["id"] for r in choose(hits(rows), 20)] == ["0", "18"]
    assert [r["id"] for r in choose(hits([rows[1], rows[0], rows[2]]), 20)] == ["9"]


@pytest.mark.parametrize(
    "left,right",
    [
        (CAPTION, CAPTION + " never"),
        (CAPTION, CAPTION + " 15"),
        (CAPTION + " at 2:30", CAPTION + " at 2.30"),
        (CAPTION + " at -2 degrees", CAPTION + " at 2 degrees"),
        (CAPTION + " after five turns", CAPTION + " after six turns"),
        ("C++", "C#"),
        ("!!!", "!!!"),
        ("small pine", "small pines"),
        ("", ""),
    ],
)
def test_distinct_wording_or_unusable_captions_survive(left, right):
    rows = [observation("a", 2, left), observation("b", 1, right)]
    assert NearbyRepeats({r["id"]: r for r in rows}, 30).select(hits(rows), 2) == (hits(rows), 0)


def test_exact_numeric_caption_normalizes_case_and_typographic_apostrophe():
    rows = [observation("a", 1, "It’s 32 degrees."), observation("b", 2, "IT'S 32 DEGREES!")]
    choose = NearbyRepeats({r["id"]: r for r in rows}, 10)
    assert choose.select(hits(rows), 2) == ([hits(rows)[0]], 1)


def test_reordered_actors_do_not_merge_even_with_high_trigram_overlap():
    context = (
        " in the garden beside the house at the edge of the forest while the guide "
        "looked toward the stream and the gardener watered the new plants along the path"
    )
    rows = [
        observation("a", 1, "Rosa thanked Maya" + context),
        observation("b", 1, "Maya thanked Rosa" + context),
    ]
    assert NearbyRepeats({r["id"]: r for r in rows}, 10).select(hits(rows), 2) == (hits(rows), 0)


def test_trigram_boundary_and_repeated_short_phrases():
    base = "red fox crossed the mossy path beside our cabin today"
    rows = [
        observation("a", 1, base),
        observation("b", 1, base + " before dawn"),
        observation("c", 1, base + " before dawn yesterday"),
        observation("d", 1, "echo " * 10),
        observation("e", 1, "echo " * 100),
    ]
    result, suppressed = NearbyRepeats({r["id"]: r for r in rows}, 10).select(hits(rows), 6)
    assert [r["id"] for r in result] == ["a", "c", "d", "e"] and suppressed == 1


def test_select_uses_current_source_revision_and_omits_removed_records():
    rows = [observation("a", 0), observation("b", 1), observation("c", 2)]
    records = {r["id"]: r for r in rows}
    ranked = hits(rows)
    choose = NearbyRepeats(records, 5)
    assert choose.select(ranked, 3) == ([ranked[0]], 2)
    del records["a"]
    records["c"]["description"] = "A new path by the river."
    assert choose.select(ranked, 3) == (ranked[1:], 0)


def test_missing_modality_or_event_time_cannot_establish_a_repeat():
    rows = [observation(str(i), 1) for i in range(5)]
    del rows[1]["modality"]
    del rows[2]["occurred_at"]
    rows[3]["occurred_at"] = "2026-01-03T02:00:00"
    rows[4]["occurred_at"] = "unspecified"
    assert NearbyRepeats({r["id"]: r for r in rows}, 5).select(hits(rows), 6) == (hits(rows), 0)


def test_repeat_requires_guaranteed_proximity_and_preserves_unmeasured_captures():
    def timed(uid, seconds, error, basis="calibrated_device_anchor"):
        row = observation(uid, seconds)
        row["features"] = {
            "aria_wall_time_basis": basis,
            "aria_wall_time_uncertainty_us": error,
            "aria_coverage_us": 0,
        }
        return row

    rows = [
        timed("first", 0, 1_000_000),
        timed("possible", 4, 1_000_000),
        timed("guaranteed", 3, 1_000_000),
        timed("unmeasured", 1, 0, basis="first_rgb_host_receipt"),
    ]
    ranked = hits(rows)
    chosen, suppressed = NearbyRepeats({r["id"]: r for r in rows}, 5).select(ranked, 6)
    assert chosen == [ranked[0], ranked[1], ranked[3]] and suppressed == 1


def test_long_run_of_same_frames_can_surface_a_lower_ranked_source():
    rows = [observation(str(i), i / 500) for i in range(5000)]
    rows.append(observation("different", 10, "The rain stopped."))
    choose = NearbyRepeats({r["id"]: r for r in rows}, 30)
    chosen, suppressed = choose.select(hits(rows), 2)
    assert [r["id"] for r in chosen] == ["0", "different"] and suppressed == 4999


@pytest.mark.parametrize("window", [True, 0, -1, 86401, 1.5])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="1 to 86400"):
        check_repeat_window(window)


def test_zero_capacity_never_consumes_a_row():
    def unusable():
        pytest.fail("Should not inspect ranked observations")
        yield

    assert NearbyRepeats({}, 1).select(unusable(), 0) == ([], 0)
