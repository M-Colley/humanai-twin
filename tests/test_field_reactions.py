import pytest

from aitwin.field_reactions import FieldReactions


def _slot(status, start, end):
    return {"status": status, "reaction_open_host_s": start, "reaction_close_host_s": end}


def test_marks_follow_half_open_boundaries_and_stay_out_of_failed_slots():
    marks = FieldReactions()
    for time in (9.875, 10, 11, 12.25, 13, 14, 15, 16):
        assert marks.add("neutral", time)

    assert marks.finish(
        [
            _slot("completed", 10, 11),
            _slot("missed", 11, 12),
            _slot("completed", 12, 13),
            _slot("failed", 13, 14),
            _slot("replay_blocked", 14, 15),
            _slot("incomplete", 15, 16),
            _slot("unattempted", 16, 17),
        ]
    ) == {
        0: {"value": "neutral", "slot": 0, "offset_ms": 0},
        2: {"value": "neutral", "slot": 2, "offset_ms": 250},
    }
    assert marks.unmatched == 6


def test_latest_mark_wins_and_overwritten_marks_remain_matched():
    marks = FieldReactions()
    assert marks.add("positive", 2.75)
    assert marks.add("neutral", 2.25)
    assert marks.add("negative", 2.75)
    assert marks.add("positive", 3)
    assert marks.finish([_slot("completed", 2, 3)]) == {
        0: {"value": "negative", "slot": 0, "offset_ms": 750}
    }
    assert marks.unmatched == 1
    assert marks.finish([_slot("completed", 2, 4)]) == {}
    assert marks.unmatched == 0


def test_overlapping_and_invalid_windows_cannot_receive_a_mark():
    marks = FieldReactions()
    for time in (10.25, 10.75, 11.25, 12.25, 13.25):
        assert marks.add("positive", time)

    assert marks.finish(
        [
            _slot("completed", 10, 11),
            _slot("failed", 10.5, 11.5),
            _slot("completed", 12, None),
            _slot("completed", 13, float("inf")),
            _slot("completed", 10, 3611),
        ]
    ) == {0: {"value": "positive", "slot": 0, "offset_ms": 250}}
    assert marks.unmatched == 4


def test_buffer_limit_preserves_earlier_marks_and_clear_retracts_pending_marks():
    marks = FieldReactions()
    for _ in range(480):
        assert marks.add("positive", 1.25)
    assert not marks.add("negative", 1.5)
    assert marks.finish([_slot("completed", 1, 2)]) == {
        0: {"value": "positive", "slot": 0, "offset_ms": 250}
    }
    assert marks.unmatched == 0

    assert marks.add("neutral", 2)
    marks.clear()
    assert marks.finish([_slot("completed", 1, 3)]) == {}
    assert marks.unmatched == 0


@pytest.mark.parametrize("time", (float("nan"), float("inf"), True, None, 10**500))
def test_invalid_host_time_is_rejected(time):
    with pytest.raises(ValueError, match="finite host clock"):
        FieldReactions().add("positive", time)


def test_unspecified_is_not_an_explicit_in_session_reaction():
    with pytest.raises(ValueError, match="positive, neutral or negative"):
        FieldReactions().add("unspecified", 1)
