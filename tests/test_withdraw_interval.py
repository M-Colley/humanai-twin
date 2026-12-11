import pytest

from aitwin.capture import observation
from aitwin.episodes import review
from aitwin.history import select_history, withdrawal_scope
from aitwin.vault import Vault

SINCE = "2026-03-12T10:00:00+01:00"
BEFORE = "2026-03-12T09:05:00Z"


def point(uid, at, *, uses=(), modality="image"):
    return {
        "id": uid,
        "occurred_at": at,
        "modality": modality,
        "description": "Private observation",
        "uses": list(uses),
    }


def group(uid, at, last, **kwargs):
    row = point(uid, at, modality="episode", **kwargs)
    row.update(encoder="episode-segment-v1", features={"episode": {"last_sample_at": last}})
    return row


def scope(rows, **options):
    return withdrawal_scope(rows, since=SINCE, before=BEFORE, **options)


def test_inclusive_source_end_half_open_window_and_original_utc_order():
    rows = [
        group("enclosing", "2026-03-12T07:00:00Z", "2026-03-12T12:00:00Z"),
        group("ends-on-lower", "2026-03-12T10:30:00+02:00", SINCE),
        group("ends-before-lower", "2026-03-12T07:59:00-01:00", "2026-03-12T08:59:59.999999Z"),
        point("at-before", BEFORE),
        point("at-since", SINCE),
        group("starts-at-before", BEFORE, "2026-03-12T11:00:00Z"),
        group("z", "2026-03-12T14:32:00+05:30", "2026-03-12T09:07:00Z"),
        point("a", "2026-03-12T09:02:00Z"),
    ]
    selected, uncertain = scope(reversed(rows))
    assert [item["id"] for item in selected] == [
        "enclosing",
        "ends-on-lower",
        "at-since",
        "a",
        "z",
    ]
    assert not uncertain
    assert selected[1] == {
        "id": "ends-on-lower",
        "modality": "episode",
        "uses": [],
        "occurred_at": "2026-03-12T08:30:00+00:00",
        "last_sample_at": "2026-03-12T09:00:00+00:00",
    }
    assert selected[2]["occurred_at"] == selected[2]["last_sample_at"]
    assert {r["id"] for r in select_history(rows, since=SINCE, before=BEFORE)} == {
        "at-since",
        "a",
    }


def test_comparisons_excluded_and_grants_filtered_before_temporal_uncertainty():
    rows = [
        point("empty", SINCE),
        point("both", SINCE, uses=("create", "recall")),
        point("recall", SINCE, uses=("recall",)),
        point("invalid-create", "unspecified", uses=("create",)),
        {"kind": "comparison", "id": "choice", "uses": ["recall", "create"]},
    ]
    all_targets, all_uncertain = scope(rows)
    assert [r["id"] for r in all_targets] == ["both", "empty", "recall"]
    assert [r["id"] for r in all_uncertain] == ["invalid-create"]
    for use, expected, unresolved in [
        ("recall", ["both", "recall"], []),
        ("create", ["both"], ["invalid-create"]),
    ]:
        targets, uncertain = scope(rows, use=use)
        assert [r["id"] for r in targets] == expected
        assert [r["id"] for r in uncertain] == unresolved
    assert all_targets[0]["uses"] == ["recall", "create"]


@pytest.mark.parametrize(
    "bad_end", [None, "", "invalid", "2026-03-12T10:00:00", "2026-03-10T09:00:00Z"]
)
def test_uncertain_older_group_does_not_block_known_matches(bad_end):
    targets, uncertain = scope(
        [
            group("earlier", "2026-03-11T08:00:00Z", bad_end),
            group("inside", SINCE, bad_end),
            group("later", BEFORE, bad_end),
            point("at", SINCE),
        ]
    )
    assert [r["id"] for r in targets] == ["at", "inside"]
    assert targets[1]["last_sample_at"] is None
    assert [r["id"] for r in uncertain] == ["earlier"]
    assert uncertain[0]["last_sample_at"] is None and uncertain[0]["reason"]
    assert "Private" not in repr((targets, uncertain))


def test_malformed_provenance_is_inspectable_in_stable_order_without_private_features():
    private = group("missing_features", "2026-03-12T08:46:00Z", None)
    private["features"] = ["private feature"]
    rows = [
        point("z", None),
        point("b", "private date"),
        private,
        group("a", "0001-01-01T00:00:00+12:00", BEFORE),
    ]
    targets, uncertain = scope(rows)
    assert targets == []
    assert [r["id"] for r in uncertain] == ["missing_features", "a", "b", "z"]
    assert (
        uncertain[1]["occurred_at"] is None
        and uncertain[1]["last_sample_at"] == "2026-03-12T09:05:00+00:00"
    )
    assert all(
        set(r) == {"id", "modality", "uses", "occurred_at", "last_sample_at", "reason"}
        for r in uncertain
    )
    assert "private" not in repr(uncertain).lower()


def test_oneshot_audio_and_paired_captures_follow_recorded_event_time():
    rows = [
        point("audio", SINCE, modality="audio"),
        point("pair", SINCE, modality="episode"),
        point("prior", "2026-03-12T08:59:59Z", modality="audio"),
    ]
    for row in rows:
        row["features"] = {"duration_seconds": 10}
    targets, uncertain = scope(rows)
    assert [r["id"] for r in targets] == ["audio", "pair"] and not uncertain
    assert all(r["occurred_at"] == r["last_sample_at"] for r in targets)


def test_aria_host_clock_estimates_stay_uncertain_outside_nominal_interval():
    def aria(uid, at, basis, grant="recall"):
        row = point(uid, at, uses=(grant,), modality="episode")
        row["features"] = {"aria_coverage_us": 1_000_000, "aria_wall_time_basis": basis}
        return row

    estimated = "first_rgb_host_receipt"
    targets, uncertain = scope(
        [
            aria("earlier", "2026-03-12T08:59:58Z", estimated),
            aria("inside", SINCE, estimated),
            aria("later", BEFORE, estimated),
            aria("other-grant", SINCE, estimated, grant="create"),
            aria("verified", "2026-03-12T08:59:59Z", "explicit_device_anchor"),
            aria("verified-later", BEFORE, "explicit_device_anchor"),
            aria("replay", SINCE, "recording_rgb_anchor"),
        ],
        use="recall",
    )
    assert [row["id"] for row in targets] == ["verified", "replay"]
    assert [row["id"] for row in uncertain] == ["earlier", "inside", "later"]
    assert uncertain[0]["last_sample_at"] == "2026-03-12T08:59:59+00:00"
    assert all("unmeasured transport and processing delay" in row["reason"] for row in uncertain)


def test_reviewed_cleared_group_retains_recognizable_encoder_but_its_end_is_unknown(
    tmp_path, monkeypatch
):
    drafts = [
        observation(
            "bird on a branch",
            occurred_at=t,
            modality="image",
            features={"palette": ["#204020"]},
            encoder="palette-v1",
        )
        for t in ("2026-03-12T08:59:55Z", SINCE)
    ]
    answers = iter(["c", "s"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    with Vault.create(tmp_path / "owner.vault", "owner") as vault:
        report = review(drafts, vault, default_uses=["recall"])
        rows = vault.records()
    (saved,) = rows
    assert saved["features"] == {} and saved["encoder"] == "episode-segment-v1"
    targets, uncertain = scope(rows, use="recall")
    assert targets == [] and [r["id"] for r in uncertain] == report["saved_ids"]


@pytest.mark.parametrize(
    "since,before",
    [
        (SINCE, SINCE),
        (BEFORE, SINCE),
        (None, BEFORE),
        (SINCE, "2026-03-12T09:05:00"),
        ("private", BEFORE),
    ],
)
def test_invalid_query_boundaries_are_rejected(since, before):
    with pytest.raises(ValueError):
        withdrawal_scope([], since=since, before=before)


def test_unsupported_grant_is_rejected_before_scanning():
    with pytest.raises(ValueError, match="recall or create"):
        scope([], use="all")


def test_nonstandard_grant_container_does_not_obstruct_forgetting_or_disjoint_records():
    broken = {**point("broken", SINCE), "uses": {"private text": "recall"}}
    inside = point("ok", SINCE, uses=("recall",))
    targets, uncertain = scope([broken, inside])
    assert targets[0]["id"] == "broken" and targets[0]["uses"] == [] and not uncertain
    assert "private text" not in repr(targets)
    with pytest.raises(ValueError, match="Invalid saved permissions for observation broken"):
        scope([broken], use="recall")
    outside = {**broken, "occurred_at": "2026-03-11T09:00:00Z"}
    targets, uncertain = scope([outside, inside], use="recall")
    assert [r["id"] for r in targets] == ["ok"] and uncertain == []
