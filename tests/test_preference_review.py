import io
import json
from datetime import UTC, datetime, timedelta

import pytest

from aitwin import preference_review, preferences
from aitwin.capture import observation
from aitwin.cli import main
from aitwin.preferences import comparison, reset_preferences, source_ref
from aitwin.vault import Vault, VaultError
from aitwin.workflow import LiveTwin

START = datetime(2026, 1, 1, 10, tzinfo=UTC)


@pytest.fixture
def owner(tmp_path, monkeypatch):
    class Clock(datetime):
        time = START

        @classmethod
        def now(cls, tz=None):
            return cls.time.astimezone(tz)

    monkeypatch.setattr(preferences, "datetime", Clock)
    monkeypatch.setattr("aitwin.vault._knowledge_now", lambda: Clock.time)
    with Vault.create(tmp_path / "owner", "owner") as vault:
        pair = vault.add_many(
            observation(
                f"forest {tree}", occurred_at=START.isoformat(), uses=["recall", "create"]
            )
            for tree in ("pine", "birch")
        )

        def teach(indices, context="walk", purpose="create", *, step=1):
            ids = []
            for index in indices:
                Clock.time += timedelta(hours=step)
                offer = LiveTwin(vault).current().assist("forest", context, purpose=purpose)
                ids.append(comparison(vault, offer, pair[index]))
            return ids

        yield vault, pair, teach, Clock


def review(vault):
    return preference_review.preview(vault, " WALK  ", "create")


def apply(vault, token):
    return preference_review.apply(vault, "walk", "create", token)


def test_reversal_fits_only_previous_choices_and_keeps_three_with_undo(owner):
    vault, (pine, birch), teach, clock = owner
    early = teach([0] * 9)
    recent = teach([1] * 3)
    recall = teach([0] * 6, purpose="recall")
    teach([0] * 3, context="elsewhere")
    before = vault.records()
    live = LiveTwin(vault)
    full = live.current().assist("forest", "walk")
    assert full["weights"][pine] > 0.5
    result = review(vault)
    assert vault.records() == before
    assert result["signal"] == "reversal"
    assert result["distinct_pairs"] == 1
    assert result["eligible"] == 12 and result["earlier"] == 9
    assert [r["id"] for r in result["recent"]] == recent
    for row in result["recent"]:
        assert row["winner"]["id"] == birch and row["other"]["id"] == pine
        assert row["prediction"] == "disagree" and row["probability"] < 0.35
    assert len({r["probability"] for r in result["recent"]}) == 1
    clock.time += timedelta(hours=1)
    at_reset = clock.time.isoformat()
    assert review(vault) == result
    reset = apply(vault, result["confirmation"])
    assert vault.records()[:-1] == before
    assert vault.get(reset)["retain_from"] == vault.get(recent[0])["occurred_at"]
    assert vault.get(reset)["occurred_at"] == at_reset
    assert all(key not in json.dumps(vault.get(reset)) for key in (pine, birch, *early, *recent))
    updated = live.current().assist("forest", "walk")
    assert updated["preference_reset"]["retain_from"] == vault.get(reset)["retain_from"]
    assert updated["weights"][birch] > 0.5
    assert {x["comparison_id"] for r in updated["ranking"] for x in r["feedback"]} == set(recent)
    assert review(vault)["eligible"] == 3
    assert preference_review.preview(vault, "walk", "recall")["eligible"] == len(recall)
    for key in ("before", "known_before"):
        past = LiveTwin(vault, **{key: at_reset}).current().assist("forest", "walk")
        assert past["weights"][pine] > 0.5 and "preference_reset" not in past
    new = teach([1])
    assert review(vault)["eligible"] == 4
    clear = reset_preferences(vault, "walk", "create", expected_revision=vault.revision())
    assert review(vault)["eligible"] == 0
    vault.forget(clear)
    vault.forget(recent[0])
    assert review(vault)["eligible"] == 3
    vault.forget(reset)
    assert review(vault)["eligible"] == len(early + recent + new) - 1


@pytest.mark.parametrize(
    "last, signal", [([1, 1], "insufficient"), ([0, 0, 0], "consistent"), ([1, 0, 1], "mixed")]
)
def test_no_restart_without_three_directional_disagreements(owner, last, signal):
    vault, _, teach, _ = owner
    teach([0] * 3 + last)
    result = review(vault)
    assert result["signal"] == signal and result["confirmation"] is None
    with pytest.raises(ValueError):
        apply(vault, None)


def test_old_model_can_abstain_and_reset_excludes_preceding_evidence(owner):
    vault, _, teach, clock = owner
    teach([0] * 4)
    reset_preferences(vault, "walk", "create", expected_revision=vault.revision())
    teach([0] * 3)
    clock.time += timedelta(days=365)
    teach([1] * 3)
    result = review(vault)
    assert result["eligible"] == 6
    assert result["signal"] == "uncertain" and result["confirmation"] is None


def test_tied_boundary_prevents_retaining_earlier_unreviewed_choices(owner):
    vault, _, teach, _ = owner
    teach([0, 0, 0, 1, 1, 1], step=0)
    result = review(vault)
    assert result["signal"] == "reversal" and result["confirmation"] is None
    assert result["reason"]


@pytest.mark.parametrize("open_before_jump", [True, False])
def test_teaching_cannot_silently_save_a_choice_before_the_reset(owner, open_before_jump):
    vault, (pine, _), teach, clock = owner
    teach([0] * 9 + [1] * 3)
    apply(vault, review(vault)["confirmation"])
    revision = vault.revision()
    live = LiveTwin(vault)
    if open_before_jump:
        offer = live.current().assist("forest", "walk")
    clock.time -= timedelta(hours=4)
    if not open_before_jump:
        offer = live.current().assist("forest", "walk")
    with pytest.raises(ValueError, match="clock"):
        comparison(vault, offer, pine)
    assert vault.revision() == revision
    clock.time += timedelta(hours=4)
    teach([0])
    assert review(vault)["eligible"] == 4


def _legacy_choice(vault, sample, winner, at):
    # Older writers could save a new choice during a clock regression.
    choice = vault.get(sample)
    del choice["id"]
    vault.add({**choice, "winner": winner, "occurred_at": at.isoformat()})


def test_clock_moves_back_across_boundary_and_review_abstains(owner):
    vault, (_, birch), teach, clock = owner
    sample = teach([0, 0, 0])[0]
    for hours in (4, 3, 2):
        _legacy_choice(vault, sample, birch, clock.time - timedelta(hours=hours))
    result = review(vault)
    assert result["eligible"] == 6 and result["recent"] == []
    assert "clock" in result["reason"] and result["confirmation"] is None


@pytest.mark.parametrize("future_event", ["choices", "reset"])
def test_future_records_cannot_reappear_after_review_or_full_reset(owner, future_event):
    vault, (_, birch), teach, clock = owner
    sample = teach([0] * 9)[0]
    original = clock.time
    clock.time += timedelta(hours=2)
    if future_event == "choices":
        teach([0] * 5, step=0)
    else:
        reset_preferences(vault, "walk", "create", expected_revision=vault.revision())
    clock.time = original
    for _ in range(3):
        clock.time += timedelta(minutes=15)
        _legacy_choice(vault, sample, birch, clock.time)
    report = review(vault)
    assert not report["confirmation"] and "clock" in report["reason"]
    with pytest.raises(ValueError, match="clock"):
        reset_preferences(vault, "walk", "create", expected_revision=vault.revision())
    reset_preferences(vault, "walk", "recall", expected_revision=vault.revision())
    clock.time += timedelta(hours=3)
    assert review(vault)["eligible"] == (17 if future_event == "choices" else 0)


def test_clock_regression_after_confirmation_does_not_split_the_recent_set(owner, monkeypatch):
    vault, _, teach, clock = owner
    teach([0] * 9 + [1] * 3)
    report = review(vault)
    save = preferences._save_reset

    def regress(*args, **kwargs):
        clock.time -= timedelta(hours=1)
        return save(*args, **kwargs)

    monkeypatch.setattr(preferences, "_save_reset", regress)
    with pytest.raises(ValueError, match="clock"):
        apply(vault, report["confirmation"])
    assert vault.revision() == report["revision"]


def test_next_review_uses_only_the_new_period_and_allows_a_return(owner):
    vault, _, teach, _ = owner
    teach([0, 0, 0, 1, 1, 1])
    first = apply(vault, review(vault)["confirmation"])
    teach([0, 0, 0])
    result = review(vault)
    assert result["signal"] == "reversal" and result["earlier"] == 3
    second = apply(vault, result["confirmation"])
    assert review(vault)["eligible"] == 3
    vault.forget(first)
    assert review(vault)["eligible"] == 3
    vault.forget(second)
    assert review(vault)["eligible"] == 9


def test_wrong_scope_stale_choice_and_race_cannot_apply(owner, monkeypatch):
    vault, (pine, _), teach, _ = owner
    teach([0] * 5 + [1] * 3)
    token = review(vault)["confirmation"]
    with pytest.raises(ValueError):
        preference_review.apply(vault, "walk", "recall", token)
    with pytest.raises(ValueError):
        apply(vault, "⚠")
    add = vault.add_checked

    def withdraw_during_confirmation(*args, **kwargs):
        vault.withdraw([pine], use="create", revision=vault.revision())
        return add(*args, **kwargs)

    monkeypatch.setattr(vault, "add_checked", withdraw_during_confirmation)
    with pytest.raises(VaultError, match="changed"):
        apply(vault, token)
    assert review(vault)["eligible"] == 0
    with pytest.raises(ValueError):
        apply(vault, token)
    assert not any(row.get("event") for row in vault.records())


def test_impact_requires_current_matching_snapshot_and_reversal(owner):
    vault, (pine, birch), teach, clock = owner
    live = LiveTwin(vault)
    snapshot = live.current()
    teach([0] * 5 + [1] * 3, purpose="recall")
    report = preference_review.preview(vault, "walk", "recall")
    compare = preference_review.impact
    with pytest.raises(ValueError, match="current"):
        compare(snapshot, report, "forest")
    old = LiveTwin(vault, before=clock.time.isoformat())
    with pytest.raises(ValueError, match="current"):
        compare(old.current(), report, "forest")
    with pytest.raises(ValueError, match="review"):
        compare(live.current(), review(vault), "forest")
    assert compare(live.current(), report, "missing") == {"current": [], "recent": []}
    outcome = compare(live.current(), report, "forest", limit=1)
    assert outcome["current"][0]["id"] == pine
    assert outcome["recent"][0]["id"] == birch
    assert live.current().assist("forest", "walk", purpose="recall")["evidence_ids"][0] == pine
    assert vault.revision() == report["revision"]


def test_invalid_sources_never_enter_review(owner):
    vault, (pine, birch), teach, _ = owner
    ids = teach([0, 0, 0, 1, 1, 1])
    bad = vault.add(observation("private", uses=["recall"]))
    refused = vault.add(observation("negative", uses=["create"], reaction="negative"))
    for uid in (bad, refused, birch):
        row = vault.get(ids[0])
        del row["id"]
        row["references"] = [source_ref(vault.get(i)) for i in (pine, uid)]
        if uid == birch:
            row["references"][0]["digest"] = "0" * 64
        vault.add(row)
    result = review(vault)
    assert result["eligible"] == 6 and result["signal"] == "reversal"
    assert "private" not in json.dumps(result) and "negative" not in json.dumps(result)


def test_cli_rechecks_vault_even_for_backup_with_matching_revision(
    owner, tmp_path, monkeypatch, capsys
):
    vault, _, teach, _ = owner
    teach([0] * 7 + [1] * 3)
    vault.backup(tmp_path / "backup")

    def command(filename, *flags):
        monkeypatch.setattr("sys.stdin", io.StringIO("owner\n"))
        status = main(
            [
                "--vault",
                str(tmp_path / filename),
                "--password-stdin",
                "review-preferences",
                "--context",
                "walk",
                "--purpose",
                "create",
                *flags,
            ]
        )
        streams = capsys.readouterr()
        return status, json.loads(streams.out) if not status else streams.err

    status, result = command("owner", "--query", "forest")
    assert status == 0
    projected = result["impact"]
    assert projected["current"][0]["id"] != projected["recent"][0]["id"]
    assert projected["recent"][0]["weight"] > 0.5
    assert result["signal"] == "reversal"
    confirmation = ("--confirm", result["confirmation"])
    assert command("backup", *confirmation)[0] == 1
    status, applied = command("owner", *confirmation)
    assert status == 0 and applied["status"] == "applied"
    assert vault.get(applied["id"])["event"] == "preference_reset"
    actual = LiveTwin(vault).current().assist("forest", "walk")
    assert actual["weights"] == {r["id"]: r["weight"] for r in projected["recent"]}
    assert command("owner", *confirmation)[0] == 1
