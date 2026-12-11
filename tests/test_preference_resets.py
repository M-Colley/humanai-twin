from datetime import UTC, datetime, timedelta

import pytest

from aitwin import preferences
from aitwin.capture import observation
from aitwin.preferences import activity_feedback, comparison, reset_preferences
from aitwin.vault import Vault, VaultError
from aitwin.workflow import LiveTwin, Twin, paired_creation

DAY_ONE = datetime(2026, 1, 1, 12, tzinfo=UTC)
DAY_TWO = DAY_ONE + timedelta(days=1)
USES = ("recall", "create")


@pytest.fixture
def clock(monkeypatch):
    class StudyClock(datetime):
        current = DAY_ONE

        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return cls.current.replace(tzinfo=None)
            return cls.current.astimezone(tz)

    monkeypatch.setattr(preferences, "datetime", StudyClock)
    return StudyClock


def pair(vault, cue, time=DAY_ONE):
    return vault.add_many(
        observation(f"{cue} {tree}", occurred_at=time.isoformat(), uses=USES)
        for tree in ("birch", "cedar")
    )


def taught(vault, live, winner, *, context="walk", purpose="create"):
    offer = live.current().assist("lesson", context, purpose=purpose)
    return comparison(vault, offer, winner)


def influences(brief):
    return {item["comparison_id"] for hit in brief["ranking"] for item in hit["feedback"]}


def test_reset_is_reversible_and_preserves_scoped_history(tmp_path, clock):
    with Vault.create(tmp_path / "owner.vault", "test") as vault:
        birch, cedar = pair(vault, "lesson", DAY_ONE - timedelta(hours=1))
        live = LiveTwin(vault)
        creation = taught(vault, live, birch)
        recall = taught(vault, live, cedar, purpose="recall")
        other = taught(vault, live, cedar, context="planning")

        clock.current = DAY_TWO
        pair(vault, "canopy", DAY_TWO - timedelta(hours=1))
        before_rows = vault.records()
        before = live.current().assist("canopy", "walk")
        assert influences(before) == {creation}
        reset_id = reset_preferences(
            vault, "  WALK ", "create", expected_revision=vault.revision()
        )
        assert vault.records()[:-1] == before_rows
        assert vault.get(reset_id) == {
            "id": reset_id,
            "schema_version": 1,
            "kind": "comparison",
            "modality": "comparison",
            "event": "preference_reset",
            "occurred_at": DAY_TWO.isoformat(),
            "context": "walk",
            "purpose": "create",
            "uses": [],
        }

        snapshot = live.current()
        assert reset_id not in snapshot.records
        current = snapshot.assist("canopy", "walk")
        trace = {"id": reset_id, "occurred_at": DAY_TWO.isoformat()}
        assert current["preference_reset"] == trace and not influences(current)
        assert (
            current["weights"]
            == snapshot.assist("canopy", "walk", owner_feedback=False)["weights"]
        )
        assert influences(snapshot.assist("canopy", "walk", purpose="recall")) == {recall}
        assert influences(snapshot.assist("canopy", "planning")) == {other}
        assert "preference_reset" not in snapshot.assist("canopy", "planning")
        historical = (
            LiveTwin(vault, before=DAY_TWO.isoformat()).current().assist("canopy", "walk")
        )
        assert "preference_reset" not in historical
        assert historical["weights"] == before["weights"]
        assert influences(historical) == {creation}

        paired = paired_creation(vault, "canopy", "walk", visual=False)
        assert paired["personal"]["preference_reset"] == trace
        assert "preference_reset" not in paired["baseline"]
        assert paired["personal"]["weights"] == paired["baseline"]["weights"]

        assert vault.forget(reset_id)
        restored = live.current().assist("canopy", "walk")
        assert "preference_reset" not in restored
        assert restored["weights"] == before["weights"]
        assert influences(restored) == {creation}


def test_same_timestamp_uses_vault_order_for_new_choice_and_multiple_resets(tmp_path, clock):
    with Vault.create(tmp_path / "owner.vault", "test") as vault:
        birch, cedar = pair(vault, "lesson", DAY_ONE - timedelta(hours=1))
        pair(vault, "canopy", DAY_ONE - timedelta(minutes=10))
        live = LiveTwin(vault)
        old = taught(vault, live, birch)

        clock.current = DAY_TWO
        same_time_old = taught(vault, live, birch)
        first = reset_preferences(vault, "walk", "create", expected_revision=vault.revision())
        new = taught(vault, live, cedar)
        assert influences(live.current().assist("canopy", "walk")) == {new}
        historical = Twin(vault.records(), before=DAY_TWO.isoformat()).assist("canopy", "walk")
        assert "preference_reset" not in historical
        assert influences(historical) == {old}
        just_after = DAY_TWO + timedelta(microseconds=1)
        historical = Twin(vault.records(), before=just_after.isoformat()).assist("canopy", "walk")
        assert historical["preference_reset"]["id"] == first
        assert influences(historical) == {new}

        second = reset_preferences(vault, "walk", "create", expected_revision=vault.revision())
        after_second = live.current().assist("canopy", "walk")
        assert after_second["preference_reset"]["id"] == second
        assert not influences(after_second)
        assert vault.forget(second)
        after_undo = live.current().assist("canopy", "walk")
        assert after_undo["preference_reset"]["id"] == first
        assert influences(after_undo) == {new}

        withdrawal = vault.withdraw([birch], revision=vault.revision(), use="create")
        assert set(withdrawal["removed_comparison_ids"]) == {old, same_time_old, new}
        after_withdrawal = live.current().assist("canopy", "walk")
        assert after_withdrawal["preference_reset"]["id"] == first
        assert not influences(after_withdrawal)
        assert birch in live.current().assist("lesson", "walk", purpose="recall")["evidence_ids"]
        assert birch not in live.current().assist("lesson", "walk")["evidence_ids"]


def test_reset_requires_current_revision_and_preserves_episode_reactions(tmp_path, clock):
    with Vault.create(tmp_path / "owner.vault", "test") as vault:
        birch, _ = pair(vault, "lesson", DAY_ONE - timedelta(hours=1))
        live = LiveTwin(vault)
        stale = vault.revision()
        liked = vault.add(
            observation(
                "canopy birch",
                occurred_at=(DAY_ONE - timedelta(minutes=5)).isoformat(),
                uses=USES,
                reaction="positive",
            )
        )
        vault.add(
            observation(
                "canopy cedar",
                occurred_at=(DAY_ONE - timedelta(minutes=5)).isoformat(),
                uses=USES,
            )
        )
        untaught = live.current().assist("canopy", "walk")
        assert untaught["weights"][liked] > 0.5
        prior = taught(vault, live, birch)

        revision = vault.revision()
        with pytest.raises(VaultError, match="changed"):
            reset_preferences(vault, "walk", "create", expected_revision=stale)
        with pytest.raises(ValueError, match="revision"):
            reset_preferences(vault, "walk", "create", expected_revision="")
        with pytest.raises(ValueError, match="recall or create"):
            reset_preferences(vault, "walk", "inspect", expected_revision=revision)
        assert vault.revision() == revision
        assert influences(live.current().assist("canopy", "walk")) == {prior}

        reset_preferences(vault, "walk", "create", expected_revision=revision)
        result = live.current().assist("canopy", "walk")
        assert not influences(result)
        assert result["weights"] == untaught["weights"]
        assert result["weights"][liked] > 0.5
        assert vault.get(liked)["reaction"] == "positive"


def test_feedback_preview_ignores_future_and_invalid_resets():
    scope = {"context": "walk", "purpose": "create"}
    marker = {
        **scope,
        "kind": "comparison",
        "modality": "comparison",
        "event": "preference_reset",
        "schema_version": 1,
        "uses": [],
        "id": "reset",
        "occurred_at": DAY_ONE.isoformat(),
    }
    choice = {**scope, "kind": "comparison", "id": "choice", "occurred_at": DAY_ONE.isoformat()}
    future = {**marker, "id": "future", "occurred_at": DAY_TWO.isoformat()}
    invalid_shapes = (
        {"occurred_at": None},
        {"schema_version": 2},
        {"schema_version": True},
        {"schema_version": 1.0},
        {"modality": "note"},
        {"event": "future_event"},
        {"references": []},
        {"winner": None},
        {"uses": ["create"]},
        {"uses": None},
        {"id": 123},
        {"id": " "},
    )
    invalid = [{**marker, "id": "invalid", **fields} for fields in invalid_shapes]
    choices, active = activity_feedback(
        [marker, choice, future, *invalid], "walk", "create", at=DAY_ONE
    )
    assert choices == [choice]
    assert active == {"id": "reset", "occurred_at": DAY_ONE.isoformat()}
