import numpy as np
import pytest

from aitwin.capture import observation
from aitwin.episodes import ReviewSplit, remove_audio_memory, review, segment
from aitwin.preferences import _vectors, comparison
from aitwin.vault import Vault
from aitwin.workflow import LiveTwin, Twin

LOW_BANDS = [0, 20, 0, 0, 0, 0]
HIGH_BANDS = [0, 0, 0, 0, 20, 0]


def sound(bands):
    return {"version": 1, "bands": list(bands)}


def sample(bands, second, *, cue="training", uses=()):
    return observation(
        cue,
        modality="audio",
        occurred_at=f"2026-04-01T00:00:{second:02}Z",
        uses=uses,
        features={"audio_memory": sound(bands), "rms_dbfs": -25.0, "duration_seconds": 0.5},
    )


def test_acoustic_choice_transfers_only_to_its_approved_use(tmp_path):
    both = ("recall", "create")
    with Vault.create(tmp_path / "owner.vault", "synthetic test") as vault:
        training = {
            "low": vault.add(sample(LOW_BANDS, 0, uses=both)),
            "high": vault.add(sample(HIGH_BANDS, 1, uses=both)),
        }
        live = LiveTwin(vault)
        initial = live.current().assist("training", "collect impressions")
        assert [weight for weight in initial["weights"].values()] == [0.5, 0.5]
        assert {alt["source"]["id"] for alt in initial["alternatives"]} == set(training.values())
        assert len({alt["sound"] for alt in initial["alternatives"]}) == 2
        lesson = comparison(vault, initial, training["low"])
        held_low = vault.add(sample([1, 19, 0, 0, 0, 0], 9, cue="heldout", uses=both))
        held_high = vault.add(sample([0, 0, 0, 0, 19, 1], 10, cue="heldout", uses=both))
        snapshot = live.current()
        creation = snapshot.assist("heldout", "collect impressions")
        recall = snapshot.assist("heldout", "collect impressions", purpose="recall")
        assert creation["evidence_ids"] == [held_low, held_high]
        assert creation["ranking"][0]["feedback"][0]["comparison_id"] == lesson
        assert creation["ranking"][0]["sound"]
        assert {hit["choice_utility"] for hit in recall["ranking"]} == {0.0}
        assert set(recall["weights"].values()) == {0.5}

        baseline = snapshot.assist("heldout", "collect impressions", owner_feedback=False)
        vault.withdraw([training["low"]], revision=vault.revision(), use="create")
        refreshed = live.current()
        assert (
            refreshed.assist("heldout", "collect impressions")["weights"] == baseline["weights"]
        )
        assert (
            training["low"]
            in refreshed.assist("training", "collect impressions", purpose="recall")[
                "evidence_ids"
            ]
        )
        assert (
            training["low"]
            not in refreshed.assist("training", "collect impressions")["evidence_ids"]
        )


def test_sound_block_does_not_attenuate_earlier_features():
    audio = sample(LOW_BANDS, 0)
    legacy = {**audio, "features": remove_audio_memory(audio["features"])}
    vectors = _vectors([audio, legacy])
    np.testing.assert_array_equal(vectors[0, :-6], vectors[1, :-6])
    assert np.linalg.norm(vectors[0, -6:]) > 0
    assert not vectors[1, -6:].any()


def test_grouping_uses_the_opted_in_sound_summary():
    left, right = segment(
        [sample(LOW_BANDS, 0), sample([1, 19, 0, 0, 0, 0], 1), sample(HIGH_BANDS, 2)]
    )
    assert left["features"]["episode"]["sample_count"] == 2
    assert left["features"]["audio_memory"] == sound(LOW_BANDS)
    assert right["features"]["audio_memory"] == sound(HIGH_BANDS)
    assert right["features"]["episode"]["boundary"]["distances"]["audio_cosine"] == 1


def test_nearby_repeat_recall_preserves_distinct_recorded_sounds():
    rows = [
        {"id": uid, **sample(bands, i, uses=("recall",))}
        for i, (uid, bands) in enumerate(
            [
                ("a-first", LOW_BANDS),
                ("b-similar", [1, 19, 0, 0, 0, 0]),
                ("c-different", HIGH_BANDS),
                ("d-old", LOW_BANDS),
            ]
        )
    ]
    rows[-1]["features"].pop("audio_memory")
    result = Twin(rows).assist(
        "training", "remember this", purpose="recall", limit=2, repeat_within_seconds=300
    )
    assert result["evidence_ids"] == ["a-first", "c-different"]
    assert result["nearby_repeats"]["suppressed_before_cutoff"] == 2
    assert len(result["alternatives"]) == 2


@pytest.mark.parametrize("manual_split", [True, False])
def test_removing_sound_survives_a_review_split(tmp_path, monkeypatch, manual_split):
    drafts = [sample(LOW_BANDS, 0), sample(LOW_BANDS, 1)]
    answers = iter(["b", "x", "1", "s", "s"] if manual_split else ["b", "s", "s", "s"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    with Vault.create(tmp_path / "owner.vault", "synthetic test") as vault:

        def save(edited, original):
            assert original["features"]["audio_memory"] == sound(LOW_BANDS)
            assert "audio_memory" not in edited["features"]
            assert edited["features"]["rms_dbfs"] == -25.0
            if original["features"]["episode"]["sample_count"] == 2:
                return ReviewSplit((1,), "Review the two samples separately.")
            return vault.add(edited)

        result = review(drafts, vault, grouped=True, default_uses=("recall",), save=save)
        assert len(result["saved_ids"]) == 2
        for record in vault.records():
            assert record["uses"] == ["recall"]
            assert record["features"]["rms_dbfs"] == -25.0
            assert (
                "audio_cosine"
                not in record["features"]["episode"]["max_distance_from_representative"]
            )


def test_removing_sound_leaves_original_timing_and_other_features_intact():
    features = {
        "audio_memory": sound(LOW_BANDS),
        "rms_dbfs": -25.0,
        "episode": {
            "last_sample_at": "2026-04-01T00:00:02Z",
            "max_distance_from_representative": {"audio_cosine": 1, "rms_db": 4},
            "boundary": {"reason": "observed_change", "distances": {"audio_cosine": 0.6}},
        },
    }
    cleaned = remove_audio_memory(features)
    assert "audio_memory" not in cleaned and "audio_memory" in features
    assert cleaned["rms_dbfs"] == -25.0
    assert cleaned["episode"]["last_sample_at"] == "2026-04-01T00:00:02Z"
    assert cleaned["episode"]["max_distance_from_representative"] == {"rms_db": 4}
    assert cleaned["episode"]["boundary"]["distances"] == {}
    assert features["episode"]["boundary"]["distances"] == {"audio_cosine": 0.6}
