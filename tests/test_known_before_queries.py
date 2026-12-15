from datetime import UTC, datetime

import pytest
from PIL import Image

from aitwin import contrast, journey, preferences, workflow
from aitwin import vault as storage
from aitwin.capture import observation
from aitwin.cli import parser
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual

_EVENT = "2026-02-01T12:00:00Z"
_KNOWN = "2026-02-05T10:00:00+02:00"
_UTC_KNOWN = "2026-02-05T08:00:00+00:00"
_CUE = "forest"
_CONTEXT = "illustrating walks"


@pytest.fixture
def clock(monkeypatch):
    current = datetime(2026, 2, 3, 12, tzinfo=UTC)

    def move(stamp):
        nonlocal current
        current = datetime.fromisoformat(stamp)

    class OwnerClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return current.astimezone(tz)

    monkeypatch.setattr(storage, "_knowledge_now", lambda: current)
    monkeypatch.setattr(preferences, "datetime", OwnerClock)
    return move


def _observation(subject, **kwargs):
    return observation(
        f"Forest {subject}", occurred_at=_EVENT, uses=["recall", "create"], **kwargs
    )


def test_live_cutoff_ages_earlier_feedback_and_excludes_backdated_records(
    tmp_path, monkeypatch, clock
):
    times = []
    rank = workflow.rank

    def observe_rank(*args, **kwargs):
        times.append(kwargs["at"].isoformat())
        return rank(*args, **kwargs)

    monkeypatch.setattr(workflow, "rank", observe_rank)
    with Vault.create(tmp_path / "owner.vault", "owner") as vault:
        first = vault.add(_observation("birch"))
        second = vault.add(_observation("spruce"))
        live = workflow.LiveTwin(vault)
        offered = live.current().assist(_CUE, _CONTEXT)
        selected = preferences.comparison(vault, offered, first)

        clock("2026-02-08T12:00:00Z")
        later = vault.add(_observation("birch grove", reaction="positive"))
        reset = vault.add(
            {
                "schema_version": 1,
                "kind": "comparison",
                "modality": "comparison",
                "event": "preference_reset",
                "occurred_at": "2026-02-04T12:00:00Z",
                "purpose": "create",
                "context": _CONTEXT,
                "uses": [],
            }
        )
        historical = workflow.LiveTwin(vault, known_before=_KNOWN).current()
        assert set(historical.records) == {first, second}
        offer = historical.assist(_CUE, _CONTEXT)
        assert offer["known_before"] == times[-1] == _UTC_KNOWN
        assert "preference_reset" not in offer
        assert {f["comparison_id"] for r in offer["ranking"] for f in r["feedback"]} == {selected}
        with pytest.raises(ValueError, match="current activity"):
            preferences.comparison(vault, offer, first)

        current = live.current().assist(_CUE, _CONTEXT)
        assert current["preference_reset"]["id"] == reset
        assert later in current["evidence_ids"]
        earlier_boundary = "2026-02-02T12:00:00+00:00"
        combined = workflow.LiveTwin(vault, before=earlier_boundary, known_before=_KNOWN)
        combined_result = combined.current().assist(_CUE, _CONTEXT)
        assert times[-1] == earlier_boundary
        assert not any(row["feedback"] for row in combined_result["ranking"])


def test_journey_cutoff_is_read_only_and_bound_to_generation(tmp_path, clock):
    with Vault.create(tmp_path / "owner.vault", "owner") as vault:
        draft = _observation("birch")
        retained = vault.add(draft)
        clock("2026-02-06T12:00:00Z")
        vault.add(_observation("maple"))
        command = ["journey", _CUE, "--context", _CONTEXT, "--known-before", _KNOWN]
        result = journey.run(parser().parse_args(command), vault)["assistance"]
        assert result["evidence_ids"] == [retained]
        assert result["known_before"] == _UTC_KNOWN
        with pytest.raises(ValueError, match="current activity"):
            journey.run(parser().parse_args([*command, "--teach"]), vault)
        output = tmp_path / "changed-cutoff.png"
        with pytest.raises(ValueError, match="new creation brief"):
            journey.export(workflow.LiveTwin(vault), result, output)
        assert not output.exists()


def test_event_cutoff_offer_cannot_train_current_preferences(tmp_path, clock):
    with Vault.create(tmp_path / "owner.vault", "owner") as vault:
        first = vault.add(_observation("birch"))
        vault.add(_observation("maple"))
        revision = vault.revision()
        historical = workflow.LiveTwin(vault, before=_KNOWN).current()
        offer = historical.assist(_CUE, _CONTEXT)
        assert len(offer["alternatives"]) == 2
        with pytest.raises(ValueError, match="current activity"):
            preferences.comparison(vault, offer, first)
        command = ["journey", _CUE, "--context", _CONTEXT, "--before", _KNOWN, "--teach"]
        with pytest.raises(ValueError, match="current activity"):
            journey.run(parser().parse_args(command), vault)
        assert vault.revision() == revision
        assert offer["before"] == _UTC_KNOWN


@pytest.mark.parametrize("cutoff", ["", "2026-01-02T07:00"])
def test_invalid_event_cutoff_fails_before_replay(tmp_path, monkeypatch, cutoff):
    manifest = tmp_path / "replay.jsonl"
    manifest.write_text('{"at":"2026-01-01T12:00:00Z","note":"Forest birch"}', encoding="utf-8")
    command = ["journey", _CUE, "--context", _CONTEXT, "--before", cutoff]
    command.extend(["--manifest", str(manifest), "--stream", "study", "--use", "create"])
    monkeypatch.setattr("builtins.input", lambda prompt: "s")
    with Vault.create(tmp_path / "owner.vault", "owner") as vault:
        with pytest.raises(ValueError):
            journey.run(parser().parse_args(command), vault)
        assert vault.records() == []
        with pytest.raises(ValueError):
            workflow.LiveTwin(vault, before=cutoff).current()


def test_generation_binds_both_cutoffs_even_for_identical_sources(tmp_path, clock):
    features = {"visual_memory": encode_visual(Image.new("RGB", (20, 20), "green"))}
    with Vault.create(tmp_path / "owner.vault", "owner") as vault:
        vault.add(_observation("birch", features=features))
        stop = "2026-02-02T12:00:00Z"
        output = tmp_path / "original.png"
        command = [
            "journey",
            _CUE,
            "--context",
            _CONTEXT,
            "--before",
            stop,
            "--known-before",
            _KNOWN,
            "--size",
            "64",
            "--output",
            str(output),
        ]
        result = journey.run(parser().parse_args(command), vault)
        assert output.is_file()
        brief = result["assistance"]
        changed = tmp_path / "changed.png"
        for before, known in ((None, _KNOWN), (_KNOWN, _KNOWN), (stop, None)):
            live = workflow.LiveTwin(vault, before=before, known_before=known)
            with pytest.raises(ValueError, match="new creation brief"):
                journey.export(live, brief, changed, size=64)
            assert not changed.exists()
        for key in ("assistance", "generation"):
            assert result[key]["before"] == "2026-02-02T12:00:00+00:00"
            assert result[key]["known_before"] == _UTC_KNOWN


def test_matched_contrast_uses_same_knowledge_cutoff_for_both_images(tmp_path, clock):
    features = {"visual_memory": encode_visual(Image.new("RGB", (20, 20), "green"))}
    with Vault.create(tmp_path / "owner.vault", "owner") as vault:
        retained = vault.add(_observation("birch", features=features))
        vault.add(
            observation(
                "Forest larch",
                occurred_at="2026-02-03T10:00:00Z",
                uses=["create"],
                features=features,
            )
        )
        clock("2026-02-06T12:00:00Z")
        vault.add(_observation("spruce", features=features))
        output = tmp_path / "pair.zip"
        args = parser().parse_args(
            [
                "contrast",
                _CUE,
                "--context",
                _CONTEXT,
                "--size",
                "64",
                "--output",
                str(output),
                "--known-before",
                _KNOWN,
                "--before",
                "2026-02-02T12:00:00Z",
            ]
        )
        result = contrast.run(args, vault)
        assert output.is_file()
        assert result["known_before"] == _UTC_KNOWN
        assert result["before"] == result["evaluated_at"] == "2026-02-02T12:00:00+00:00"
        assert {tuple(arm["evidence_ids"]) for arm in result["images"].values()} == {(retained,)}
