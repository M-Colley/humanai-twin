"""Exercise the matched authoring journal across failures and owner consent."""

import json
from itertools import combinations

import pytest
from PIL import Image

from aitwin import authoring_session as instrument
from aitwin.authoring_protocol import CSI_FACTORS
from aitwin.authoring_session import AuthoringSession
from aitwin.capture import observation
from aitwin.preferences import comparison
from aitwin.vault import Vault, VaultError
from aitwin.visual_memory import encode_visual
from aitwin.workflow import LiveTwin

BRIEFS = ("A poster about a forest path", "A poster about a forest stream")
CUES = ("forest path", "forest stream")
APPARATUS = "rehearsal:v1"


def prepare(source, journal, *, cues=CUES, neural=False, limit=2):
    return AuthoringSession.prepare(
        source,
        journal,
        briefs=BRIEFS,
        retrieval_cues=cues,
        context="forest posters",
        index=2,
        seed=812,
        duration_seconds=60,
        attempt_limit=2,
        size=64,
        limit=limit,
        apparatus=APPARATUS,
        neural=neural,
    )


def guide(description, color, *, uses=("recall", "create"), reaction="unspecified"):
    with Image.new("RGB", (32, 32), color) as image:
        return observation(
            description,
            uses=uses,
            reaction=reaction,
            modality="image",
            features={"visual_memory": encode_visual(image)},
        )


@pytest.fixture
def journaled(tmp_path, monkeypatch):
    owner_path = tmp_path / "owner.vault"
    journal_path = tmp_path / "study.vault"
    t = [10.0]
    monkeypatch.setattr(instrument, "time", lambda: t[0])
    with (
        Vault.create(owner_path, "owner") as source,
        Vault.create(journal_path, "study") as journal,
    ):
        source.add_many(
            guide(f"forest {name}", color)
            for name, color in (("path", "forestgreen"), ("stream", "steelblue"))
        )
        yield source, journal, prepare(source, journal), t


@pytest.mark.parametrize("neural", [False, True])
def test_preflight_requires_a_permitted_matching_guide_for_each_brief(tmp_path, neural):
    with (
        Vault.create(tmp_path / "owner.vault", "owner") as source,
        Vault.create(tmp_path / "study.vault", "study") as journal,
    ):
        source.add_many(
            [
                guide("Private path", "forestgreen"),
                guide("Private stream", "blue", uses=["recall"]),
                guide("Private stream", "white", reaction="negative"),
                observation("Private stream", uses=["create"]),
            ]
        )
        revision = source.revision()
        with pytest.raises(ValueError, match=r"^Brief 2 needs eligible creation evidence"):
            prepare(source, journal, cues=("path", "stream"), neural=neural)
        assert journal.records() == []
        assert source.revision() == revision


@pytest.mark.parametrize(("neural", "source_count"), [(False, 1), (True, 2)])
def test_preflight_reports_identical_conditions_and_applies_renderer_rules(
    tmp_path, neural, source_count
):
    with (
        Vault.create(tmp_path / "owner.vault", "owner") as source,
        Vault.create(tmp_path / "study.vault", "study") as journal,
    ):
        ids = source.add_many(
            [
                guide("Private forest", "forestgreen"),
                observation("Private forest", uses=["create"]),
            ]
        )
        session = prepare(source, journal, cues=("forest", "forest"), neural=neural)
        receipt = AuthoringSession.open(source, journal).readiness()
        assert receipt["renderer"] == ("neural" if neural else "procedural")
        assert receipt["briefs"] == [
            {
                "brief_number": index,
                "baseline_sources": source_count,
                "feedback_sources": source_count,
                "evidence_order_changed": False,
                "weights_changed": False,
            }
            for index in (1, 2)
        ]
        encoded = json.dumps(receipt)
        assert all(uid not in encoded for uid in ids)
        assert "Private" not in encoded and "forest" not in encoded
        assert "readiness" not in session.status()
        session.start()
        with pytest.raises(ValueError, match="enrolled for this session"):
            session.render(
                "May not switch apparatus",
                apparatus=APPARATUS,
                renderer=None if neural else object(),
            )
        assert session.status()["attempts_used"] == 0


def test_preflight_reports_effective_feedback(tmp_path):
    with (
        Vault.create(tmp_path / "owner.vault", "owner") as source,
        Vault.create(tmp_path / "study.vault", "study") as journal,
    ):
        ids = source.add_many([guide("Forest stream", color) for color in ("blue", "orange")])
        offered = LiveTwin(source).current().assist("stream", "forest posters")
        comparison(source, offered, max(ids))
        receipt = prepare(source, journal, cues=("stream", "stream"), limit=1).readiness()
        assert all(brief["evidence_order_changed"] for brief in receipt["briefs"])
        assert all(brief["weights_changed"] for brief in receipt["briefs"])


def test_source_change_during_preflight_leaves_journal_empty(tmp_path, monkeypatch):
    with (
        Vault.create(tmp_path / "owner.vault", "owner") as source,
        Vault.create(tmp_path / "study.vault", "study") as journal,
    ):
        source.add(guide("Forest stream", "steelblue"))
        check = instrument.authoring_readiness

        def revoke_after_check(*args, **kwargs):
            receipt = check(*args, **kwargs)
            source.withdraw([source.records()[0]["id"]], revision=source.revision(), use="create")
            return receipt

        monkeypatch.setattr(instrument, "authoring_readiness", revoke_after_check)
        with pytest.raises(VaultError, match="changed"):
            prepare(source, journal, cues=("stream", "stream"))
        assert journal.records() == []


def test_older_journals_check_readiness_before_reserving_attempts(journaled):
    source, journal, session, _ = journaled
    previous = journal.get(session.identifier)
    older = {key: value for key, value in previous.items() if key not in {"id", "readiness"}}
    journal.replace(session.identifier, older, expected=previous)
    reopened = AuthoringSession.open(source, journal)
    assert reopened.readiness() is None
    reopened.warm_up(apparatus=APPARATUS, renderer=None)
    assert reopened.readiness() == previous["readiness"]
    assert reopened.status()["attempts_used"] == 0

    previous = journal.get(session.identifier)
    older["retrieval_cues"] = ["forest path", "unmatched needlepoint"]
    journal.replace(session.identifier, older, expected=previous)
    reopened.start()
    with pytest.raises(ValueError, match=r"^Brief 2 needs eligible creation evidence"):
        reopened.render("Valid authored prompt", apparatus=APPARATUS)
    assert reopened.status()["attempts_used"] == 0


def test_two_blocks_use_fixed_controls_and_owner_selected_publication(journaled):
    source, journal, session, t = journaled
    original_revision = source.revision()
    assert set(session.status()).isdisjoint({"condition", "source_revision", "seed", "cue"})
    exported = []
    for period in (1, 2):
        t[0] += 100
        session.start()
        index, pixels = session.render("Use a paper cutout style.", apparatus=APPARATUS)
        assert index == 1 and session.image(1) == pixels
        index, _ = session.render("A second authored prompt.", apparatus=APPARATUS)
        assert index == 2
        with pytest.raises(ValueError, match="budget"):
            session.render("A third prompt.", apparatus=APPARATUS)
        session.finish(1, intention=f"Private intention for period {period}")
        assert session.final_image(period) == pixels
        session.survey(intention_fit=7)
        exported.append(pixels)
    assert source.revision() == original_revision
    pairs = [(left, right, left) for left, right in combinations(CSI_FACTORS, 2)]
    ratings = dict.fromkeys(CSI_FACTORS, [10, 10])
    session.record_csi(pairs, ratings, None)
    block1, block2 = journal.get(session.identifier)["blocks"]
    assert {block1["condition"], block2["condition"]} == {"baseline", "feedback"}
    assert [a["seed"] for a in block1["attempts"]] == [a["seed"] for a in block2["attempts"]]
    for block in (block1, block2):
        assert {a["trace"]["retrieval_cue"] for a in block["attempts"]} == {CUES[block["brief"]]}
        assert len({a["trace"]["authored_prompt"] for a in block["attempts"]}) == 2
    with session.approved_images() as items:
        assert items == []
    session.consent([1])
    reopened = AuthoringSession.open(source, journal)
    with reopened.approved_images() as items:
        assert len(items) == 1
        assert set(items[0]) == {"artifact", "brief", "png"} and items[0]["png"] == exported[0]
    with reopened.approved_images(private=True) as items:
        assert items[0]["csi"] == 100 and items[0]["intention_fit"] == 7
    reopened.consent([])
    with session.approved_images() as items:
        assert items == []


def test_resume_reservation_after_deadline_and_discard_counts_against_cap(journaled, monkeypatch):
    source, journal, session, t = journaled
    render_attempt = instrument.render_attempt

    def interrupted(*_args, **_kw):
        raise OSError("inference interrupted")

    session.start()
    monkeypatch.setattr(instrument, "render_attempt", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        session.render("First cue", apparatus=APPARATUS)
    session = AuthoringSession.open(source, journal)
    assert session.status()["pending_attempt"] and session.status()["attempts_used"] == 1
    with pytest.raises(ValueError, match="reserved"):
        session.render("Changed cue", apparatus=APPARATUS)
    session.abandon_pending()
    with pytest.raises(OSError, match="interrupted"):
        session.render("Second cue", apparatus=APPARATUS)
    reserved = journal.get(session.identifier)["blocks"][0]["attempts"][-1]
    t[0] += 61
    monkeypatch.setattr(instrument, "render_attempt", render_attempt)
    attempt, _ = session.render(apparatus=APPARATUS)
    assert attempt == 2 and session.status()["completed_images"] == [2]
    persisted = journal.get(session.identifier)["blocks"][0]["attempts"][-1]
    assert persisted["seed"] == reserved["seed"] and persisted["prompt"] == "Second cue"
    with pytest.raises(ValueError, match="time"):
        session.render("A late cue", apparatus=APPARATUS)


def test_permissions_change_during_render_rolls_back_image_result(journaled, monkeypatch):
    source, journal, session, _ = journaled
    render_attempt = instrument.render_attempt

    def convert_and_withdraw(*args, **kwargs):
        image, trace = render_attempt(*args, **kwargs)
        source.withdraw([source.records()[0]["id"]], revision=source.revision(), use="create")
        return image, trace

    session.start()
    monkeypatch.setattr(instrument, "render_attempt", convert_and_withdraw)
    with pytest.raises(VaultError, match="changed"):
        session.render("Canopy", apparatus=APPARATUS)
    state = journal.get(session.identifier)
    assert len(state["blocks"][0]["attempts"]) == 1
    assert "png" not in state["blocks"][0]["attempts"][0]
    with pytest.raises(VaultError, match="changed"):
        session.status()


def test_partial_csi_updates_preserve_the_shared_factor_choices(journaled):
    _, journal, session, _ = journaled
    for _ in range(2):
        session.start()
        session.finish()
        session.survey()
    pairs = [(left, right, left) for left, right in combinations(CSI_FACTORS, 2)]
    ratings = {factor: [value, value] for value, factor in enumerate(CSI_FACTORS)}
    session.record_csi(pairs, ratings, None)
    saved = journal.get(session.identifier)
    changed = [(left, right, right) for left, right, _ in pairs]
    with pytest.raises(ValueError, match="every previously scored block"):
        session.record_csi(changed, None, ratings)
    assert journal.get(session.identifier) == saved
    session.record_csi(
        [(right, left, winner) for left, right, winner in reversed(pairs)], None, ratings
    )
    later = journal.get(session.identifier)
    assert later["blocks"][0]["survey"] == later["blocks"][1]["survey"]
    session.record_csi(changed, ratings, ratings)
    corrected = journal.get(session.identifier)
    assert corrected["blocks"][0]["survey"]["csi"] != later["blocks"][0]["survey"]["csi"]
    assert corrected["blocks"][0]["survey"] == corrected["blocks"][1]["survey"]
