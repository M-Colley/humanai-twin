import numpy as np
import pytest
from PIL import Image

from aitwin.capture import observation
from aitwin.journey import export
from aitwin.preferences import comparison, instant
from aitwin.semantic import MiniLMEncoder
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual
from aitwin.workflow import LiveTwin, Twin, paired_creation


def event(text, *, minute=0, uses=("recall", "create"), **extra):
    return observation(text, occurred_at=f"2026-01-01T12:{minute:02}:00Z", uses=uses, **extra)


def test_paired_creation_isolates_signed_and_activity_feedback(tmp_path):
    with Vault.create(tmp_path / "owner", "test") as vault:
        amber = vault.add(event("Forest amber"))
        cobalt = vault.add(event("Forest cobalt"))
        neutral = paired_creation(vault, "forest", "walk", visual=False)
        assert neutral["baseline"] == neutral["personal"]

        vault.add(event("Amber", reaction="positive"))
        vault.add(event("Cobalt", reaction="neutral"))
        before = paired_creation(vault, "forest", "walk", visual=False)
        assert before["baseline"]["weights"][amber] == before["baseline"]["weights"][cobalt]
        assert before["personal"]["weights"][amber] > before["baseline"]["weights"][amber]

        choice = comparison(vault, before["personal"], amber)
        pair = paired_creation(vault, "forest", "walk", visual=False)
        assert all(
            row["choice_utility"] == 0 and not row["feedback"]
            for row in pair["baseline"]["ranking"]
        )
        winner = pair["personal"]["ranking"][0]
        assert winner["id"] == amber and winner["choice_utility"] > 0
        assert winner["feedback"][0]["comparison_id"] == choice
        assert pair["personal"]["weights"][amber] > before["personal"]["weights"][amber]
        assert pair["baseline"]["weights"] == before["baseline"]["weights"]


def test_paired_creation_shares_snapshot_time_guide_and_permissions(tmp_path, monkeypatch):
    import aitwin.workflow as workflow

    seen_times = []
    rank = workflow.rank

    def observe_rank(*args, **kwargs):
        seen_times.append(kwargs["at"])
        return rank(*args, **kwargs)

    monkeypatch.setattr(workflow, "rank", observe_rank)
    with Vault.create(tmp_path / "owner", "test") as vault:
        descriptor = encode_visual(Image.new("RGB", (12, 12), "green"))
        frame = vault.add(event("Forest evergreen", features={"visual_memory": descriptor}))
        note = vault.add(event("Forest", modality="audio"))
        hidden = vault.add(event("Forest withdrawn", uses=[]))
        recall = vault.add(event("Forest confidential", uses=["recall"]))
        negative = vault.add(event("Forest unpleasant", reaction="negative"))

        snapshots = []

        def read_once():
            assert not snapshots
            revision, rows = Vault.records_with_revision(vault)
            snapshots.append(revision)
            return revision, rows

        monkeypatch.setattr(vault, "records_with_revision", read_once)
        pair = paired_creation(
            vault, "forest", " painting ", limit=1, visual=False, require_guide=True
        )
        assert snapshots == [pair["revision"]]
        assert [t.isoformat() for t in seen_times] == [pair["evaluated_at"]] * 2
        assert [r["id"] for r in pair["records"]] == [frame]
        for arm in ("baseline", "personal"):
            brief = pair[arm]
            assert (brief["revision"], brief["purpose"], brief["context"]) == (
                pair["revision"],
                "create",
                "painting",
            )
            assert brief["evidence_ids"] == [frame]
            assert note not in brief["weights"]
            assert [r["id"] for r in brief["exclusions"]] == [negative]
        assert hidden not in str(pair) and recall not in str(pair)


def test_recall_reports_neighbor_ties_gaps_and_omits_overlapping_future_detail():
    records = [
        {
            "id": "first",
            **event(
                "The door opened.",
                features={"episode": "Tuesday lecture", "visual_memory": "my recollection"},
            ),
        },
        {"id": "hidden", **event("Private corridor", minute=1, uses=[])},
        {"id": "near", **event("The radio started.", minute=2)},
        {"id": "tied", **event("Someone waved.", minute=2)},
        {
            "id": "anchor",
            **event(
                "Watched the weir.",
                minute=3,
                features={"episode": {"last_sample_at": "2026-01-01T12:06:00Z"}},
            ),
        },
        {"id": "overlap", **event("An overlapping timestamp.", minute=5)},
        {"id": "later", **event("Entered the tunnel.", minute=7)},
        {"id": "distant", **event("Boarded a train.", minute=30)},
    ]
    result = Twin(records).assist(
        "weir", "remembering the walk", purpose="recall", around_seconds=120
    )
    (context,) = result["temporal_context"]
    assert context["anchor_id"] == "anchor"
    assert {r["id"] for r in context["before"]} == {"near", "tied"}
    assert [(r["id"], r["gap_seconds"]) for r in context["after"]] == [("later", 60)]
    assert "hidden" not in str(result)
    historical = Twin(records, before="2026-01-01T12:06:00Z").assist("weir", "walk")
    assert historical["evidence_ids"] == []
    assert Twin(records).assist("weir", "walk", purpose="recall", around_seconds=30)[
        "temporal_context"
    ] == [{"anchor_id": "anchor", "before": [], "after": []}]


def _timed_episode(text, second, *, error=0, basis="calibrated_device_anchor", uses=("recall",)):
    return observation(
        text,
        occurred_at=f"2026-01-01T12:00:{second}Z",
        modality="episode",
        encoder="aria-rgb-mic+owner",
        uses=uses,
        features={
            "aria_wall_time_basis": basis,
            "aria_wall_time_uncertainty_us": error,
            "aria_coverage_us": 0,
        },
    )


def test_recall_neighbors_require_proven_order_and_the_entire_gap_in_window(tmp_path):
    with Vault.create(tmp_path / "owner", "test") as vault:
        anchor, _, host, after, private = vault.add_many(
            [
                _timed_episode("Oak at the path", "10", error=1_000_000),
                _timed_episode("Raven above the bench", "10.500000", error=1_000_000),
                _timed_episode("Kite in the sky", "11", basis="first_rgb_host_receipt"),
                _timed_episode("Entering the meadow", "13", error=200_000),
                _timed_episode("Private path marker", "12.500000", uses=("create",)),
            ]
        )
        live = LiveTwin(vault)

        def recall(query, seconds):
            return live.current().assist(
                query, "the walk", purpose="recall", around_seconds=seconds
            )

        narrow = recall("oak", 4)
        assert narrow["evidence_ids"] == [anchor]
        assert narrow["temporal_context"] == [{"anchor_id": anchor, "before": [], "after": []}]
        wider = recall("oak", 5)
        assert wider["temporal_context"][0]["after"] == [
            {
                "id": after,
                "occurred_at": "2026-01-01T12:00:13+00:00",
                "minimum_gap_seconds": 1.8,
                "maximum_gap_seconds": 4.2,
                "description": "Entering the meadow",
            }
        ]
        assert private not in str(wider)
        untimed = recall("kite", 5)
        assert untimed["evidence_ids"] == [host]
        assert untimed["temporal_context"] == [
            {
                "anchor_id": host,
                "before": [],
                "after": [],
                "timing_unavailable": True,
            }
        ]


def test_recall_neighbors_keep_every_plausibly_closest_bounded_candidate():
    rows = [
        {"id": "anchor", **_timed_episode("Oak at the path", "10", error=250_000)},
        {"id": "one", **_timed_episode("Raven above the bench", "09", error=200_000)},
        {"id": "two", **_timed_episode("Kite in the sky", "08.750000", error=200_000)},
        {
            "id": "anchor-only-overlap",
            **_timed_episode("A quiet pond", "08.500000", error=200_000),
        },
        {"id": "farther", **_timed_episode("Entering the meadow", "08.200000", error=100_000)},
    ]
    result = Twin(rows).assist("oak", "the walk", purpose="recall", around_seconds=5)
    before = result["temporal_context"][0]["before"]
    assert [(r["id"], r["minimum_gap_seconds"], r["maximum_gap_seconds"]) for r in before] == [
        ("one", 0.55, 1.45),
        ("two", 0.8, 1.7),
    ]


def test_owner_comparison_expires_retracts_and_stale_offer_is_refused(tmp_path, monkeypatch):
    with Vault.create(tmp_path / "db", "test") as vault:
        left = vault.add(event("forest pine"))
        right = vault.add(event("forest birch"))
        live = LiveTwin(vault)
        initial = live.current().assist("forest", " Quiet  walk ")
        with pytest.raises(ValueError, match="LiveTwin"):
            comparison(vault, Twin(vault.records()).assist("forest", "walk"), left)
        choice = comparison(vault, initial, right)
        with pytest.raises(ValueError, match="changed|Reload"):
            comparison(vault, initial, left)
        now = instant(vault.get(choice)["occurred_at"])
        monkeypatch.setattr("aitwin.workflow.instant", lambda: now)
        snapshot = live.current()
        first = snapshot.assist("forest", "quiet walk")
        assert first["evidence_ids"][0] == right
        assert first["ranking"][0]["feedback"][0]["comparison_id"] == choice
        assert all(
            r["choice_utility"] == 0 for r in snapshot.assist("forest", "navigation")["ranking"]
        )
        from datetime import timedelta

        monkeypatch.setattr("aitwin.workflow.instant", lambda: now + timedelta(days=75))
        later = live.current().assist("forest", "quiet walk")
        assert 0 < later["ranking"][0]["choice_utility"] < first["ranking"][0]["choice_utility"]
        vault.forget(left)
        remaining = live.current().assist("forest", "quiet walk")
        assert remaining["evidence_ids"] == [right] and remaining["ranking"][0]["feedback"] == []
        with pytest.raises(KeyError):
            vault.get(choice)


def test_long_lived_encoder_reuses_documents_and_discards_withdrawn_vectors(tmp_path):
    class Counter(MiniLMEncoder):
        def __init__(self):
            self.calls = []

        def encode(self, texts):
            self.calls.extend(texts)
            return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384)

    encoder = Counter()
    with Vault.create(tmp_path / "db", "test") as vault:
        first = vault.add(event("birch"))
        live = LiveTwin(vault, semantic_model=encoder)
        snapshot = live.current()
        assert live.current() is snapshot and encoder.calls == ["birch"]
        second = vault.add(event("weir", uses=("recall",)))
        live.current()
        assert encoder.calls == ["birch", "weir"]
        vault.replace(first, event("sensitive", uses=[]))
        live.current()
        assert list(live.embeddings.vectors) == ["weir"]
        vault.replace(second, event("rock"))
        live.current()
        assert encoder.calls == ["birch", "weir", "rock"]
        live.clear()
        assert live.embeddings.vectors == {} and live.snapshot is None


def test_mixed_modality_guide_and_withdrawal_during_inference(tmp_path, monkeypatch):
    with Vault.create(tmp_path / "db", "test") as vault:
        note = vault.add(event("forest", modality="audio"))
        descriptor = encode_visual(Image.new("RGB", (12, 12), "blue"))
        frame = vault.add(
            event("forest birch bank", modality="image", features={"visual_memory": descriptor})
        )
        live = LiveTwin(vault)
        twin = live.current()
        brief = twin.assist("forest", "art", limit=2, require_guide=True)
        assert set(brief["evidence_ids"]) == {note, frame}
        assert twin.assist("forest", "art", limit=1, require_guide=True)["evidence_ids"] == [
            frame
        ]
        path = tmp_path / "personal.png"

        def during_inference(*a, **kw):
            with Vault.open(tmp_path / "db", "test") as second:
                second.forget(frame)
            return Image.new("RGB", (32, 32)), {}

        monkeypatch.setattr("aitwin.neural.generate_neural", during_inference)
        with pytest.raises(ValueError, match="changed"):
            export(live, brief, path, neural_model=tmp_path)
        assert not path.exists()
        assert live.current().assist("forest", "art", require_guide=True)["evidence_ids"] == []
