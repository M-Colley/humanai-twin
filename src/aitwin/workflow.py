"""An activity links current permissions, approved memories, creation and owner feedback."""

from copy import copy
from math import exp

from . import audio_memory
from .history import is_preference_event, neighbors, select_history
from .model import PersonalModel, grounded_brief
from .preferences import (
    activity_feedback,
    context_name,
    instant,
    latest_feedback_at,
    permits_choice,
    rank,
    source_ref,
)
from .recall_groups import NearbyRepeats
from .semantic import DocumentEmbeddings, MiniLMEncoder
from .visual_memory import (
    GAZE_VISUAL_MEMORY,
    appearance_from,
    creation_sources,
    describe_visual,
    descriptor_from,
)

_GAZE_SCOPE = "gaze-selected region"


def _knowledge_snapshot(vault, known_before):
    if known_before is None:
        return vault.records_with_revision()
    return vault.records_with_revision(known_before=known_before.isoformat())


class Twin:
    """A consistent owner snapshot. Alive only as long as the owning application holds it."""

    def __init__(
        self,
        records,
        *,
        semantic_model=None,
        since=None,
        before=None,
        modality=None,
        _known_before=None,
        _document_cache=None,
        _revision=None,
    ):
        records = list(records)
        self._preference_events = [r for r in records if is_preference_event(r)]
        history = select_history(records, since=since, before=before, modality=modality)
        self.records = {r["id"]: r for r in history}
        self._appearances = {
            r["id"]: appearance
            for r in history
            if r.get("uses") and (appearance := appearance_from(r))[0] is not None
        }
        self.visual_ids = set(self._appearances)
        self._gaze_ids = {
            uid for uid, (_, key) in self._appearances.items() if key == GAZE_VISUAL_MEMORY
        }
        self.before = instant(before) if before is not None else None
        # Only an already filtered, authenticated snapshot may set this cutoff.
        self._known_before = _known_before
        self._feedback_before = min(
            (cutoff for cutoff in (self.before, self.known_before) if cutoff is not None),
            default=None,
        )
        self.revision = _revision
        self.model = PersonalModel(
            history,
            semantic_model=semantic_model,
            _document_cache=_document_cache,
            _revision=_revision,
        )

    @property
    def known_before(self):
        return self._known_before

    def assist(
        self,
        query,
        context,
        *,
        purpose="create",
        limit=3,
        visual=False,
        require_guide=False,
        around_seconds=None,
        repeat_within_seconds=None,
        owner_feedback=True,
        cue=None,
        _evaluated_at=None,
    ):
        """Build a brief from permitted evidence matching the supplied text and media."""
        if type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("Choose between 1 and 64 sources.")
        if cue is not None and query is None:
            query = ""
        context = context_name(context)
        if around_seconds is not None and purpose != "recall":
            raise ValueError("Temporal context requires recall permission.")
        if repeat_within_seconds is not None and purpose != "recall":
            raise ValueError("Grouping nearby repeats requires recall permission.")
        sources = {uid: r for uid, r in self.records.items() if permits_choice(r, purpose)}
        ids = {uid for uid, r in sources.items() if not visual or uid in self.visual_ids}
        grouping = (
            NearbyRepeats(sources, repeat_within_seconds)
            if repeat_within_seconds is not None
            else None
        )
        eligible = self.model.iter_candidates(
            query, purpose, allowed_ids=ids, use_reactions=owner_feedback, cue=cue
        )
        excluded = []
        if purpose == "create":
            denied = {
                uid
                for uid, r in self.records.items()
                if purpose in r.get("uses", ()) and r.get("reaction") == "negative"
            }
            if denied:
                excluded = [
                    r["id"]
                    for r in self.model.candidates(
                        query,
                        purpose,
                        limit=limit,
                        allowed_ids=denied,
                        use_reactions=owner_feedback,
                        cue=cue,
                    )
                ]
        evaluated_at = self._feedback_before or _evaluated_at or instant()
        choices, active_reset = (
            activity_feedback(
                self._preference_events,
                context,
                purpose,
                at=evaluated_at,
                before=self._feedback_before,
            )
            if owner_feedback
            else ((), None)
        )
        selected, alternatives = rank(
            eligible,
            sources,
            choices,
            context=context,
            purpose=purpose,
            at=evaluated_at,
            limit=limit,
            guide_ids=self.visual_ids if require_guide else None,
            select_representatives=grouping,
        )
        result = grounded_brief(query, selected, excluded[:limit])
        for evidence in result["evidence"]:
            if evidence["id"] in self._gaze_ids:
                evidence["appearance_scope"] = _GAZE_SCOPE
        result["purpose"] = purpose
        result["revision"] = self.revision
        result["context"] = context
        if cue is not None:
            result["cue_modalities"] = list(cue.modalities)
        if self.before is not None:
            result["before"] = self.before.isoformat()
        if self.known_before is not None:
            result["known_before"] = self.known_before.isoformat()
        if active_reset is not None:
            result["preference_reset"] = active_reset
        if self.revision and self._feedback_before is None and alternatives:
            # The offer and the write share a revision, even if the host clock moves back.
            latest = latest_feedback_at(self._preference_events, context, purpose)
            if latest is not None:
                result["latest_feedback_at"] = latest.isoformat()
        sound = {
            uid: {"sound": audio_memory.describe_audio(descriptor)}
            for uid in dict.fromkeys(r["id"] for r in [*selected, *alternatives])
            if (descriptor := audio_memory.descriptor_from(sources[uid])) is not None
        }
        result["ranking"] = [
            {
                **{
                    k: row[k] for k in ("id", "score", "base_score", "choice_utility", "feedback")
                },
                **sound.get(row["id"], {}),
            }
            for row in selected
        ]
        if cue is not None:
            for row, details in zip(selected, result["ranking"], strict=True):
                # The learned-order branch for nearby grouping may rebuild its hit rows.
                similarities = row.get("cue_similarity") or cue.similarities(sources[row["id"]])
                if similarities is not None:
                    details["cue_similarity"] = similarities
        # Normalize across selected observations. A choice can change mixture weights without
        # removing a relevant, permitted source from the result.
        masses = {
            r["id"]: max(1e-12, r["base_score"]) * exp(max(-8, min(8, r["choice_utility"])))
            for r in selected
        }
        total = sum(masses.values())
        result["weights"] = {uid: mass / total for uid, mass in masses.items()}
        result["alternatives"] = [
            {
                "source": source_ref(sources[r["id"]]),
                "description": r["description"],
                "occurred_at": r["occurred_at"],
                "visual": r["id"] in self.visual_ids,
                **self._appearance_details(r["id"]),
                **sound.get(r["id"], {}),
            }
            for r in alternatives
        ]
        result["source_refs"] = [source_ref(sources[r["id"]]) for r in selected]
        if around_seconds is not None:
            result["temporal_context"] = neighbors(
                self.records.values(), result["evidence_ids"], around_seconds
            )
        if grouping is not None:
            result["nearby_repeats"] = {
                "within_seconds": repeat_within_seconds,
                "suppressed_before_cutoff": grouping.suppressed_count,
            }
        return result

    def _project_choices(self, ids):
        """Share the current model with a read-only projection of the selected choices."""
        projected = copy(self)
        projected.revision = None
        projected._preference_events = [
            row for row in self._preference_events if row["id"] in ids and "event" not in row
        ]
        return projected

    def _appearance_details(self, uid):
        if uid not in self.visual_ids:
            return {"appearance": None}
        description = describe_visual(self._appearances[uid][0])
        if uid in self._gaze_ids:
            return {
                "appearance": f"{_GAZE_SCOPE.capitalize()}. {description}",
                "appearance_scope": _GAZE_SCOPE,
            }
        return {"appearance": description}


def _creation_comparison_snapshot(vault, before, known_before, cue):
    cutoff = instant(known_before) if known_before is not None else None
    event_stop = instant(before) if before is not None else None
    revision, rows = _knowledge_snapshot(vault, cutoff)
    evaluated_at = (
        min((bound for bound in (cutoff, event_stop) if bound is not None), default=None)
        or instant()
    )
    details = {"revision": revision, "evaluated_at": evaluated_at.isoformat()}
    if event_stop is not None:
        details["before"] = event_stop.isoformat()
    if cutoff is not None:
        details["known_before"] = cutoff.isoformat()
    if cue is not None:
        details["cue_modalities"] = list(cue.modalities)
    return rows, cutoff, evaluated_at, details


def paired_creation(
    vault,
    query,
    context,
    *,
    limit=3,
    semantic_model=None,
    visual=True,
    require_guide=False,
    before=None,
    known_before=None,
    cue=None,
):
    """Compare learned and feedback-free creation from one authenticated owner snapshot.

    Both briefs use the same retrieval index, query and media cue, evidence limit and guide rules.
    An optional knowledge cutoff restricts the current retained versions for both briefs.
    The returned records are the union of their selected observations. Compare the
    revision with the current vault before exporting either arm.
    """
    rows, cutoff, evaluated_at, details = _creation_comparison_snapshot(
        vault, before, known_before, cue
    )
    creation_rows = (
        row
        for row in rows
        if "create" in row.get("uses", ())
        or (is_preference_event(row) and row.get("purpose") == "create")
    )
    twin = Twin(
        creation_rows,
        semantic_model=semantic_model,
        before=details.get("before"),
        _known_before=cutoff,
        _document_cache=DocumentEmbeddings(vault) if semantic_model is not None else None,
        _revision=details["revision"],
    )
    options = dict(
        limit=limit,
        visual=visual,
        require_guide=require_guide,
        cue=cue,
        _evaluated_at=evaluated_at,
    )
    baseline = twin.assist(query, context, owner_feedback=False, **options)
    personal = twin.assist(query, context, **options)
    sources = dict.fromkeys([*baseline["evidence_ids"], *personal["evidence_ids"]])
    return {
        **details,
        "records": [twin.records[uid] for uid in sources],
        "baseline": baseline,
        "personal": personal,
    }


def paired_gaze_creation(
    vault,
    query,
    context,
    *,
    limit=3,
    semantic_model=None,
    before=None,
    known_before=None,
    cue=None,
):
    """Select once by whole-frame relevance, then vary only the rendering appearance.

    Both arms share the brief, source order and weights. Only currently allowed observations
    with both appearance summaries can enter. The vault revision guards later publication.
    """
    rows, cutoff, evaluated_at, details = _creation_comparison_snapshot(
        vault, before, known_before, cue
    )
    whole, gaze = {}, {}
    for row, _ in creation_sources(rows, [r["id"] for r in rows], None):
        region = descriptor_from(row, key=GAZE_VISUAL_MEMORY)
        if region is None or descriptor_from(row) is None:
            continue
        uid = row["id"]
        features = dict(row["features"])
        del features[GAZE_VISUAL_MEMORY]
        whole[uid] = {**row, "features": features}
        gaze[uid] = {**row, "features": {**features, "visual_memory": region}}
    twin = Twin(
        whole.values(),
        semantic_model=semantic_model,
        before=details.get("before"),
        _known_before=cutoff,
        _revision=details["revision"],
    )
    brief = twin.assist(
        query,
        context,
        visual=True,
        cue=cue,
        limit=limit,
        owner_feedback=False,
        _evaluated_at=evaluated_at,
    )
    selected = brief["evidence_ids"]
    if not selected:
        raise ValueError(
            "No matching creation-approved observation has both appearance summaries."
        )
    return {
        **details,
        "brief": brief,
        "records": {
            "whole_frame": [whole[uid] for uid in selected],
            "gaze_region": [gaze[uid] for uid in selected],
        },
    }


class LiveTwin:
    """Share a fit across interactions while the authenticated vault revision remains current."""

    def __init__(self, vault, *, known_before=None, **options):
        self.vault, self.options = vault, options
        self._known_before = instant(known_before) if known_before is not None else None
        semantic = options.get("semantic_model")
        if semantic is not None and not isinstance(semantic, MiniLMEncoder):
            self.options["semantic_model"] = MiniLMEncoder(semantic)
        self.embeddings = DocumentEmbeddings(vault) if semantic is not None else None
        self.token = self.snapshot = None

    @property
    def known_before(self):
        return self._known_before

    def current(self):
        if self.snapshot is None or self.token != self.vault.revision():
            token, rows = _knowledge_snapshot(self.vault, self._known_before)
            snapshot = Twin(
                rows,
                _known_before=self._known_before,
                _document_cache=self.embeddings,
                _revision=token,
                **self.options,
            )
            self.token, self.snapshot = token, snapshot
        return self.snapshot

    def clear(self):
        self.token = self.snapshot = None
        if self.embeddings is not None:
            self.embeddings.retain(())
