"""Review completed field observations without terminal input."""

from collections import deque
from copy import deepcopy

from . import field_aria
from .episodes import ReviewSplit, _apply_review_redactions, _groups
from .semantic import MiniLMEncoder
from .visual_memory import GAZE_VISUAL_MEMORY


class FieldDrafts:
    """Hold one bounded capture's undecided observations on the owner thread."""

    def __init__(self, vault, plan, replay, drafts, report, *, grouped, semantic_model=None):
        self._vault = vault
        self._source = plan.aria
        self._replay_notices = []
        self._options = (
            field_aria.review_options(
                self._source,
                vault,
                report,
                replay,
                grouped=grouped,
                notify=self._replay_notices.append,
            )
            if self._source is not None
            else {}
        )
        if (
            grouped
            and semantic_model is not None
            and not isinstance(semantic_model, MiniLMEncoder)
        ):
            semantic_model = MiniLMEncoder(semantic_model)
        self._segmentation = {
            "max_gap_seconds": max(30.0, 1.5 * plan.interval),
            "semantic_model": semantic_model,
        }
        completed = (i for i, slot in enumerate(report["slots"]) if slot["status"] == "completed")
        indexed = zip(completed, drafts, strict=True)
        cuts = self._options.get("cuts", ())
        self._pending = deque(
            (original, slots, (), False, False, False)
            for original, slots in _groups(indexed, grouped, cuts, self._segmentation)
        )

    def __bool__(self):
        return bool(self._pending)

    def disclose(self, render):
        if self._source is not None:
            field_aria.require_replay_source(self._source)
        guard = self._options.get("disclose")
        return render() if guard is None else guard(render)

    def preview(self):
        source, samples, grants, clear_features, clear_audio, clear_gaze = self._pending[0]
        draft = deepcopy(source)
        draft["uses"] = list(grants)
        prepare = self._options.get("prepare")
        notice = prepare(draft, source) if prepare is not None else None
        if self._source is not None and self._source.serial and self._source.anchor is None:
            notice = "The time uses the host's first RGB receipt. Transport delay was unmeasured."
        draft["features"] = _apply_review_redactions(
            draft["features"], clear_features, clear_audio, clear_gaze
        )
        return draft, samples, notice

    def discard(self):
        self._pending.popleft()

    def clear(self):
        self._pending.clear()

    def save(self, edited):
        self._replay_notices.clear()
        source = self._pending[0][0]
        persist = self._options.get("save")
        saved = self._vault.add(edited) if persist is None else persist(edited, source)
        if isinstance(saved, ReviewSplit):
            self.split(saved.cuts, edited)
        else:
            self.discard()
        return saved, bool(self._replay_notices)

    def split(self, cuts, edited):
        source, samples, _, clear_features, clear_audio, clear_gaze = self._pending[0]
        if not cuts or any(
            index not in samples or index == next(iter(samples)) for index in cuts
        ):
            raise ValueError("Choose a cut between samples in this draft.")
        pieces = list(_groups(samples.items(), True, cuts, self._segmentation))
        pieces[0][0]["features"]["episode"]["boundary"] = source["features"]["episode"][
            "boundary"
        ]
        features = edited["features"]
        clear_features = clear_features or "episode" not in features
        clear_audio = clear_audio or (
            "audio_memory" in source["features"] and "audio_memory" not in features
        )
        clear_gaze = clear_gaze or (
            GAZE_VISUAL_MEMORY in source["features"] and GAZE_VISUAL_MEMORY not in features
        )
        self.discard()
        self._pending.extendleft(
            (part, evidence, tuple(edited["uses"]), clear_features, clear_audio, clear_gaze)
            for part, evidence in reversed(pieces)
        )
