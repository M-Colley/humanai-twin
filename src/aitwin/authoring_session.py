"""Run a matched two-block authoring task in a separate encrypted study journal."""

from __future__ import annotations

import base64
from contextlib import contextmanager
from secrets import token_hex
from time import time

from .authoring_protocol import allocate, attempt_seed, score_csi
from .authoring_render import authoring_readiness, render_attempt, warm_authoring
from .preferences import context_name
from .vault import VaultError

_PROTOCOL = "matched-authoring-v1"
_MAX_PNG = 4 * 1024 * 1024


def _text(value, label, maximum):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= maximum:
        raise ValueError(f"Enter {label} using 1 to {maximum} characters.")
    return value.strip()


def _integer(value, label, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Choose {label} between {minimum} and {maximum}.")
    return value


class AuthoringSession:
    """Coordinate bounded authoring with one immutable owner-vault revision."""

    def __init__(self, source, journal, identifier, source_revision):
        self.source = source
        self.journal = journal
        self.identifier = identifier
        self._source_revision = source_revision

    @classmethod
    def prepare(
        cls,
        source,
        journal,
        *,
        briefs,
        retrieval_cues,
        context,
        index,
        seed,
        duration_seconds,
        attempt_limit,
        size,
        limit,
        apparatus,
        neural=False,
        semantic_model=None,
    ):
        assignment = allocate(index, seed)
        if not isinstance(briefs, (list, tuple)) or len(briefs) != 2:
            raise ValueError("Supply two matched briefs.")
        briefs = [_text(brief, "a brief", 1200) for brief in briefs]
        if briefs[0].casefold() == briefs[1].casefold():
            raise ValueError("Supply two distinct matched briefs.")
        if not isinstance(retrieval_cues, (list, tuple)) or len(retrieval_cues) != 2:
            raise ValueError("Supply one enrolled retrieval cue per brief.")
        source_revision = source.revision()
        revision, rows = journal.records_with_revision()
        if source_revision == revision or rows:
            raise ValueError("Prepare the study in a separate, empty encrypted journal.")
        record = {
            "protocol": _PROTOCOL,
            "stage": "ready",
            "period": 0,
            "briefs": briefs,
            "retrieval_cues": [_text(cue, "a retrieval cue", 500) for cue in retrieval_cues],
            "context": context_name(context),
            "index": index,
            "seed": seed,
            "source_revision": source_revision,
            "duration_seconds": _integer(duration_seconds, "the duration in seconds", 1, 3600),
            "attempt_limit": _integer(attempt_limit, "the attempt budget", 1, 8),
            "size": _integer(size, "the image size", 64, 1024),
            "limit": _integer(limit, "the evidence budget", 1, 64),
            "apparatus": _text(apparatus, "an apparatus identifier", 200),
            "approved": [],
            "blocks": [
                {**arm, "attempts": [], "started_at": None, "final": None, "survey": None}
                for arm in assignment
            ],
        }
        if record["size"] % 16:
            raise ValueError("Choose an image size divisible by 16.")
        record["readiness"] = authoring_readiness(
            source,
            record["retrieval_cues"],
            context=record["context"],
            limit=record["limit"],
            neural=neural,
            semantic_model=semantic_model,
            expected_revision=source_revision,
        )
        with source.guard_revision(source_revision):
            identifier = journal.add_checked(record, expected=[], expected_revision=revision)
        return cls(source, journal, identifier, source_revision)

    @classmethod
    def open(cls, source, journal):
        _, total, _, rows, _ = journal.records_page(0, limit=1)
        if total != 1 or rows[0].get("protocol") != _PROTOCOL:
            raise ValueError("Open the encrypted authoring journal for this session.")
        return cls(source, journal, rows[0]["id"], rows[0]["source_revision"])

    def source_is_current(self):
        return self.source.revision() == self._source_revision

    def _state_and_revision(self):
        revision, rows = self.journal.records_with_revision()
        if (
            len(rows) != 1
            or rows[0]["id"] != self.identifier
            or rows[0].get("protocol") != _PROTOCOL
        ):
            raise ValueError("Open the encrypted authoring journal for this session.")
        state = rows[0]
        if state["source_revision"] != self._source_revision or not self.source_is_current():
            raise VaultError("The source vault changed. Start a new matched session.")
        return state, revision

    def _state(self):
        return self._state_and_revision()[0]

    def _save(self, state, previous):
        with self.source.guard_revision(state["source_revision"]):
            self.journal.replace(
                self.identifier,
                {key: value for key, value in state.items() if key != "id"},
                expected=previous,
            )

    def readiness(self):
        """Return aggregate enrollment diagnostics for the private facilitator terminal."""
        return self._state().get("readiness")

    def _verify_readiness(self, previous, *, neural, semantic_model):
        readiness = previous.get("readiness")
        if readiness is not None:
            if (readiness["renderer"] == "neural") != neural or (
                readiness["retrieval"] == "hybrid"
            ) != (semantic_model is not None):
                raise ValueError(
                    "Use the renderer and retrieval settings enrolled for this session."
                )
            return previous
        # Earlier journals have no preflight. Evaluate their sealed source before using an attempt.
        readiness = authoring_readiness(
            self.source,
            previous["retrieval_cues"],
            context=previous["context"],
            limit=previous["limit"],
            neural=neural,
            semantic_model=semantic_model,
            expected_revision=previous["source_revision"],
        )
        state = _copy_state(previous)
        state["readiness"] = readiness
        self._save(state, previous)
        return state

    @staticmethod
    def _block(state):
        return state["blocks"][state["period"]]

    @staticmethod
    def _stage(state, required):
        if state["stage"] != required:
            raise ValueError(f"This action requires the {required} stage.")

    @staticmethod
    def _pending(attempts):
        return bool(attempts and "png" not in attempts[-1] and "abandoned_at" not in attempts[-1])

    def status(self):
        state, revision = self._state_and_revision()
        block = self._block(state)
        return {
            "stage": state["stage"],
            "period": state["period"] + 1,
            "brief": state["briefs"][block["brief"]],
            "deadline": (
                block["started_at"] + state["duration_seconds"]
                if block["started_at"] is not None
                else None
            ),
            "attempt_limit": state["attempt_limit"],
            "attempts_used": len(block["attempts"]),
            "completed_attempts": sum("png" in attempt for attempt in block["attempts"]),
            "completed_images": [
                i for i, attempt in enumerate(block["attempts"], 1) if "png" in attempt
            ],
            "pending_attempt": self._pending(block["attempts"]),
            "approved": state["approved"],
            "sharing_revision": revision if state["stage"] == "complete" else None,
            "finals": [
                period + 1
                for period, result in enumerate(state["blocks"])
                if result["final"] is not None
            ],
        }

    def start(self):
        previous = self._state()
        self._stage(previous, "ready")
        state = _copy_state(previous)
        block = self._block(state)
        block["started_at"] = time()
        state["stage"] = "authoring"
        self._save(state, previous)

    def warm_up(self, *, apparatus, renderer, semantic_model=None):
        state = self._state()
        if apparatus != state["apparatus"]:
            raise ValueError("Use the renderer and retrieval settings enrolled for this session.")
        if state["stage"] == "ready" and state["period"] == 0:
            self._verify_readiness(
                state, neural=renderer is not None, semantic_model=semantic_model
            )
        if renderer is not None and state["stage"] in ("ready", "authoring"):
            warm_authoring(renderer, state["size"])

    def render(self, prompt=None, *, apparatus, renderer=None, semantic_model=None):
        previous = self._state()
        self._stage(previous, "authoring")
        if apparatus != previous["apparatus"]:
            raise ValueError("Use the renderer and retrieval settings enrolled for this session.")
        previous = self._verify_readiness(
            previous, neural=renderer is not None, semantic_model=semantic_model
        )
        block = self._block(previous)
        attempts = block["attempts"]
        pending = self._pending(attempts)
        if pending:
            if prompt is not None:
                raise ValueError("Resume the reserved attempt before entering another prompt.")
        else:
            now = time()
            if (
                not block["started_at"]
                <= now
                < block["started_at"] + previous["duration_seconds"]
            ):
                raise ValueError(
                    "The authoring time is closed. Choose a completed image or skip."
                )
            if len(attempts) >= previous["attempt_limit"]:
                raise ValueError("The render budget is spent. Choose a completed image or skip.")
            state = _copy_state(previous)
            self._block(state)["attempts"].append(
                {
                    "prompt": _text(prompt, "an authoring prompt", 1600),
                    "seed": attempt_seed(state["index"], len(attempts), state["seed"]),
                    "submitted_at": now,
                    "artifact": token_hex(16),
                }
            )
            self._save(state, previous)
            previous = state
            block = self._block(previous)
        attempt = block["attempts"][-1]
        png, trace = render_attempt(
            self.source,
            previous["source_revision"],
            retrieval_cue=previous["retrieval_cues"][block["brief"]],
            authored_prompt=attempt["prompt"],
            context=previous["context"],
            condition=block["condition"],
            seed=attempt["seed"],
            size=previous["size"],
            limit=previous["limit"],
            renderer=renderer,
            semantic_model=semantic_model,
        )
        if not isinstance(png, bytes) or not 0 < len(png) <= _MAX_PNG:
            raise ValueError("The rendered image exceeds the study's storage limit.")
        state = _copy_state(previous)
        self._block(state)["attempts"][-1].update(
            png=base64.b64encode(png).decode("ascii"), trace=trace, completed_at=time()
        )
        self._save(state, previous)
        return len(block["attempts"]), png

    def abandon_pending(self):
        previous = self._state()
        self._stage(previous, "authoring")
        state = _copy_state(previous)
        attempts = self._block(state)["attempts"]
        if not self._pending(attempts):
            raise ValueError("There is no reserved attempt to discard.")
        attempts[-1]["abandoned_at"] = time()
        self._save(state, previous)

    def image(self, attempt):
        state = self._state()
        attempts = self._block(state)["attempts"]
        _integer(attempt, "a completed attempt", 1, len(attempts))
        image = attempts[attempt - 1].get("png")
        if image is None:
            raise ValueError("This attempt is awaiting its image.")
        return base64.b64decode(image, validate=True)

    def final_image(self, period):
        state = self._state()
        _integer(period, "a period", 1, 2)
        block = state["blocks"][period - 1]
        if block["final"] is None:
            raise ValueError("This period has no final image.")
        return base64.b64decode(block["attempts"][block["final"]]["png"], validate=True)

    def finish(self, attempt=None, *, intention=None):
        previous = self._state()
        self._stage(previous, "authoring")
        state = _copy_state(previous)
        block = self._block(state)
        if attempt is not None:
            _integer(attempt, "a completed attempt", 1, len(block["attempts"]))
            if "png" not in block["attempts"][attempt - 1]:
                raise ValueError("Choose a completed image.")
            block["final"] = attempt - 1
            block["intention"] = _text(intention, "an intention", 1200)
        state["stage"] = "survey"
        self._save(state, previous)

    def survey(self, *, intention_fit=None):
        previous = self._state()
        self._stage(previous, "survey")
        state = _copy_state(previous)
        block = self._block(state)
        results = {}
        if intention_fit is not None:
            if block["final"] is None:
                raise ValueError("Intention fit requires a selected final image.")
            results["intention_fit"] = _integer(intention_fit, "intention fit", 1, 7)
        block["survey"] = results
        state["stage"] = "complete"
        if not state["period"]:
            state["period"] = 1
            state["stage"] = "ready"
        self._save(state, previous)

    def record_csi(self, pairs, first_ratings, second_ratings):
        previous = self._state()
        self._stage(previous, "complete")
        if first_ratings is None and second_ratings is None:
            raise ValueError("Supply CSI responses for at least one block.")
        state = _copy_state(previous)
        responses = first_ratings, second_ratings
        for block, ratings in zip(state["blocks"], responses, strict=True):
            if ratings is not None:
                block["survey"] = {
                    **block["survey"],
                    "csi": score_csi(pairs, ratings),
                    "csi_ratings": {factor: list(values) for factor, values in ratings.items()},
                }
        canonical_pairs = sorted(
            [*sorted((left, right)), winner] for left, right, winner in pairs
        )
        if (
            "csi_pairs" in previous
            and previous["csi_pairs"] != canonical_pairs
            and any(
                "csi" in block["survey"] and ratings is None
                for block, ratings in zip(previous["blocks"], responses, strict=True)
            )
        ):
            raise ValueError(
                "Changed CSI factor choices require responses for every previously scored block."
            )
        state["csi_pairs"] = canonical_pairs
        self._save(state, previous)

    def consent(self, periods, *, expected_revision=None):
        previous, revision = self._state_and_revision()
        self._stage(previous, "complete")
        if expected_revision is not None and expected_revision != revision:
            raise ValueError("Sharing choices changed. Review the current choices before saving.")
        selected = sorted({_integer(period, "a period", 1, 2) for period in periods})
        if any(previous["blocks"][period - 1]["final"] is None for period in selected):
            raise ValueError("Consent requires a selected final image for each approved period.")
        self._save({**previous, "approved": selected}, previous)

    @contextmanager
    def approved_images(self, *, private=False):
        """Hold consent and source permissions stable while publishing or joining ratings."""
        state, journal_revision = self._state_and_revision()
        self._stage(state, "complete")
        images = []
        for period in state["approved"]:
            block = state["blocks"][period - 1]
            attempt = block["attempts"][block["final"]]
            images.append(
                {
                    "artifact": attempt["artifact"],
                    "brief": state["briefs"][block["brief"]],
                    "png": base64.b64decode(attempt["png"], validate=True),
                }
            )
            if private:
                images[-1].update(
                    {
                        "allocation_index": state["index"],
                        "brief_index": block["brief"],
                        "period": period,
                        "condition": block["condition"],
                        "attempts_used": len(block["attempts"]),
                        **block["survey"],
                    }
                )
        with self.source.guard_revision(state["source_revision"]):
            with self.journal.guard_revision(journal_revision):
                yield images


def _copy_state(value):
    # Bytes are stored as immutable base64 strings. Copy the editable containers only.
    return {
        **value,
        "blocks": [
            {**block, "attempts": [dict(attempt) for attempt in block["attempts"]]}
            for block in value["blocks"]
        ],
    }
