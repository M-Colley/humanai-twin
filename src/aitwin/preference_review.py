"""Help an owner inspect recent choices against a frozen, earlier fit."""

import hmac
import os

from . import audio_memory, preferences
from .visual_memory import GAZE_VISUAL_MEMORY, appearance_from, describe_visual

_WINDOW = 3
_DISAGREE = 0.35


def _source(row):
    visual, key = appearance_from(row)
    sound = audio_memory.descriptor_from(row)
    appearance = describe_visual(visual) if visual is not None else None
    if key == GAZE_VISUAL_MEMORY:
        appearance = f"Gaze-selected region. {appearance}"
    return {
        "id": row["id"],
        "description": row["description"],
        "occurred_at": row["occurred_at"],
        "tags": row.get("tags", []),
        "appearance": appearance,
        "sound": audio_memory.describe_audio(sound) if sound is not None else None,
    }


def _prediction(probability):
    if probability <= _DISAGREE:
        return "disagree"
    if probability >= 1 - _DISAGREE:
        return "agree"
    return "uncertain"


def preview(vault, context, purpose):
    """Use the retained, eligible comparisons in the current activity period in save order."""
    context = preferences.context_name(context)
    revision, rows = vault.records_with_revision()
    now = preferences.instant()
    choices, reset = preferences.activity_feedback(rows, context, purpose, at=now)
    sources = {r["id"]: r for r in rows if preferences.permits_choice(r, purpose)}
    valid = preferences._valid_choices(choices, sources, context, purpose, now)
    result = {
        "status": "preview",
        "context": context,
        "purpose": purpose,
        "revision": revision,
        "eligible": len(valid),
        "earlier": 0,
        "recent": [],
        "distinct_pairs": 0,
        "signal": "insufficient",
        "reason": None,
        "confirmation": None,
    }
    if preferences.future_feedback(rows, context, purpose, now):
        result["reason"] = preferences.CLOCK_WARNING
        return result
    if len(valid) < 2 * _WINDOW:
        return result
    index = {choice["id"]: choice for choice in choices}
    recent = valid[-_WINDOW:]
    recent_ids = [uid for uid, *_ in recent]
    earlier = [index[uid] for uid, *_ in valid[:-_WINDOW]]
    start = min(preferences.instant(index[uid]["occurred_at"]) for uid in recent_ids)
    latest = max(preferences.instant(row["occurred_at"]) for row in earlier)
    if latest > start:
        result["reason"] = "The saved times overlap. Check the clock before teaching again."
        return result
    # Freeze decay at the first recent choice. Keep all three outcomes out of the fit.
    fit_rows = preferences._valid_choices(earlier, sources, context, purpose, start)
    pairs = [(winner, other) for _, winner, other, _ in recent]
    probabilities = preferences.predict_choices(fit_rows, pairs, sources)
    result["earlier"] = len(fit_rows)
    result["distinct_pairs"] = len({frozenset(pair) for pair in pairs})
    result["recent"] = [
        {
            "id": uid,
            "occurred_at": index[uid]["occurred_at"],
            "winner": _source(sources[winner]),
            "other": _source(sources[other]),
            "probability": float(p),
            "prediction": _prediction(p),
        }
        for uid, (winner, other), p in zip(recent_ids, pairs, probabilities, strict=True)
    ]
    predictions = frozenset(row["prediction"] for row in result["recent"])
    result["signal"] = {
        frozenset(["agree"]): "consistent",
        frozenset(["disagree"]): "reversal",
        frozenset(["uncertain"]): "uncertain",
    }.get(predictions, "mixed")
    if result["signal"] != "reversal":
        return result
    if latest == start or (reset and preferences.instant(reset["occurred_at"]) >= start):
        result["reason"] = "The new period shares a timestamp with earlier history."
        return result
    result["retain_from"] = start.isoformat()
    result["confirmation"] = preferences.digest(
        {
            "protocol": "preference-review-v1",
            "vault": os.path.normcase(vault.path),
            "revision": revision,
            "context": context,
            "purpose": purpose,
            "reset": reset,
            "choices": [uid for uid, *_ in valid],
            "retain_from": result["retain_from"],
        }
    )
    return result


def impact(
    twin,
    review,
    query,
    *,
    limit=3,
    visual=False,
    require_guide=False,
    cue=None,
    repeat_within_seconds=None,
):
    """Compare two rankings at one instant. Neither result can teach or export an image."""
    if not review["confirmation"]:
        raise ValueError("Use a review with three disagreements and a clear time boundary.")
    if (
        not twin.revision
        or twin.revision != review["revision"]
        or twin.before is not None
        or twin.known_before is not None
    ):
        raise ValueError("Use the current vault snapshot for this review.")
    now = preferences.instant()
    projected = twin._project_choices({r["id"] for r in review["recent"]})

    def ranked(model):
        brief = model.assist(
            query,
            review["context"],
            purpose=review["purpose"],
            limit=limit,
            visual=visual,
            require_guide=require_guide,
            cue=cue,
            repeat_within_seconds=repeat_within_seconds,
            _evaluated_at=now,
        )
        return [
            {**_source(model.records[uid]), "weight": brief["weights"][uid]}
            for uid in brief["evidence_ids"]
        ]

    return {"current": ranked(twin), "recent": ranked(projected)}


def apply(vault, context, purpose, confirmation):
    """Apply only the reviewed boundary. A concurrent edit invalidates the transaction."""
    result = preview(vault, context, purpose)
    token = result["confirmation"]
    if (
        not token
        or not isinstance(confirmation, str)
        or not hmac.compare_digest(token.encode("ascii"), confirmation.encode("utf-8"))
    ):
        raise ValueError("The preference review changed. Review it again before confirming.")
    return preferences._save_reset(
        vault,
        result["context"],
        purpose,
        expected_revision=result["revision"],
        retain_from=result["retain_from"],
    )


def add_arguments(parser):
    parser.add_argument("--context", required=True, help="activity to review")
    parser.add_argument("--purpose", required=True, choices=("recall", "create"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--query", help="preview how the proposed choice period affects this cue")
    mode.add_argument("--confirm", metavar="TOKEN", help="start from the three reviewed choices")


def run(args, vault):
    if args.confirm is None:
        from .workflow import LiveTwin

        report = preview(vault, args.context, args.purpose)
        if args.query and report["confirmation"]:
            report["impact"] = impact(LiveTwin(vault).current(), report, args.query)
        return report
    uid = apply(vault, args.context, args.purpose, args.confirm)
    return {
        "status": "applied",
        "id": uid,
        "context": preferences.context_name(args.context),
        "purpose": args.purpose,
    }
