"""Render one study attempt from a fixed retrieval cue and an authored prompt."""

from math import isclose

from PIL import Image

from .history import is_preference_event
from .images import generated_png_bytes
from .preferences import instant
from .vault import VaultError
from .visual_memory import encode_visual, render_visual
from .workflow import Twin


def _creation_twin(source_vault, semantic_model, expected_revision):
    revision, rows = source_vault.records_with_revision()
    if revision != expected_revision:
        raise VaultError("The source vault changed. Reload its current evidence and try again.")
    creation_rows = (
        row
        for row in rows
        if (
            row.get("purpose") == "create"
            if is_preference_event(row)
            else "create" in row.get("uses", ())
        )
    )
    return Twin(creation_rows, semantic_model=semantic_model, _revision=revision)


def _retrieve(twin, cue, *, context, limit, neural, feedback, evaluated_at):
    return twin.assist(
        cue,
        context,
        limit=limit,
        visual=not neural,
        require_guide=neural,
        owner_feedback=feedback,
        _evaluated_at=evaluated_at,
    )


def authoring_readiness(
    source_vault, cues, *, context, limit, neural, semantic_model, expected_revision
):
    """Check both conditions for each cue and report evidence differences without IDs."""
    twin = _creation_twin(source_vault, semantic_model, expected_revision)
    evaluated_at = instant()
    briefs = []
    for number, cue in enumerate(cues, 1):
        options = dict(context=context, limit=limit, neural=neural, evaluated_at=evaluated_at)
        baseline = _retrieve(twin, cue, feedback=False, **options)
        feedback = _retrieve(twin, cue, feedback=True, **options)
        baseline_ids, feedback_ids = baseline["evidence_ids"], feedback["evidence_ids"]
        if not baseline_ids or not feedback_ids:
            raise ValueError(
                f"Brief {number} needs eligible creation evidence and a visual guide in both conditions."
            )
        before, after = baseline["weights"], feedback["weights"]
        briefs.append(
            {
                "brief_number": number,
                "baseline_sources": len(baseline_ids),
                "feedback_sources": len(feedback_ids),
                "evidence_order_changed": baseline_ids != feedback_ids,
                "weights_changed": before.keys() != after.keys()
                or any(
                    not isclose(weight, after[uid], rel_tol=1e-9, abs_tol=1e-12)
                    for uid, weight in before.items()
                ),
            }
        )
    return {
        "renderer": "neural" if neural else "procedural",
        "retrieval": "hybrid" if semantic_model is not None else "lexical",
        "briefs": briefs,
    }


def warm_authoring(renderer, size):
    """Warm a local renderer with one synthetic guide before a timed block."""
    with Image.new("RGB", (32, 32), "#8598a7") as guide:
        guide.paste("#4f5e6b", (16, 0, 32, 32))
        descriptor = encode_visual(guide)
    quote = {
        "id": "warm-up-guide",
        "description": "Two muted blue-gray bands.",
        "reaction": "unspecified",
    }
    record = {**quote, "uses": ["create"], "features": {"visual_memory": descriptor}}
    brief = {
        "query": "Draw a simple geometric composition.",
        "purpose": "create",
        "evidence_ids": [quote["id"]],
        "evidence": [quote],
    }
    image, _ = renderer.generate(brief, [record], weights={quote["id"]: 1.0}, seed=0, size=size)
    image.close()


def render_attempt(
    source_vault,
    source_revision,
    *,
    retrieval_cue,
    authored_prompt,
    context,
    condition,
    seed,
    size,
    limit,
    renderer=None,
    semantic_model=None,
):
    """Return a sanitized PNG and private trace without writing either.

    The procedural renderer supports rehearsal with the same retrieval behavior.
    A publisher must hold its own revision guard while saving the result.
    """
    if not isinstance(retrieval_cue, str) or not retrieval_cue.strip():
        raise ValueError("Enter a retrieval cue for the study brief.")
    if not isinstance(authored_prompt, str) or not authored_prompt.strip():
        raise ValueError("Enter an authored prompt for this attempt.")
    if condition not in ("feedback", "baseline"):
        raise ValueError("Choose the feedback or baseline condition.")

    twin = _creation_twin(source_vault, semantic_model, source_revision)
    revision = twin.revision
    evaluated_at = instant()
    brief = _retrieve(
        twin,
        retrieval_cue,
        context=context,
        limit=limit,
        neural=renderer is not None,
        feedback=condition == "feedback",
        evaluated_at=evaluated_at,
    )
    ids = brief["evidence_ids"]
    if not ids:
        raise ValueError("The study brief needs eligible creation evidence and a visual guide.")
    records = [twin.records[uid] for uid in ids]
    controls = {"weights": brief["weights"], "seed": seed, "size": size}
    if renderer is None:
        image, generation = render_visual(records, ids, **controls)
    else:
        generation_brief = {
            **{key: brief[key] for key in ("purpose", "evidence_ids", "evidence")},
            "query": authored_prompt,
        }
        image, generation = renderer.generate(generation_brief, records, **controls)
    try:
        if image.size != (size, size):
            raise ValueError("The renderer returned an unexpected image size.")
        png = generated_png_bytes(image)
    finally:
        image.close()

    trace = {
        "source_revision": revision,
        "retrieval_cue": retrieval_cue,
        "authored_prompt": authored_prompt,
        "context": brief["context"],
        "condition": condition,
        "evaluated_at": evaluated_at.isoformat(),
        "seed": seed,
        "size": size,
        "limit": limit,
        "retrieval": "hybrid MiniLM and TF-IDF" if semantic_model is not None else "TF-IDF",
        "evidence_ids": ids,
        "source_refs": brief["source_refs"],
        "weights": brief["weights"],
        "ranking": brief["ranking"],
        "generation": generation,
    }
    if "preference_reset" in brief:
        trace["preference_reset"] = brief["preference_reset"]
    with source_vault.guard_revision(revision):
        return png, trace
