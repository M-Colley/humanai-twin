"""Render one study attempt from a fixed retrieval cue and an authored prompt."""

from PIL import Image

from .history import is_preference_event
from .images import generated_png_bytes
from .preferences import instant
from .vault import VaultError
from .visual_memory import encode_visual, render_visual
from .workflow import Twin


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

    revision, rows = source_vault.records_with_revision()
    if revision != source_revision:
        raise VaultError(
            "The source vault changed. Reload its current evidence before rendering."
        )
    evaluated_at = instant()
    creation_rows = (
        row
        for row in rows
        if (
            row.get("purpose") == "create"
            if is_preference_event(row)
            else "create" in row.get("uses", ())
        )
    )
    twin = Twin(creation_rows, semantic_model=semantic_model, _revision=revision)
    brief = twin.assist(
        retrieval_cue,
        context,
        limit=limit,
        visual=renderer is None,
        require_guide=renderer is not None,
        owner_feedback=condition == "feedback",
        _evaluated_at=evaluated_at,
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
