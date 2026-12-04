"""Fit retractable, context-specific preferences from comparisons of two experiences."""

import hashlib
import json
from datetime import UTC, datetime
from itertools import combinations

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

_TEXT = HashingVectorizer(
    n_features=512,
    alternate_sign=False,
    ngram_range=(1, 2),
    stop_words="english",
    dtype=np.float64,
)
HALF_LIFE_DAYS = 30.0


def instant(value=None):
    dt = datetime.now(UTC) if value is None else datetime.fromisoformat(value)
    if dt.utcoffset() is None:
        raise ValueError("Include a UTC offset in the time.")
    return dt.astimezone(UTC)


def context_name(context):
    if not isinstance(context, str) or not 1 <= len(context.strip()) <= 200:
        raise ValueError("Name the activity using 1 to 200 characters.")
    return " ".join(context.split()).casefold()


def digest(record):
    raw = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _vectors(rows):
    from .visual_memory import descriptor_from, visual_vector

    text = _TEXT.transform(
        [r["description"] + " " + " ".join(r.get("tags", ())) for r in rows]
    ).toarray()
    appearances = {}
    for i, r in enumerate(rows):
        descriptor = descriptor_from(r)
        if descriptor is not None:
            appearances[i] = visual_vector(descriptor)
    if not appearances:
        return text
    visual = np.zeros((len(rows), len(next(iter(appearances.values())))))
    for i, v in appearances.items():
        visual[i] = v
    return normalize(np.column_stack([text, normalize(visual)]))


def source_ref(record):
    return {"id": record["id"], "digest": digest(record)}


def comparison(vault, offer, winner):
    """Save a displayed choice only if both source experiences are still eligible and unchanged."""
    purpose = offer["purpose"]
    if not offer.get("revision"):
        raise ValueError("Review a current vault activity with LiveTwin before saving a choice.")
    if purpose not in {"recall", "create"}:
        raise ValueError("Unknown comparison purpose.")
    refs = [a["source"] for a in offer["alternatives"]]
    if (
        len(refs) != 2
        or len({r["id"] for r in refs}) != 2
        or winner not in {r["id"] for r in refs}
    ):
        raise ValueError("Choose one of two distinct displayed experiences.")
    originals = [vault.get(ref["id"]) for ref in refs]
    for ref, row in zip(refs, originals, strict=True):
        if (
            purpose not in row.get("uses", ())
            or source_ref(row) != ref
            or row.get("kind") == "comparison"
            or (purpose == "create" and row.get("reaction") == "negative")
        ):
            raise ValueError("The source or its permissions changed. Compare again.")
    record = {
        "schema_version": 1,
        "kind": "comparison",
        "modality": "comparison",
        "occurred_at": datetime.now(UTC).isoformat(),
        "purpose": purpose,
        "context": context_name(offer["context"]),
        "references": refs,
        "winner": winner,
        "uses": [],
    }
    return vault.add_checked(record, expected=originals, expected_revision=offer.get("revision"))


def rank(candidates, sources, choices, *, context, purpose, at):
    """Rank relevant candidates and select an informative comparison within the current activity."""
    if not candidates:
        return [], []
    context = context_name(context)
    valid = []
    row_ids = dict.fromkeys(hit["id"] for hit in candidates)
    fingerprints = {}
    for d in choices:
        if d["purpose"] != purpose or d["context"] != context:
            continue
        age = (at - instant(d["occurred_at"])).total_seconds() / 86400
        if age < 0:
            continue
        refs = d["references"]
        if len(refs) != 2:
            continue
        for ref in refs:
            uid = ref["id"]
            if uid not in sources:
                break
            if uid not in fingerprints:
                fingerprints[uid] = digest(sources[uid])
            if fingerprints[uid] != ref["digest"]:
                break
        else:
            ids = [ref["id"] for ref in refs]
            if d["winner"] not in ids or ids[0] == ids[1]:
                continue
            loser = ids[1] if ids[0] == d["winner"] else ids[0]
            valid.append((d["id"], d["winner"], loser, 2 ** (-age / HALF_LIFE_DAYS)))
            row_ids.update(dict.fromkeys(ids))
    positions = {uid: i for i, uid in enumerate(row_ids)}
    x = _vectors([sources[uid] for uid in positions])
    utilities = np.zeros(len(x))
    contributions = None
    if valid:
        delta = np.array(
            [x[positions[winner]] - x[positions[loser]] for _, winner, loser, _ in valid]
        )
        weights = np.array([item[3] for item in valid])
        # Mirrored examples fit a paired logistic choice model with zero intercept.
        learner = LogisticRegression(C=4, fit_intercept=False, tol=1e-9, max_iter=250)
        learner.fit(
            np.concatenate([delta, -delta]),
            np.repeat([1, 0], len(delta)),
            sample_weight=np.tile(weights / 2, 2),
        )
        utilities = x @ learner.coef_[0]
        # At the regularized optimum the coefficient vector is the sum of these influences.
        contributions = 4 * weights * expit(-(delta @ learner.coef_[0]))
    hits = []
    for hit in candidates:
        i = positions[hit["id"]]
        u = float(utilities[i])
        influence = []
        if contributions is not None:
            effects = (delta @ x[i]) * contributions
            influence = [
                {"comparison_id": valid[j][0], "effect": float(effects[j])}
                for j in np.argsort(-np.abs(effects))[:3]
                if abs(effects[j]) > 1e-8
            ]
        hits.append(
            {
                **hit,
                "base_score": hit["score"],
                "score": hit["score"] * (1 + 0.75 * np.tanh(u)),
                "choice_utility": u,
                "feedback": influence,
            }
        )
    hits.sort(key=lambda r: (-r["score"], r["id"]))
    # Ask about plausible, different candidates whose order is still uncertain.
    asked = {}
    for _, winner, loser, weight in valid:
        pair = frozenset([winner, loser])
        asked[pair] = asked.get(pair, 0) + weight
    best, alternatives = -1, []
    for a, b in combinations(hits[:8], 2):
        distance = np.linalg.norm(x[positions[a["id"]]] - x[positions[b["id"]]])
        if distance < 1e-9:
            continue
        p = expit(a["choice_utility"] - b["choice_utility"])
        value = distance * min(a["base_score"], b["base_score"]) * 4 * p * (1 - p)
        value /= 1 + asked.get(frozenset([a["id"], b["id"]]), 0)
        if value > best:
            best, alternatives = value, [a, b]
    return hits, alternatives
