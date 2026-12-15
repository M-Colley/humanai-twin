"""Fit retractable, context-specific preferences from comparisons of two experiences."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cache
from heapq import heappop, heappush
from itertools import chain, combinations, islice

import numpy as np
from scipy import sparse
from scipy.special import expit

from .history import _stored_instant, is_preference_event, is_preference_reset

HALF_LIFE_DAYS = 30.0
_BATCH_SIZE = 64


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


@cache
def _text_encoder():
    from sklearn.feature_extraction.text import HashingVectorizer

    return HashingVectorizer(
        n_features=512,
        alternate_sign=False,
        ngram_range=(1, 2),
        stop_words="english",
        dtype=np.float64,
    )


def _vectors(rows):
    from sklearn.preprocessing import normalize

    from . import audio_memory, visual_memory

    text = (
        _text_encoder()
        .transform([r["description"] + " " + " ".join(r.get("tags", ())) for r in rows])
        .toarray()
    )
    visual = np.zeros((len(rows), visual_memory.VECTOR_SIZE))
    acoustic = np.zeros((len(rows), audio_memory.VECTOR_SIZE))
    for i, r in enumerate(rows):
        appearance, _ = visual_memory.appearance_from(r)
        if appearance is not None:
            visual[i] = visual_memory.visual_vector(appearance)
        sound = audio_memory.descriptor_from(r)
        if sound is not None:
            acoustic[i] = audio_memory.audio_vector(sound)
    # The sound block has the same scale as one block of a paired text and image record.
    # Appending it preserves the input scaling of the text and image blocks.
    return np.column_stack((normalize(np.column_stack((text, visual))), acoustic / np.sqrt(2)))


def source_ref(record):
    return {"id": record["id"], "digest": digest(record)}


def permits_choice(row, purpose):
    """Use the same current grants for a lesson, a review and a fit."""
    grants = row.get("uses", ())
    return (
        not is_preference_event(row)
        and isinstance(grants, (list, tuple))
        and purpose in grants
        and not (purpose == "create" and row.get("reaction") == "negative")
    )


def comparison(vault, offer, winner):
    """Save a displayed choice only if both source experiences are still eligible and unchanged."""
    purpose = offer["purpose"]
    if offer.get("before") is not None or offer.get("known_before") is not None:
        raise ValueError("Use a current activity when recording feedback.")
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
        if not permits_choice(row, purpose) or source_ref(row) != ref:
            raise ValueError("The source or its permissions changed. Compare again.")
    now = datetime.now(UTC)
    if offer.get("latest_feedback_at") and instant(offer["latest_feedback_at"]) > now:
        raise ValueError(CLOCK_WARNING)
    record = {
        "schema_version": 1,
        "kind": "comparison",
        "modality": "comparison",
        "occurred_at": now.isoformat(),
        "purpose": purpose,
        "context": context_name(offer["context"]),
        "references": refs,
        "winner": winner,
        "uses": [],
    }
    return vault.add_checked(record, expected=originals, expected_revision=offer.get("revision"))


CLOCK_WARNING = "A saved choice or reset is ahead of the clock. Check the time and review again."


def latest_feedback_at(records, context, purpose):
    """Include future timestamps so a clock regression cannot silently reorder feedback."""
    return max(
        (
            when
            for row in records
            if is_preference_event(row)
            and row.get("context") == context
            and row.get("purpose") == purpose
            and ("event" not in row or is_preference_reset(row))
            and (when := _stored_instant(row.get("occurred_at"))) is not None
        ),
        default=None,
    )


def future_feedback(records, context, purpose, at):
    latest = latest_feedback_at(records, context, purpose)
    return latest is not None and latest > at


def reset_preferences(vault, context, purpose, *, expected_revision):
    """Save an activity's preference boundary at the reviewed vault revision."""
    return _save_reset(vault, context, purpose, expected_revision=expected_revision)


def _save_reset(vault, context, purpose, *, expected_revision, retain_from=None):
    if not isinstance(expected_revision, str) or not expected_revision.strip():
        raise ValueError("Review the current vault revision before resetting preferences.")
    if purpose not in ("recall", "create"):
        raise ValueError("Choose recall or create when resetting preferences.")
    record = {
        "schema_version": 1,
        "kind": "comparison",
        "modality": "comparison",
        "event": "preference_reset",
        "occurred_at": datetime.now(UTC).isoformat(),
        "purpose": purpose,
        "context": context_name(context),
        "uses": [],
    }
    at = instant(record["occurred_at"])
    if future_feedback(vault.records(), record["context"], purpose, at):
        raise ValueError(CLOCK_WARNING)
    if retain_from is not None:
        if instant(retain_from) > at:
            raise ValueError(CLOCK_WARNING)
        record["retain_from"] = retain_from
    return vault.add_checked(record, expected=[], expected_revision=expected_revision)


def activity_feedback(records, context, purpose, *, at, before=None):
    """Select comparisons after the latest applicable reset and report its provenance.

    The input sequence follows vault insertion order, which breaks equal-time ties.
    Comparison sources and grants are checked separately when fitting.
    """
    context = context_name(context)
    if purpose not in ("recall", "create"):
        raise ValueError("Choose recall or create for activity feedback.")
    choices = []
    latest = active = boundary = None
    for position, row in enumerate(records):
        if row.get("context") != context or row.get("purpose") != purpose:
            continue
        if not is_preference_event(row):
            continue
        timestamp = row.get("occurred_at")
        if not isinstance(timestamp, str):
            continue
        try:
            recorded = instant(timestamp)
        except (OverflowError, ValueError):
            continue
        if recorded > at or (before is not None and recorded >= before):
            continue
        order = recorded, position
        if "event" not in row:
            choices.append((order, row))
        elif (
            is_preference_reset(row)
            and type(row.get("schema_version")) is int
            and row["schema_version"] == 1
            and row.get("modality") == "comparison"
            and row.get("uses") == []
            and "references" not in row
            and "winner" not in row
            and isinstance(row.get("id"), str)
            and row["id"].strip()
            and (latest is None or order > latest)
        ):
            latest = boundary = order
            active = {"id": row["id"], "occurred_at": timestamp}
            # A review starts at a timestamp already observed when the reset was recorded.
            # An invalid boundary leaves a full reset in force.
            start = row.get("retain_from")
            if isinstance(start, str):
                try:
                    retained = instant(start)
                except (OverflowError, ValueError):
                    continue
                if retained <= recorded:
                    boundary = (retained, -1)
                    active["retain_from"] = start
    return [row for order, row in choices if boundary is None or order > boundary], active


def _valid_choices(choices, sources, context, purpose, at):
    valid = []
    fingerprints = {}
    for d in choices:
        if d.get("purpose") != purpose or d.get("context") != context:
            continue
        try:
            age = (at - instant(d["occurred_at"])).total_seconds() / 86400
        except (TypeError, ValueError, KeyError):
            continue
        if age < 0:
            continue
        refs = d.get("references")
        if (
            not isinstance(refs, list)
            or len(refs) != 2
            or not all(
                isinstance(ref, dict)
                and isinstance(ref.get("id"), str)
                and isinstance(ref.get("digest"), str)
                for ref in refs
            )
        ):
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
            if d.get("winner") not in ids or ids[0] == ids[1]:
                continue
            loser = ids[1] if ids[0] == d["winner"] else ids[0]
            weight = 2 ** (-age / HALF_LIFE_DAYS)
            if weight:
                valid.append((d["id"], d["winner"], loser, weight))
    return valid


@dataclass
class _ChoiceFit:
    coefficients: np.ndarray
    differences: sparse.csr_matrix
    pair_index: np.ndarray
    influence: np.ndarray

    def effects(self, vector):
        return (self.differences @ vector)[self.pair_index] * self.influence


def _fit(valid, sources):
    from sklearn.linear_model import LogisticRegression

    ids = list(dict.fromkeys(uid for _, winner, loser, _ in valid for uid in (winner, loser)))
    positions = {uid: i for i, uid in enumerate(ids)}
    blocks = []
    for offset in range(0, len(ids), _BATCH_SIZE):
        group = [sources[uid] for uid in ids[offset : offset + _BATCH_SIZE]]
        blocks.append(sparse.csr_matrix(_vectors(group)))
    vectors = sparse.vstack(blocks, format="csr")
    # Repeated choices of the same ordered pair have an identical logistic-loss term.
    # Pool the fit weight while retaining each original decision for its individual attribution.
    pairs = list(dict.fromkeys((winner, loser) for _, winner, loser, _ in valid))
    pair_positions = {pair: i for i, pair in enumerate(pairs)}
    pair_index = np.array([pair_positions[winner, loser] for _, winner, loser, _ in valid])
    winners = [positions[winner] for winner, _ in pairs]
    losers = [positions[loser] for _, loser in pairs]
    delta = vectors[winners] - vectors[losers]
    weights = np.array([item[3] for item in valid])
    pair_weights = np.bincount(pair_index, weights=weights, minlength=len(pairs))
    # Mirrored examples fit a paired logistic choice model with zero intercept.
    learner = LogisticRegression(C=4, fit_intercept=False, tol=1e-9, max_iter=250)
    learner.fit(
        sparse.vstack((delta, -delta), format="csr"),
        np.repeat([1, 0], len(pairs)),
        sample_weight=np.tile(pair_weights / 2, 2),
    )
    coefficients = learner.coef_[0]
    contributions = 4 * weights * expit(-(delta @ coefficients))[pair_index]
    return _ChoiceFit(coefficients, delta, pair_index, contributions)


def predict_choices(earlier, pairs, sources):
    """Score every held-out pair with the same earlier model."""
    fit = _fit(earlier, sources)
    winners = _vectors([sources[winner] for winner, _ in pairs])
    others = _vectors([sources[other] for _, other in pairs])
    return expit((winners - others) @ fit.coefficients)


def _alternatives(hits, vectors, valid):
    # Ask about plausible, different candidates whose order is still uncertain.
    asked = {}
    for _, winner, loser, weight in valid:
        pair = frozenset([winner, loser])
        asked[pair] = asked.get(pair, 0) + weight
    best, alternatives = -1, []
    for a, b in combinations(hits[:8], 2):
        distance = np.linalg.norm(vectors[a["id"]] - vectors[b["id"]])
        if distance < 1e-9:
            continue
        p = expit(a["choice_utility"] - b["choice_utility"])
        value = distance * min(a["base_score"], b["base_score"]) * 4 * p * (1 - p)
        value /= 1 + asked.get(frozenset([a["id"], b["id"]]), 0)
        if value > best:
            best, alternatives = value, [a, b]
    return alternatives


def _order(hit):
    return -hit["score"], hit["id"]


def _scored_batches(batch, candidates, sources, fitted):
    while batch:
        if fitted is None:
            utilities = np.zeros(len(batch))
        else:
            x = _vectors([sources[hit["id"]] for hit in batch])
            utilities = x @ fitted.coefficients
        yield [
            {
                **hit,
                "base_score": hit["score"],
                "score": float(hit["score"] * (1 + 0.75 * np.tanh(utility))),
                "choice_utility": float(utility),
                "feedback": [],
            }
            for hit, utility in zip(batch, utilities, strict=True)
        ]
        batch = list(islice(candidates, _BATCH_SIZE))


def _learned_order(batches, sources):
    pending = []
    for batch in chain(batches, ([],)):
        for row in batch:
            # Tied base scores can require the whole corpus. Keep the scores and normalized
            # palette, then recover authored fields from the current permitted sources.
            heappush(
                pending,
                (
                    -row["score"],
                    row["id"],
                    row["base_score"],
                    row["choice_utility"],
                    row.get("palette") or (),
                ),
            )
        # A later result can reach at most 1.75 times the last base score.
        # Hold ties until their ID order is known; the final empty batch drains the heap.
        bound = 1.75 * batch[-1]["base_score"] if batch else -np.inf
        while pending and -pending[0][0] > bound:
            neg_score, uid, base_score, utility, palette = heappop(pending)
            source = sources[uid]
            yield {
                "id": uid,
                "score": -neg_score,
                "base_score": base_score,
                "choice_utility": utility,
                "feedback": [],
                "description": source["description"],
                "reaction": source.get("reaction", "unspecified"),
                "tags": list(source.get("tags", [])),
                "modality": source.get("modality"),
                "occurred_at": source.get("occurred_at"),
                "palette": list(palette),
            }


def rank(
    candidates,
    sources,
    choices,
    *,
    context,
    purpose,
    at,
    limit,
    guide_ids=None,
    select_representatives=None,
):
    """Rank eligible hits. An optional recall selector receives final score order and capacity."""
    if select_representatives is not None and (purpose != "recall" or guide_ids is not None):
        raise ValueError("Representative selection requires recall without a generation guide.")
    candidates = iter(candidates)
    capacity = max(limit, 8)
    batch = list(islice(candidates, _BATCH_SIZE))
    if not batch:
        if select_representatives is not None:
            select_representatives((), capacity)
        return [], []
    valid = _valid_choices(choices, sources, context_name(context), purpose, at)
    fitted = _fit(valid, sources) if valid else None
    batches = _scored_batches(batch, candidates, sources, fitted)
    top, guide = [], None
    if select_representatives is not None:
        ordered = (
            chain.from_iterable(batches) if fitted is None else _learned_order(batches, sources)
        )
        top = select_representatives(ordered, capacity)
        if not top:
            return [], []
    else:
        for scored in batches:
            if guide_ids is not None:
                for row in scored:
                    if row["id"] in guide_ids and (guide is None or _order(row) < _order(guide)):
                        guide = row
            top = sorted([*top, *scored], key=_order)[:capacity]
            if len(top) == capacity and (guide_ids is None or guide is not None):
                if fitted is None:
                    break
                cutoff = min(top[-1]["score"], guide["score"]) if guide else top[-1]["score"]
                if 1.75 * scored[-1]["base_score"] < cutoff:
                    break

    selected = top[:limit]
    if guide_ids is not None and not any(r["id"] in guide_ids for r in selected):
        if guide is None:
            return [], []
        selected = [*selected[: limit - 1], guide]
    # Reconstruct only the output and comparison vectors for evidence attribution and pair selection.
    ids = dict.fromkeys(r["id"] for r in [*selected, *top[:8]])
    vectors = dict(zip(ids, _vectors([sources[uid] for uid in ids]), strict=True))
    if fitted is not None:
        for row in selected:
            effects = fitted.effects(vectors[row["id"]])
            row["feedback"] = [
                {"comparison_id": valid[j][0], "effect": float(effects[j])}
                for j in np.argsort(-np.abs(effects))[:3]
                if abs(effects[j]) > 1e-8
            ]
    return selected, _alternatives(top, vectors, valid)
