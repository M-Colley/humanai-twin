"""Prospective memory from examples that the owner can correct or withdraw."""

from datetime import UTC, datetime
from uuid import UUID

from .history import _instant, is_preference_event
from .preferences import digest, source_ref
from .sensory_cue import SensoryCue, _descriptors

_MODES = {"image": ("image",), "audio": ("audio",), "paired": ("image", "audio")}
_MARGIN = 0.05


def _now():
    return datetime.now(UTC)


def _when(now):
    when = _now() if now is None else now
    if not isinstance(when, datetime) or when.utcoffset() is None:
        raise ValueError("Supply a time with a UTC offset.")
    return when.astimezone(UTC)


def _expiry(value):
    if value is None:
        return None
    try:
        return _instant(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Use an ISO expiry time with a UTC offset.") from None


def _ids(values):
    if not isinstance(values, (tuple, list)) or len(values) > 32:
        raise ValueError("Choose a list of up to 32 observation IDs for each role.")
    try:
        return [str(UUID(value)) for value in values]
    except (ValueError, AttributeError, TypeError):
        raise ValueError("Choose valid observation IDs.") from None


def _settings(text, mode, targets, avoid, expires_at):
    if not isinstance(text, str) or not text.isprintable() or not 1 <= len(text.strip()) <= 500:
        raise ValueError("Enter a single line of 1 to 500 printable characters.")
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError("Choose image, audio or paired matching.")
    targets, avoid = _ids(targets), _ids(avoid)
    if not targets or len(set(targets + avoid)) != len(targets) + len(avoid):
        raise ValueError("Choose at least one target. Use each source only once.")
    expiry = _expiry(expires_at)
    return {
        "text": text.strip(),
        "mode": mode,
        "targets": targets,
        "avoid": avoid,
        "expires_at": expiry.isoformat() if expiry else None,
    }


def _cue(row, mode):
    uses = row.get("uses")
    if is_preference_event(row) or not isinstance(uses, list) or "recall" not in uses:
        raise ValueError("Each selected observation needs recall permission.")
    features = _descriptors(row)
    if not all(ch in features for ch in _MODES[mode]):
        raise ValueError("Every example needs a saved sensory summary for each required channel.")
    return SensoryCue(**{ch: features[ch] for ch in _MODES[mode]})


def _task(vault, identifier):
    row = vault.get(identifier)
    if not is_preference_event(row) or row.get("event") != "intention":
        raise ValueError("Choose a saved reminder.")
    return row


def _review(vault, *, text, mode, targets, avoid=(), expires_at=None, replace_id=None):
    settings = _settings(text, mode, targets, avoid, expires_at)
    deadline = _expiry(expires_at)
    if deadline is not None and deadline <= _now():
        raise ValueError("Set a future expiry or leave it empty.")
    revision = vault.revision()
    original = _task(vault, replace_id) if replace_id is not None else None
    rows = []
    cues = []
    for key in settings["targets"] + settings["avoid"]:
        row = vault.get(key)
        cues.append((key, _cue(row, mode)))
        rows.append(row)
    if revision != vault.revision():
        raise ValueError("The vault changed. Review the examples again.")
    review = {"status": "preview", "revision": revision, **settings}
    n = len(settings["targets"])
    review["suppressed_targets"] = [
        key for key, cue in cues[:n] if _match(cue, cues[:n], cues[n:]) is None
    ]
    if original:
        review["replace_id"] = original["id"]
    review["preview_id"] = digest({"protocol": "intention-v1", **review})
    return review, rows, original


def plan(vault, **settings):
    """Review a proposed reminder without writing a record."""
    return _review(vault, **settings)[0]


def save(vault, *, confirm, **settings):
    """Bind a single confirmed task to its current positive and negative examples."""
    preview, rows, original = _review(vault, **settings)
    if preview["preview_id"] != confirm:
        raise ValueError("Preview this reminder again and confirm its exact ID.")
    # Use the vault's linked feedback format. Older clients exclude these rows
    # from ordinary recall and invalidate them when a source changes.
    record = {
        "schema_version": 1,
        "kind": "comparison",
        "modality": "comparison",
        "event": "intention",
        "context": "personal reminder",
        "purpose": "remind",
        "uses": [],
        "occurred_at": _now().isoformat(),
        "text": preview["text"],
        "mode": preview["mode"],
        "expires_at": preview["expires_at"],
        "references": [source_ref(row) for row in rows],
        "target_count": len(preview["targets"]),
    }
    if original:
        vault.replace(
            original["id"], record, expected=original, expected_revision=preview["revision"]
        )
        return original["id"]
    return vault.add_checked(record, expected=rows, expected_revision=preview["revision"])


def _load(vault):
    revision, events, evidence = vault._linked_events("intention")
    rules = []
    cache = {}
    for row in events:
        refs = row["references"]
        n = row.get("target_count")
        if (
            type(n) is not int
            or not 1 <= n <= len(refs)
            or type(row.get("schema_version")) is not int
            or row["schema_version"] != 1
            or row.get("uses") != []
            or row.get("purpose") != "remind"
            or row.get("modality") != "comparison"
        ):
            raise ValueError("Invalid reminder metadata. Inspect this vault.")
        keys = [ref["id"] for ref in refs]
        item = _settings(
            row.get("text"), row.get("mode"), keys[:n], keys[n:], row.get("expires_at")
        )
        examples = []
        for ref in refs:
            key = ref["id"]
            src = evidence.get(key)
            if src is None or ref != source_ref(src):
                raise ValueError("The saved reminder refers to a different source.")
            pair = (key, item["mode"])
            if pair not in cache:
                cache[pair] = _cue(src, item["mode"])
            examples.append((key, cache[pair]))
        rules.append((dict(item, id=row["id"]), examples[:n], examples[n:]))
    rules.sort(key=lambda rule: rule[0]["id"])
    return revision, rules


def _active(item, now):
    end = _expiry(item["expires_at"])
    return end is None or now < end


def inventory(vault, *, now=None):
    """Return only the owner's saved tasks, including any that have expired."""
    revision, rules = _load(vault)
    at = _when(now)
    return {
        "revision": revision,
        "reminders": [
            {**item, "status": "active" if _active(item, at) else "expired"}
            for item, _, _ in rules
        ],
    }


def finish(vault, identifier, *, revision):
    """Remove the reviewed task while retaining its sources."""
    if not isinstance(revision, str) or not revision:
        raise ValueError("Review the current reminder list before removing a task.")
    _task(vault, identifier)
    return vault.forget(identifier, expected_revision=revision)


def _best(cue, examples):
    return max(
        (
            (score, key)
            for key, example in examples
            if (score := cue.agreement(example)) is not None
        ),
        default=(None, None),
    )


def _competes(score, near):
    return near is not None and score <= near + _MARGIN


def _match(cue, targets, avoid):
    score, key = _best(cue, targets)
    if score is None:
        return None
    near, _ = _best(cue, avoid)
    if _competes(score, near):
        return None
    return score, key, near


def explain(vault, identifier, cue, *, now=None):
    """Rehearse one selected reminder, including suppressed and missing evidence."""
    if not isinstance(cue, SensoryCue):
        raise ValueError("Supply a visual or acoustic cue.")
    revision, rules = _load(vault)
    for item, targets, avoid in rules:
        if item["id"] != identifier:
            continue
        score, best = _best(cue, targets)
        near, exception = _best(cue, avoid)
        sources = [
            {
                "id": key,
                "role": role,
                "channels": cue.requirements(example),
                "score": cue.agreement(example),
            }
            for role, examples in (("target", targets), ("exception", avoid))
            for key, example in examples
        ]
        if vault.revision() != revision:
            raise ValueError("The vault changed. Rehearse again.")
        if not _active(item, _when(now)):
            reason = "expired"
        elif set(_MODES[item["mode"]]) - set(cue.modalities):
            reason = "missing_channel"
        elif score is None:
            reason = "below_threshold"
        elif _competes(score, near):
            reason = "competing_example"
        else:
            reason = "matched"
        return {
            "id": identifier,
            "revision": revision,
            "mode": item["mode"],
            "would_alert": reason == "matched",
            "reason": reason,
            "best_target": best,
            "best_exception": exception,
            "required_margin": _MARGIN,
            "sources": sources,
        }
    raise ValueError("Choose a saved reminder.")


class Watcher:
    """Fit once per private session. Discard on any change to the owner's vault."""

    def __init__(self, vault):
        self._vault = vault
        self.revision, self._rules = _load(vault)

    def check_draft(self, draft, *, now=None):
        """Inspect available summaries in memory. Missing evidence cannot trigger a task."""
        descriptors = _descriptors(draft)
        cue = SensoryCue(**descriptors) if descriptors else None
        return self._match(cue, now)

    def check(self, cue, *, now=None):
        if not isinstance(cue, SensoryCue):
            raise ValueError("Supply a visual or acoustic cue.")
        return self._match(cue, now)

    def _match(self, cue, now):
        matches = []
        if cue is not None:
            for item, targets, avoid in self._rules:
                match = _match(cue, targets, avoid)
                if match is None:
                    continue
                score, key, near = match
                matches.append(
                    {
                        "id": item["id"],
                        "text": item["text"],
                        "mode": item["mode"],
                        "expires_at": item["expires_at"],
                        "source_id": key,
                        "score": score,
                        "counterexample_score": near,
                    }
                )
        if self._vault.revision() != self.revision:
            self._rules.clear()
            raise ValueError("The vault changed. Restart reminder checks.")
        at = _when(now)
        return {"revision": self.revision, "matches": [m for m in matches if _active(m, at)]}


def check(vault, cue, *, now=None):
    """Check once without storing the cue or the fact that a match occurred."""
    return Watcher(vault).check(cue, now=now)
