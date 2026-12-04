"""Event-time slices for retrieval and prospective research comparisons."""

from datetime import UTC, datetime


def _instant(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Include a UTC offset for timeline boundaries and event timestamps.")
    return stamp.astimezone(UTC)


def select_history(records, *, since=None, before=None, modality=None):
    """Select a half-open interval on the observation clock before any model fitting."""
    start = _instant(since) if since else None
    stop = _instant(before) if before else None
    if start and stop and start >= stop:
        raise ValueError("The start of the interval must precede the end.")
    selected = []
    for row in records:
        if modality and row["modality"] != modality:
            continue
        if start or stop:
            when = _instant(row["occurred_at"])
            if (start and when < start) or (stop and when >= stop):
                continue
        selected.append(row)
    return selected


def timeline(records):
    """Return recall-permitted observations ordered by event time."""
    return sorted(
        (r for r in records if "recall" in r.get("uses", ())),
        key=lambda r: (_instant(r["occurred_at"]), r["id"]),
    )
