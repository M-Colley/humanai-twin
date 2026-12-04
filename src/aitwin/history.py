"""Event-time slices for retrieval and prospective research comparisons."""

from datetime import UTC, datetime


def _instant(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Include a UTC offset for timeline boundaries and event timestamps.")
    return stamp.astimezone(UTC)


def _end(row, start):
    episode = row.get("features", {}).get("episode")
    if isinstance(episode, dict) and isinstance(episode.get("last_sample_at"), str):
        try:
            return max(start, _instant(episode["last_sample_at"]))
        except ValueError:
            pass
    return start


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
            last = _end(row, when)
            if (start and when < start) or (stop and last >= stop):
                continue
        selected.append(row)
    return selected


def timeline(records):
    """Return recall-permitted observations ordered by event time."""
    return sorted(
        (r for r in records if "recall" in r.get("uses", ())),
        key=lambda r: (_instant(r["occurred_at"]), r["id"]),
    )


def neighbors(records, anchor_ids, seconds):
    """Find the nearest recall-permitted observations on each side of an event interval."""
    if type(seconds) is not int or not 1 <= seconds <= 86400:
        raise ValueError("Choose a temporal window of 1 to 86400 seconds.")
    intervals = {}
    for row in records:
        if "recall" not in row.get("uses", ()):
            continue
        start = _instant(row["occurred_at"])
        end = _end(row, start)
        intervals[row["id"]] = (start, end, row)
    results = []
    for anchor in anchor_ids:
        start, end, _ = intervals[anchor]
        closest = {"before": [], "after": []}
        for uid, (left, right, row) in intervals.items():
            if uid == anchor:
                continue
            if right < start:
                direction, gap = "before", (start - right).total_seconds()
            elif left > end:
                direction, gap = "after", (left - end).total_seconds()
            else:
                continue
            group = closest[direction]
            if gap > seconds or (group and gap > group[0]["gap_seconds"]):
                continue
            if group and gap < group[0]["gap_seconds"]:
                group.clear()
            group.append(
                {
                    "id": uid,
                    "occurred_at": row["occurred_at"],
                    "gap_seconds": gap,
                    "description": row["description"],
                }
            )
        results.append({"anchor_id": anchor, **closest})
    return results
