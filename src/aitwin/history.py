"""Event-time slices for retrieval and prospective research comparisons."""

from datetime import UTC, datetime, timedelta
from typing import NamedTuple


def is_preference_event(row):
    """Identify owner feedback records outside the captured experience history."""
    return row.get("kind") == "comparison"


def is_preference_reset(row):
    """Identify resets stored in the backward-compatible feedback record format."""
    return is_preference_event(row) and row.get("event") == "preference_reset"


def _instant(value):
    stamp = datetime.fromisoformat(value)
    if stamp.utcoffset() is None:
        raise ValueError("Include a UTC offset for timeline boundaries and event timestamps.")
    return stamp.astimezone(UTC)


def select_history(records, *, since=None, before=None, modality=None):
    """Select observations known to lie within the requested times before model fitting."""
    start = _instant(since) if since is not None else None
    stop = _instant(before) if before is not None else None
    if start and stop and start >= stop:
        raise ValueError("The start of the interval must precede the end.")
    selected = []
    for row in records:
        if is_preference_event(row) or (modality and row["modality"] != modality):
            continue
        if start or stop:
            when = _stored_instant(row.get("occurred_at"))
            error, _ = _wall_time_error(row)
            if when is None or error is None:
                continue
            if start:
                earliest, _ = _time_bounds(when, error)
                if earliest is None or earliest < start:
                    continue
            if stop:
                last, _ = _withdrawal_end(row, when)
                _, latest = _time_bounds(last, error)
                if latest is None or latest >= stop:
                    continue
        selected.append(row)
    return selected


def _stored_instant(value):
    try:
        return _instant(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _wall_time_error(row):
    features = row.get("features")
    if not isinstance(features, dict):
        return timedelta(0), None
    basis = features.get("aria_wall_time_basis")
    if basis == "first_rgb_host_receipt":
        return None, (
            "The Aria wall time uses the host receipt of the first RGB frame, "
            "with unmeasured transport and processing delay."
        )
    if basis == "owner_edited_wall_time":
        return None, "The owner edited the Aria wall time after capture."
    if basis == "calibrated_device_anchor":
        uncertainty = features.get("aria_wall_time_uncertainty_us")
        if type(uncertainty) is int and uncertainty >= 0:
            try:
                return timedelta(microseconds=uncertainty), None
            except OverflowError:
                pass
        return None, "The calibrated Aria wall time has no valid uncertainty bound."
    return timedelta(0), None


def _time_bounds(nominal, error):
    if nominal is None or error is None:
        return None, None
    if not error:
        return nominal, nominal
    try:
        earliest = nominal - error
    except OverflowError:
        earliest = None
    try:
        latest = nominal + error
    except OverflowError:
        latest = None
    return earliest, latest


def _withdrawal_end(row, start):
    features = row.get("features", {})
    if not isinstance(features, dict):
        return None, "Saved timing features are invalid."
    encoder = row.get("encoder")
    encoder = encoder if isinstance(encoder, str) else ""
    if "aria_coverage_us" in features or encoder.startswith("aria-rgb-mic+"):
        return _aria_end(features, start)
    grouped = encoder.startswith("episode-segment-")
    if not grouped and "episode" not in features:
        # Paired one-shot captures also use modality="episode". Their event clock is a point.
        return start, None
    episode = features.get("episode")
    if not isinstance(episode, dict) or not episode.get("last_sample_at"):
        return None, "The grouped observation has no saved last-sample time."
    representative = episode.get("representative_encoder")
    if isinstance(representative, str) and representative.startswith("aria-rgb-mic+"):
        return None, "The earlier Aria group has no saved end for its final microphone window."
    last = _stored_instant(episode["last_sample_at"])
    if last is None:
        return None, "The saved last-sample time is invalid or lacks a UTC offset."
    if start is not None and last < start:
        return None, "The saved last-sample time precedes the observation start."
    return last, None


def _aria_end(features, start):
    duration = features.get("aria_coverage_us")
    if "aria_coverage_us" not in features:
        rgb, end = features.get("rgb_offset_ns"), features.get("audio_last_offset_ns")
        if type(rgb) is int and type(end) is int and 0 <= rgb <= end < 2**64:
            duration = (end + 999) // 1000 - rgb // 1000
    reason = "The Aria observation has no usable saved capture end."
    if start is None or type(duration) is not int or duration < 0:
        return None, reason
    try:
        return start + timedelta(microseconds=duration), None
    except OverflowError:
        return None, reason


def withdrawal_scope(records, *, since, before, use=None):
    """Preview definite and uncertain observations overlapping [since, before) in UTC."""
    left, right = _stored_instant(since), _stored_instant(before)
    if left is None or right is None:
        raise ValueError("Supply both withdrawal interval boundaries with a UTC offset.")
    if left >= right:
        raise ValueError("The start of the withdrawal interval must precede the end.")
    if use not in (None, "recall", "create"):
        raise ValueError("Choose recall or create to withdraw one permission.")

    targets, uncertain = [], []
    for row in records:
        if is_preference_event(row):
            continue
        grants = row.get("uses", [])
        known_grants = isinstance(grants, list)
        if use is not None and known_grants and use not in grants:
            continue
        error, clock_reason = _wall_time_error(row)
        start = _stored_instant(row.get("occurred_at"))
        earliest_start, latest_start = _time_bounds(start, error)
        if earliest_start is not None and earliest_start >= right:
            continue
        last, end_reason = _withdrawal_end(row, start)
        earliest_end, latest_end = _time_bounds(last, error)
        if start is not None and latest_end is not None and latest_end < left:
            continue
        if use is not None and not known_grants:
            raise ValueError(f"Invalid saved permissions for observation {row['id']}.")
        modality = row.get("modality")
        entry = {
            "id": row["id"],
            "modality": modality if modality in ("audio", "image", "note", "episode") else None,
            "occurred_at": start.isoformat() if start is not None else None,
            "last_sample_at": last.isoformat() if last is not None else None,
            "uses": [grant for grant in ("recall", "create") if known_grants and grant in grants],
        }
        if start is None:
            entry["reason"] = "The observation start is missing, invalid or lacks a UTC offset."
        elif clock_reason is not None:
            entry["reason"] = clock_reason
        elif (
            latest_start is not None
            and latest_start < right
            and (
                (earliest_start is not None and earliest_start >= left)
                or (earliest_end is not None and earliest_end >= left)
            )
        ):
            targets.append(entry)
            continue
        else:
            entry["reason"] = (
                end_reason
                or "The calibrated Aria clock bounds cannot establish interval overlap."
            )
        uncertain.append(entry)

    def order(entry):
        return entry["occurred_at"] is None, entry["occurred_at"], entry["id"]

    return sorted(targets, key=order), sorted(uncertain, key=order)


def timeline(records):
    """Return recall-permitted observations ordered by event time."""
    return sorted(
        (r for r in records if not is_preference_event(r) and "recall" in r.get("uses", ())),
        key=lambda r: (_instant(r["occurred_at"]), r["id"]),
    )


class _CaptureWindow(NamedTuple):
    earliest_start: datetime
    latest_start: datetime
    earliest_end: datetime
    latest_end: datetime


def _capture_window(row):
    """Return finite wall-time bounds for both endpoints, if supported by the record."""
    start = _stored_instant(row.get("occurred_at"))
    error, _ = _wall_time_error(row)
    if start is None or error is None:
        return None
    end, _ = _withdrawal_end(row, start)
    bounds = (*_time_bounds(start, error), *_time_bounds(end, error))
    return _CaptureWindow(*bounds) if None not in bounds else None


def _closest(candidates, anchor, *, before):
    if not candidates:
        return []
    # All candidates on one side use the same anchor endpoint. Rank their endpoints
    # directly so uncertainty in that shared anchor cannot introduce spurious ties.
    if before:
        cutoff = max(bounds.earliest_end for bounds, _ in candidates)
        gaps = (
            (
                anchor.earliest_start - bounds.latest_end,
                anchor.latest_start - bounds.earliest_end,
                row,
            )
            for bounds, row in candidates
            if bounds.latest_end >= cutoff
        )
    else:
        cutoff = min(bounds.latest_start for bounds, _ in candidates)
        gaps = (
            (
                bounds.earliest_start - anchor.latest_end,
                bounds.latest_start - anchor.earliest_end,
                row,
            )
            for bounds, row in candidates
            if bounds.earliest_start <= cutoff
        )
    closest = []
    for lower, upper, row in gaps:
        entry = {
            "id": row["id"],
            "occurred_at": row["occurred_at"],
            "description": row["description"],
        }
        if lower == upper:
            entry["gap_seconds"] = lower.total_seconds()
        else:
            entry["minimum_gap_seconds"] = lower.total_seconds()
            entry["maximum_gap_seconds"] = upper.total_seconds()
        closest.append(entry)
    return closest


def neighbors(records, anchor_ids, seconds):
    """Find plausibly nearest permitted observations with a guaranteed direction and gap."""
    if type(seconds) is not int or not 1 <= seconds <= 86400:
        raise ValueError("Choose a temporal window of 1 to 86400 seconds.")
    window = timedelta(seconds=seconds)
    intervals = {}
    for row in records:
        if is_preference_event(row) or "recall" not in row.get("uses", ()):
            continue
        bounds = _capture_window(row)
        if bounds is not None:
            intervals[row["id"]] = bounds, row
    results = []
    for anchor_id in anchor_ids:
        if anchor_id not in intervals:
            results.append(
                {
                    "anchor_id": anchor_id,
                    "before": [],
                    "after": [],
                    "timing_unavailable": True,
                }
            )
            continue
        anchor, _ = intervals[anchor_id]
        before, after = [], []
        for uid, (candidate, row) in intervals.items():
            if uid == anchor_id:
                continue
            if candidate.latest_end < anchor.earliest_start:
                gap = anchor.latest_start - candidate.earliest_end
                if gap <= window:
                    before.append((candidate, row))
            elif candidate.earliest_start > anchor.latest_end:
                gap = candidate.latest_start - anchor.earliest_end
                if gap <= window:
                    after.append((candidate, row))
        results.append(
            {
                "anchor_id": anchor_id,
                "before": _closest(before, anchor, before=True),
                "after": _closest(after, anchor, before=False),
            }
        )
    return results
