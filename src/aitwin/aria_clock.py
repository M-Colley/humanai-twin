"""Fit a recording's wall clock from independently measured timestamp intervals."""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from uuid import UUID

from .aria_range import replay_key

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_PPM = 1_000_000
_US = 1_000 * _PPM  # Scaled nanoseconds per microsecond.
_UTC_TEXT = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?(?:Z|[+-]\d\d:\d\d)")
_BASIS = "calibrated_device_anchor"


def _ceil(value, divisor):
    return -(-value // divisor)


def _utc_scaled(value):
    if not isinstance(value, str) or _UTC_TEXT.fullmatch(value) is None:
        raise ValueError("Use ISO 8601 wall times with a UTC offset and up to six decimals.")
    try:
        delta = datetime.fromisoformat(value).astimezone(UTC) - _EPOCH
    except OverflowError as exc:
        raise ValueError("The measured UTC time is outside the supported date range.") from exc
    return ((delta.days * 86400 + delta.seconds) * _PPM + delta.microseconds) * _US


def _pairs(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Clock alignment JSON contains a repeated field.")
    return result


def _read(path):
    with Path(path).open("rb") as source:
        raw = source.read(128 * 1024 + 1)
    if len(raw) > 128 * 1024:
        raise ValueError("Clock alignment JSON exceeds 128 KiB.")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_pairs)


@dataclass(frozen=True)
class CaptureTime:
    occurred_at: datetime
    ended_at: datetime
    uncertainty_us: int

    def features(self):
        span = self.ended_at - self.occurred_at
        return {
            "aria_wall_time_basis": _BASIS,
            "aria_wall_time_uncertainty_us": self.uncertainty_us,
            "aria_coverage_us": (span.days * 86400 + span.seconds) * _PPM + span.microseconds,
        }


@dataclass(frozen=True)
class ClockAlignment:
    identity: bytes
    max_drift_ppm: int
    anchors: tuple[tuple[int, int, int], ...]

    def require_source(self, identity):
        if identity != self.identity:
            raise ValueError("The clock alignment belongs to a different Aria recording.")

    def _movement(self, offset):
        mean = offset * _PPM
        deviation = abs(offset) * self.max_drift_ppm
        return mean - deviation, mean + deviation

    def _bounds(self, offset):
        low, high = None, None
        for anchor, earliest, latest in self.anchors:
            small, large = self._movement(offset - anchor)
            low = earliest + small if low is None else max(low, earliest + small)
            high = latest + large if high is None else min(high, latest + large)
        return low, high

    def estimate(self, first_offset_ns, last_offset_ns):
        """Return a nominal UTC interval and outward error bound for both endpoints."""
        if (
            type(first_offset_ns) is not int
            or type(last_offset_ns) is not int
            or not self.anchors[0][0] <= first_offset_ns <= last_offset_ns <= self.anchors[-1][0]
        ):
            raise ValueError("Clock reference observations must bracket the full capture span.")
        begin = self._bounds(first_offset_ns)
        end = self._bounds(last_offset_ns)
        first_us = sum(begin) // (2 * _US)
        last_us = first_us if first_offset_ns == last_offset_ns else _ceil(sum(end), 2 * _US)
        error = max(
            first_us * _US - begin[0],
            begin[1] - first_us * _US,
            last_us * _US - end[0],
            end[1] - last_us * _US,
        )
        try:
            return CaptureTime(
                _EPOCH + timedelta(microseconds=first_us),
                _EPOCH + timedelta(microseconds=last_us),
                _ceil(error, _US),
            )
        except OverflowError as exc:
            raise ValueError("The aligned span is outside the supported date range.") from exc


def _alignment(document):
    if (
        not isinstance(document, dict)
        or document.keys() != {"version", "recording_fingerprint", "max_drift_ppm", "anchors"}
        or type(document["version"]) is not int
        or document["version"] != 1
    ):
        raise ValueError("Use a version 1 Aria clock alignment.")
    identity = document["recording_fingerprint"]
    ppm = document["max_drift_ppm"]
    observations = document["anchors"]
    if not isinstance(identity, str) or re.fullmatch(r"[0-9a-f]{64}", identity) is None:
        raise ValueError("The alignment needs a recording fingerprint created by aria-clock fit.")
    if type(ppm) is not int or not 0 <= ppm < _PPM:
        raise ValueError("Supply a nonnegative integer drift bound below 1000000 ppm.")
    if not isinstance(observations, list) or not 2 <= len(observations) <= 512:
        raise ValueError("Supply 2 to 512 independently measured clock observations.")
    anchors = []
    previous = -1
    for row in observations:
        if not isinstance(row, dict) or row.keys() != {"offset_ns", "earliest", "latest"}:
            raise ValueError("Each clock observation needs offset_ns, earliest and latest.")
        offset = row["offset_ns"]
        if type(offset) is not int or not previous < offset < 2**64:
            raise ValueError("Clock offsets must be increasing nonnegative nanoseconds.")
        low, high = _utc_scaled(row["earliest"]), _utc_scaled(row["latest"])
        if low > high:
            raise ValueError("An earliest clock observation follows its latest time.")
        anchors.append((offset, low, high))
        previous = offset
    # Check that an increasing trajectory can pass through all measured time intervals.
    alignment = ClockAlignment(bytes.fromhex(identity), ppm, tuple(anchors))
    previous, low, high = anchors[0]
    for offset, earliest, latest in anchors[1:]:
        small, large = alignment._movement(offset - previous)
        low, high = max(earliest, low + small), min(latest, high + large)
        if low > high:
            raise ValueError("Clock observations conflict with the stated drift bound.")
        previous = offset
    return alignment


def load_alignment(path):
    return _alignment(_read(path))


def add_arguments(parser):
    actions = parser.add_subparsers(dest="clock_action", required=True)
    fit = actions.add_parser(
        "fit", help="validate measured time intervals and bind them to a VRS"
    )
    fit.add_argument("recording", type=Path)
    fit.add_argument(
        "--anchors", required=True, type=Path, help="JSON array of measured intervals"
    )
    fit.add_argument("--max-drift-ppm", required=True, type=int)
    fit.add_argument("--output", required=True, type=Path)
    apply = actions.add_parser(
        "apply", help="review a calibrated time for one approved Aria record"
    )
    apply.add_argument("id")
    apply.add_argument("--alignment", required=True, type=Path)
    apply.add_argument("--confirm", metavar="TOKEN", help="apply the exact preview")


def fit_recording(args):
    from .aria import _require_same_source, _source_identity
    from .images import write_new

    recording = args.recording.resolve(strict=True)
    identity, stamp = _source_identity(recording)
    data = {
        "version": 1,
        "recording_fingerprint": identity.hex(),
        "max_drift_ppm": args.max_drift_ppm,
        "anchors": _read(args.anchors),
    }
    checked = _alignment(data)
    _require_same_source(recording, stamp)
    write_new(args.output, (json.dumps(data, indent=2) + "\n").encode())
    return {"status": "fitted", "anchor_count": len(checked.anchors)}


def _remap_group(features, alignment, first, last):
    if not isinstance(features.get("episode"), dict):
        return
    episode = dict(features["episode"])
    for field, offset in (
        ("last_sample_at", episode.get("last_rgb_offset_ns")),
        ("representative_at", features.get("rgb_offset_ns")),
    ):
        if type(offset) is int and first <= offset <= last:
            episode[field] = alignment.estimate(offset, offset).occurred_at.isoformat()
        else:
            episode.pop(field, None)
    features["episode"] = episode


def apply_alignment(args, vault):
    from .vault import _references

    uid = UUID(args.id)
    revision, rows, spans = vault._withdrawal_snapshot()
    original = next((row for row in rows if row["id"] == str(uid)), None)
    replay = spans.get(str(uid))
    if original is None or replay is None:
        raise ValueError(
            "Choose an approved observation with an authenticated Aria capture span."
        )
    key, (source, first, last) = replay
    if key != replay_key(source, first, last):
        raise ValueError(
            "Choose an approved observation with an authenticated Aria capture span."
        )
    alignment = load_alignment(args.alignment)
    alignment.require_source(source)
    stamp = alignment.estimate(first, last)
    if not isinstance(original.get("features"), dict):
        raise ValueError("The approved observation has invalid feature data.")
    features = original["features"] | stamp.features()
    _remap_group(features, alignment, first, last)
    updated = {**original, "occurred_at": stamp.occurred_at.isoformat(), "features": features}
    changed = updated != original
    dependents = (
        sorted(row["id"] for row in rows if uid.bytes in _references(row)) if changed else []
    )
    description = {
        "id": str(uid),
        "previous_occurred_at": original["occurred_at"],
        "occurred_at": updated["occurred_at"],
        "last_sample_at": stamp.ended_at.isoformat(),
        "uncertainty_microseconds": stamp.uncertainty_us,
        "dependent_comparison_ids": dependents,
    }
    token = (
        sha256(
            json.dumps(["aria-alignment-v1", revision, updated], sort_keys=True).encode()
        ).hexdigest()
        if changed
        else None
    )
    if args.confirm is None:
        return {"status": "preview", "revision": revision, "confirmation": token, **description}
    if token is None or not compare_digest(args.confirm.encode(), token.encode()):
        raise ValueError("The alignment preview has changed. Preview again.")
    updated.pop("id")
    vault.replace(str(uid), updated, expected=original, expected_revision=revision)
    return {"status": "applied", **description}
