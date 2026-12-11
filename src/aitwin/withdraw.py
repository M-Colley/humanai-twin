"""Preview and apply owner-approved withdrawal for a recording interval."""

import hashlib
import hmac
import json
import os
from pathlib import Path
from uuid import UUID

from .aria_range import coverage_microseconds, replay_key
from .history import _instant, withdrawal_scope
from .vault import _references


def add_arguments(parser):
    parser.add_argument("--since", required=True, help="interval start with UTC offset")
    parser.add_argument("--before", required=True, help="excluded interval end with UTC offset")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--forget", action="store_true", help="delete the matched observations")
    action.add_argument("--revoke", choices=("recall", "create"), help="remove one permitted use")
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="ID",
        help="also withdraw a previewed observation with uncertain timing",
    )
    parser.add_argument("--confirm", metavar="TOKEN", help="apply the exact preview")


def _confirmation(path, revision, interval, revoke, ids):
    selection = json.dumps(
        [
            "withdraw-v1",
            os.path.normcase(Path(path).resolve()),
            revision,
            interval,
            revoke,
            sorted(ids),
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(selection.encode("ascii")).hexdigest()


def _with_legacy_aria_coverage(row, replay):
    if replay is None:
        return row
    features = row.get("features", {})
    key, (source, first, last) = replay
    if (
        not isinstance(features, dict)
        or "aria_coverage_us" in features
        or key != replay_key(source, first, last)
    ):
        return row
    return {
        **row,
        "features": {**features, "aria_coverage_us": coverage_microseconds(first, last)},
    }


def run(args, vault):
    """Bind an explicit confirmation to the interval, operation, IDs and vault revision."""
    try:
        since, before = _instant(args.since), _instant(args.before)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Supply both withdrawal interval boundaries with a UTC offset.") from exc
    if since >= before:
        raise ValueError("The start of the withdrawal interval must precede the end.")
    revision, records, spans = vault._withdrawal_snapshot()
    observations = (_with_legacy_aria_coverage(row, spans.get(row["id"])) for row in records)
    targets, uncertain = withdrawal_scope(
        observations, since=since.isoformat(), before=before.isoformat(), use=args.revoke
    )
    included = set(args.include)
    possible = {row["id"] for row in uncertain}
    if not included <= possible:
        raise ValueError(
            "--include requires a full ID listed as uncertain in the current preview."
        )
    targets.extend(row for row in uncertain if row["id"] in included)
    unresolved = [row for row in uncertain if row["id"] not in included]
    ids = [row["id"] for row in targets]
    interval = {"since": since.isoformat(), "before": before.isoformat()}
    action = "forget" if args.forget else f"revoke {args.revoke}"
    token = _confirmation(args.vault, revision, interval, args.revoke, ids) if ids else None
    if args.confirm is None:
        selected = {UUID(uid).bytes for uid in ids}
        return {
            "status": "preview",
            "action": action,
            "interval": interval,
            "revision": revision,
            "targets": targets,
            "uncertain": unresolved,
            "confirmation": token,
            "dependent_comparison_ids": sorted(
                record["id"] for record in records if selected.intersection(_references(record))
            ),
        }
    if token is None or not hmac.compare_digest(
        args.confirm.encode("utf-8"), token.encode("ascii")
    ):
        raise ValueError("Confirmation differs from the current selection. Preview again.")

    receipt = vault.withdraw(ids, revision=revision, use=args.revoke)
    return {
        "status": "applied",
        "action": action,
        "interval": interval,
        **receipt,
        "unresolved_ids": [row["id"] for row in unresolved],
    }
