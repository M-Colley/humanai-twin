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

_ACTIONS = {
    (None, False): "forget",
    (None, True): "forget and block replay",
    ("recall", False): "revoke recall",
    ("create", False): "revoke create",
}


def add_arguments(parser):
    parser.add_argument("--since", required=True, help="interval start with UTC offset")
    parser.add_argument("--before", required=True, help="excluded interval end with UTC offset")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--forget", action="store_true", help="delete the matched observations")
    action.add_argument("--revoke", choices=("recall", "create"), help="remove one permitted use")
    parser.add_argument(
        "--block-replay",
        action="store_true",
        help="with --forget, protect known source ranges from replay in this vault",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="ID",
        help="also withdraw a previewed observation with uncertain timing",
    )
    parser.add_argument("--confirm", metavar="TOKEN", help="apply the exact preview")


def _confirmation(path, revision, interval, revoke, ids, block_replay):
    selection = json.dumps(
        [
            "withdraw-and-block-v1" if block_replay else "withdraw-v1",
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


def dependent_ids(records, selected):
    """Identify both kinds of feedback the owner would lose when a source changes."""
    choices, reminders = [], []
    for row in records:
        if selected.intersection(_references(row)):
            group = reminders if row.get("event") == "intention" else choices
            group.append(row["id"])
    result = {"dependent_comparison_ids": sorted(choices)}
    if reminders:
        result["dependent_reminder_ids"] = sorted(reminders)
    return result


def preview_withdrawal(vault, *, since, before, use=None, block_replay=False, include=()):
    """Prepare an exact interval selection from one authenticated vault revision."""
    if (use, block_replay) not in _ACTIONS:
        raise ValueError(
            "Choose one permission to revoke, or forget with optional replay protection."
        )
    try:
        since, before = _instant(since), _instant(before)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Supply both withdrawal interval boundaries with a UTC offset.") from exc
    if since >= before:
        raise ValueError("The start of the withdrawal interval must precede the end.")
    revision, records, spans = vault._withdrawal_snapshot()
    observations = (_with_legacy_aria_coverage(row, spans.get(row["id"])) for row in records)
    targets, uncertain = withdrawal_scope(
        observations, since=since.isoformat(), before=before.isoformat(), use=use
    )
    included = set(include)
    possible = {row["id"] for row in uncertain}
    if not included <= possible:
        raise ValueError(
            "--include requires a full ID listed as uncertain in the current preview."
        )
    targets.extend(row for row in uncertain if row["id"] in included)
    unresolved = [row for row in uncertain if row["id"] not in included]
    ids = [row["id"] for row in targets]
    selected = {UUID(uid).bytes for uid in ids}
    preview = {
        "status": "preview",
        "action": _ACTIONS[use, block_replay],
        "interval": {"since": since.isoformat(), "before": before.isoformat()},
        "revision": revision,
        "targets": targets,
        "uncertain": unresolved,
        **dependent_ids(records, selected),
    }
    if block_replay:
        preview["planned_replay_blocks"] = [
            {"id": uid, "start": spans[uid][1][1], "end": spans[uid][1][2]}
            for uid in ids
            if uid in spans
        ]
        preview["unprotected_replay_ids"] = [uid for uid in ids if uid not in spans]
    return preview


def apply_withdrawal(vault, preview):
    """Apply the selection the owner reviewed, preserving the vault revision check."""
    ids = [row["id"] for row in preview["targets"]]
    if preview.get("status") != "preview" or not ids:
        raise ValueError("Preview a withdrawal with at least one selected observation.")
    action = preview["action"]
    use, block_replay = next(
        (key for key, label in _ACTIONS.items() if label == action), (None, None)
    )
    if block_replay is None:
        raise ValueError("Choose the action in a new withdrawal preview.")
    receipt = vault.withdraw(
        ids, revision=preview["revision"], use=use, block_replay=block_replay
    )
    return {
        "status": "applied",
        "action": action,
        "interval": preview["interval"],
        **receipt,
        "unresolved_ids": [row["id"] for row in preview["uncertain"]],
    }


def run(args, vault):
    """Require a CLI confirmation for the exact interval selection."""
    block_replay = getattr(args, "block_replay", False)
    if block_replay and not args.forget:
        raise ValueError("Use --block-replay with --forget.")
    preview = preview_withdrawal(
        vault,
        since=args.since,
        before=args.before,
        use=args.revoke,
        block_replay=block_replay,
        include=args.include,
    )
    ids = [row["id"] for row in preview["targets"]]
    token = (
        _confirmation(
            args.vault, preview["revision"], preview["interval"], args.revoke, ids, block_replay
        )
        if ids
        else None
    )
    if args.confirm is None:
        return {**preview, "confirmation": token}
    if token is None or not hmac.compare_digest(
        args.confirm.encode("utf-8"), token.encode("ascii")
    ):
        raise ValueError("Confirmation differs from the current selection. Preview again.")

    return apply_withdrawal(vault, preview)
