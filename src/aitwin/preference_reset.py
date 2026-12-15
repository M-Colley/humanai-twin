"""Preview and confirm a change to the choice history for one activity."""

import hmac
import os
from pathlib import Path

from . import preferences


def add_arguments(parser):
    parser.add_argument(
        "--context", required=True, help="activity whose learned choices will reset"
    )
    parser.add_argument("--purpose", required=True, choices=("recall", "create"))
    parser.add_argument("--confirm", metavar="TOKEN", help="apply the previewed reset")


def run(args, vault):
    context = preferences.context_name(args.context)
    purpose = args.purpose
    revision, rows = vault.records_with_revision()
    now = preferences.instant()
    if preferences.future_feedback(rows, context, purpose, now):
        raise ValueError(preferences.CLOCK_WARNING)
    choices, active_reset = preferences.activity_feedback(rows, context, purpose, at=now)
    previous = active_reset["id"] if active_reset is not None else None
    token = preferences.digest(
        {
            "protocol": "preference-reset-v1",
            "vault": os.path.normcase(Path(args.vault).resolve()),
            "revision": revision,
            "context": context,
            "purpose": purpose,
            "previous_reset_id": previous,
            "current_period_ids": [choice["id"] for choice in choices],
        }
    )
    scope = {"context": context, "purpose": purpose}
    if args.confirm is None:
        return {
            "status": "preview",
            **scope,
            "revision": revision,
            "stored_comparisons_in_current_period": len(choices),
            "previous_reset_id": previous,
            "confirmation": token,
        }
    if not hmac.compare_digest(args.confirm.encode("utf-8"), token.encode("ascii")):
        raise ValueError(
            "The preference reset preview changed. Review it again before confirming."
        )
    identifier = preferences.reset_preferences(vault, **scope, expected_revision=revision)
    return {"status": "applied", **scope, "id": identifier}
