"""Review stored replay protections and explicitly lift a selected protection."""

import hashlib
import hmac
import json
import os
from pathlib import Path
from uuid import UUID


def add_arguments(parser):
    action = parser.add_subparsers(dest="replay_action", required=True)
    action.add_parser("list", help="list protected recording ranges")
    lift = action.add_parser("lift", help="preview or confirm lifting one replay protection")
    lift.add_argument("id", help="full replay protection ID")
    lift.add_argument("--confirm", metavar="TOKEN", help="apply the exact preview")


def _summary(block):
    return {
        "id": block["id"],
        "source_id": block["source"][:16],
        "start": block["start"],
        "end": block["end"],
    }


def run(args, vault):
    revision, blocks = vault.replay_blocks_with_revision()
    if args.replay_action == "list":
        return {"status": "listed", "revision": revision, "blocks": [_summary(b) for b in blocks]}
    try:
        uid = str(UUID(args.id))
    except (ValueError, AttributeError) as exc:
        raise ValueError("Supply a full replay protection ID from replay-blocks list.") from exc
    selected = next((block for block in blocks if block["id"] == uid), None)
    if selected is None:
        raise ValueError("The replay protection was not found in this vault.")
    selection = [
        "lift-replay-block-v1",
        os.path.normcase(Path(args.vault).resolve()),
        revision,
        uid,
    ]
    token = hashlib.sha256(
        json.dumps(selection, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    if args.confirm is None:
        return {
            "status": "preview",
            "revision": revision,
            "block": _summary(selected),
            "confirmation": token,
        }
    if not hmac.compare_digest(args.confirm.encode("utf-8"), token.encode("ascii")):
        raise ValueError("The replay protection preview has changed. Preview again.")
    vault.lift_replay_block(uid, revision=revision)
    return {"status": "lifted", "id": uid}
