"""Manage private reminders and check a local file without saving it."""

import sys
from pathlib import Path

from . import intentions
from .sensory_cue import SensoryCue


def add_arguments(parser):
    actions = parser.add_subparsers(dest="reminder_action", required=True)
    create = actions.add_parser("set", help="preview a reminder, then confirm the exact settings")
    text = create.add_mutually_exclusive_group(required=True)
    text.add_argument("--text", help="single-line task, visible in shell history")
    text.add_argument(
        "--text-stdin", action="store_true", help="read one line after the vault passphrase"
    )
    create.add_argument("--mode", choices=("image", "audio", "paired"), required=True)
    create.add_argument(
        "--target",
        action="append",
        metavar="ID",
        required=True,
        help="recall example to match, repeat for alternatives",
    )
    create.add_argument(
        "--avoid",
        action="append",
        metavar="ID",
        default=[],
        help="recall example to suppress, repeat as needed",
    )
    create.add_argument(
        "--replace", metavar="ID", help="revise this reminder in place after a fresh preview"
    )
    create.add_argument("--expires-at", help="exclusive ISO deadline with a UTC offset")
    create.add_argument("--confirm", help="preview_id from the reviewed reminder")
    actions.add_parser("list", help="show private reminder texts and source IDs")
    check = actions.add_parser("check", help="check a local cue, keeping it in memory only")
    check.add_argument("--image", type=Path)
    check.add_argument("--audio", type=Path, help="mono PCM16 WAV")
    explain = actions.add_parser(
        "explain", help="inspect matching and suppressed cues for one reminder"
    )
    explain.add_argument("id")
    explain.add_argument("--image", type=Path)
    explain.add_argument("--audio", type=Path, help="mono PCM16 WAV")
    finish = actions.add_parser(
        "finish", help="delete one reviewed reminder and retain its examples"
    )
    finish.add_argument("id")
    finish.add_argument("--revision", required=True, help="revision from the list or cue check")


def run(args, vault):
    action = args.reminder_action
    if action == "list":
        return intentions.inventory(vault)
    if action in ("explain", "check"):
        cue = SensoryCue.from_files(image=args.image, audio=args.audio)
        if action == "explain":
            return intentions.explain(vault, args.id, cue)
        return intentions.check(vault, cue)
    if action == "finish":
        if not intentions.finish(vault, args.id, revision=args.revision):
            raise ValueError("The reminder is no longer available.")
        return {"status": "forgotten", "id": args.id}
    opts = dict(
        text=sys.stdin.readline().rstrip("\r\n") if args.text_stdin else args.text,
        targets=args.target,
        avoid=args.avoid,
        mode=args.mode,
        expires_at=args.expires_at,
        replace_id=args.replace,
    )
    if args.confirm is None:
        return intentions.plan(vault, **opts)
    key = intentions.save(vault, confirm=args.confirm, **opts)
    return {"id": key, "status": "saved"}
