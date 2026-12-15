"""Local command line workflow for owners and study instruments."""

import argparse
import getpass
import io
import json
import os
import sys
import wave
from pathlib import Path

from .capture import (
    REACTIONS,
    USES,
    camera_frame,
    capture_timing,
    encode_audio,
    encode_episode,
    encode_image,
    microphone_clip,
    observation,
)
from .history import _instant, _stored_instant, is_preference_event, select_history, timeline
from .images import save_generated_png
from .model import PersonalModel, generate_scene
from .semantic import DocumentEmbeddings
from .vault import Vault


def default_vault():
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "HumanAI-Twin" / "owner.vault"


def _metadata(p):
    p.add_argument("--at", help="ISO 8601 observation time with UTC offset")
    p.add_argument("--tag", dest="tags", action="append", help="repeat for multiple tags")
    p.add_argument("--reaction", choices=REACTIONS)
    p.add_argument(
        "--use",
        choices=[*USES, "none"],
        action="append",
        help="permitted model purpose, repeat to allow both",
    )


def parser():
    from . import (
        aria_clock,
        contrast,
        field,
        intention_cli,
        journey,
        preference_reset,
        preference_review,
        replay_blocks,
        withdraw,
    )
    from .aria import add_arguments

    p = argparse.ArgumentParser(prog="aitwin", description=__doc__)
    p.add_argument("--vault", type=Path, help="owner's encrypted vault file")
    p.add_argument(
        "--password-stdin", action="store_true", help="read passphrase from first input line"
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("desktop", help="open the participant interface")
    sub.add_parser("init", help="create an encrypted vault")
    intention_cli.add_arguments(
        sub.add_parser("remind", help="remember an intention at an owner-selected sight or sound")
    )
    journey.add_arguments(
        sub.add_parser("journey", help="review a stream, teach a preference and act on it")
    )
    contrast.add_arguments(
        sub.add_parser(
            "contrast", help="compare two images with the owner's learned feedback on or off"
        )
    )
    field.add_arguments(
        sub.add_parser("session", help="review observations from a bounded live field session")
    )
    add_arguments(
        sub.add_parser(
            "aria", help="review RGB and optional synchronized audio from a Project Aria VRS"
        )
    )
    aria_clock.add_arguments(
        sub.add_parser("aria-clock", help="fit or apply a measured Aria recording clock")
    )
    demo = sub.add_parser("demo", help="render the same cue for two synthetic owners")
    demo.add_argument("directory", type=Path, help="new output directory")
    sub.add_parser("list", help="list approved experiences and activity feedback")
    preference_review.add_arguments(
        sub.add_parser("review-preferences", help="review recent choices against the earlier fit")
    )
    preference_reset.add_arguments(
        sub.add_parser(
            "reset-preferences", help="preview or reset learned choices for one activity"
        )
    )
    withdraw.add_arguments(
        sub.add_parser(
            "withdraw", help="preview or apply withdrawal over an observation interval"
        )
    )
    replay_blocks.add_arguments(
        sub.add_parser("replay-blocks", help="review or lift protections on recording ranges")
    )
    for cmd in ["show", "forget", "edit"]:
        u = sub.add_parser(cmd)
        u.add_argument("id")
        if cmd == "edit":
            u.add_argument("--description")
            u.add_argument("--clear-tags", action="store_true")
            u.add_argument(
                "--clear-features",
                action="store_true",
                help="clear descriptions of sensor features and keep Aria timing",
            )
            u.add_argument(
                "--clear-audio-memory", action="store_true", help="remove the sound summary"
            )
            u.add_argument(
                "--clear-gaze-memory", action="store_true", help="remove the gaze region summary"
            )
            _metadata(u)
    note = sub.add_parser("note", help="save an owner-authored experience")
    note.add_argument("description", nargs="?")
    _metadata(note)
    cap = sub.add_parser("capture", help="preview and approve a local sensor observation")
    sources = cap.add_mutually_exclusive_group(required=True)
    sources.add_argument("--image", type=Path, help="image or frame paired with --with-audio")
    sources.add_argument("--audio", type=Path, help="mono PCM16 WAV")
    sources.add_argument("--camera", type=int, metavar="INDEX")
    sources.add_argument("--microphone", type=int, metavar="SECONDS")
    cap.add_argument("--with-audio", type=Path, help="mono PCM16 WAV paired with --image")
    cap.add_argument("--vision-model", type=Path)
    cap.add_argument(
        "--visual-memory",
        action="store_true",
        help="include a compact spatial and color descriptor",
    )
    cap.add_argument("--speech-model", type=Path)
    cap.add_argument(
        "--audio-memory", action="store_true", help="include broad sound-band energy proportions"
    )
    cap.add_argument("--description", help="owner's replacement for the generated description")
    cap.add_argument(
        "--accept", action="store_true", help="save the preview without a second prompt"
    )
    cap.add_argument(
        "--clear-features", action="store_true", help="discard derived numeric features"
    )
    _metadata(cap)
    backup = sub.add_parser(
        "backup", help="make a consistent encrypted copy with the same password"
    )
    backup.add_argument("destination", type=Path)
    sub.add_parser("migrate", help="copy an older vault to the current format").add_argument(
        "destination", type=Path
    )
    sub.add_parser(
        "rekey", help="make a verified encrypted copy with a new passphrase"
    ).add_argument("destination", type=Path)
    for cmd in ["timeline", "recall", "brief", "draw"]:
        q = sub.add_parser(cmd)
        q.add_argument(
            "--since", help="require observations to start at or after this ISO 8601 time"
        )
        q.add_argument("--before", help="require observations to end before this ISO 8601 time")
        q.add_argument(
            "--known-before",
            help="require current record versions to have been saved before this ISO 8601 time",
        )
        q.add_argument("--modality", choices=["note", "audio", "image", "episode"])
        if cmd == "timeline":
            continue
        q.add_argument("query", nargs="?")
        q.add_argument("--cue-image", type=Path, help="local image used only as a search cue")
        q.add_argument(
            "--cue-audio", type=Path, help="local mono PCM16 WAV used only as a search cue"
        )
        q.add_argument("--limit", type=int, default=5)
        q.add_argument(
            "--semantic-model", type=Path, help="local all-MiniLM-L6-v2 ONNX directory"
        )
        if cmd == "draw":
            q.add_argument("--output", type=Path, required=True)
            q.add_argument(
                "--flux-model", type=Path, help="local FLUX.1-schnell Diffusers directory"
            )
            q.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
            q.add_argument("--seed", type=int, default=1)
    return p


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _updated(record, args):
    values = {key: value for key, value in record.items() if key not in {"id", "schema_version"}}
    original_features = record.get("features")
    if not isinstance(original_features, dict):
        original_features = {}
    original_episode = original_features.get("episode")
    encoder = record.get("encoder", "")
    if isinstance(original_episode, dict):
        encoder = original_episode.get("representative_encoder", encoder)
    has_aria_clock = (
        "aria_wall_time_basis" in original_features
        or "aria_coverage_us" in original_features
        or (isinstance(encoder, str) and encoder.startswith(("aria-rgb+", "aria-rgb-mic+")))
    )
    if args.at is not None:
        values["occurred_at"] = args.at
    if args.reaction is not None:
        values["reaction"] = args.reaction
    if args.tags is not None or getattr(args, "clear_tags", False):
        values["tags"] = args.tags or []
    if args.use is not None:
        if "none" in args.use and len(args.use) > 1:
            raise ValueError("Use none on its own to withdraw both permissions.")
        values["uses"] = [] if args.use == ["none"] else args.use
    if getattr(args, "clear_features", False):
        values["features"] = capture_timing(values.get("features", {}))
    else:
        if getattr(args, "clear_audio_memory", False):
            from .episodes import remove_audio_memory

            values["features"] = remove_audio_memory(values.get("features", {}))
        if getattr(args, "clear_gaze_memory", False):
            from .episodes import remove_gaze_memory

            values["features"] = remove_gaze_memory(values.get("features", {}))
    if getattr(args, "description", None) is not None:
        values["description"] = args.description
    features = values.get("features") or {}
    if (
        args.at is not None
        and has_aria_clock
        and _instant(args.at) != _stored_instant(record.get("occurred_at"))
    ):
        features = dict(features, aria_wall_time_basis="owner_edited_wall_time")
        features.pop("aria_wall_time_uncertainty_us", None)
        if isinstance(features.get("episode"), dict):
            features["episode"] = {
                key: value
                for key, value in features["episode"].items()
                if key not in ("representative_at", "last_sample_at")
            }
        values["features"] = features
    return observation(**values)


def _capture(args):
    if args.with_audio and not args.image:
        raise ValueError("Pair --with-audio with --image.")
    if args.image and args.with_audio:
        return encode_episode(
            args.image,
            args.with_audio,
            vision_model=args.vision_model,
            speech_model=args.speech_model,
            visual_memory=args.visual_memory,
            audio_memory=args.audio_memory,
        )
    if args.image or args.camera is not None:
        if args.audio_memory:
            raise ValueError("A sound summary requires an audio source.")
        source = args.image or io.BytesIO(camera_frame(args.camera))
        return encode_image(source, args.vision_model, visual_memory=args.visual_memory)
    source = args.audio or io.BytesIO(microphone_clip(args.microphone))
    return encode_audio(source, args.speech_model, audio_memory=args.audio_memory)


def _new_passphrase(from_stdin):
    if from_stdin:
        password = sys.stdin.readline()
        repeated = sys.stdin.readline()
        if not password or not repeated:
            raise EOFError("Supply the new passphrase twice on separate lines.")
        password = password.rstrip("\r\n")
        repeated = repeated.rstrip("\r\n")
    else:
        password = getpass.getpass("New vault passphrase: ")
        repeated = getpass.getpass("Repeat new vault passphrase: ")
    if not password:
        raise ValueError("A nonempty vault password is required.")
    if password != repeated:
        raise ValueError("New passphrases differ.")
    return password


def _unlocked(args, vault):
    cmd = args.command
    if cmd == "remind":
        from .intention_cli import run

        return run(args, vault)
    if cmd == "replay-blocks":
        from .replay_blocks import run

        return run(args, vault)
    if cmd == "aria-clock":
        from .aria_clock import apply_alignment

        return apply_alignment(args, vault)
    if cmd == "review-preferences":
        from .preference_review import run

        return run(args, vault)
    if cmd == "reset-preferences":
        from .preference_reset import run

        return run(args, vault)
    if cmd == "withdraw":
        from .withdraw import run

        return run(args, vault)
    if cmd == "contrast":
        from .contrast import run

        return run(args, vault)
    if cmd == "journey":
        from .journey import run

        return run(args, vault)
    if cmd == "migrate":
        vault.migrate(args.destination)
        return {"migrated_vault": str(args.destination)}
    if cmd == "rekey":
        if os.path.lexists(args.destination):
            raise FileExistsError(args.destination)
        vault.rekey(args.destination, _new_passphrase(args.password_stdin))
        return {"rekeyed_vault": str(args.destination)}
    if cmd == "session":
        from .field import review_session

        return review_session(args, vault)
    if cmd == "aria":
        from .aria import review_import

        return review_import(args, vault)
    if cmd == "note":
        description = args.description if args.description is not None else input("Experience: ")
        return {"id": vault.add(_updated(observation(description), args))}
    if cmd == "capture":
        draft = _updated(_capture(args), args)
        _print(draft)
        if not args.accept and input("Save this observation? [y/N] ").strip().lower() != "y":
            return {"saved": False}
        return {"id": vault.add(draft)}
    if cmd == "show":
        return vault.get(args.id)
    if cmd == "list":
        return [
            {k: v for k, v in row.items() if k != "text"}
            if is_preference_event(row) and row.get("event") == "intention"
            else row
            for row in vault.records()
        ]
    if cmd == "edit":
        original = vault.get(args.id)
        if is_preference_event(original):
            raise ValueError(
                "Remove the saved feedback event or record a new one for this activity."
            )
        vault.replace(args.id, _updated(original, args), expected=original)
        return {"updated": args.id}
    if cmd == "forget":
        if not vault.forget(args.id):
            raise KeyError(args.id)
        return {"forgotten": args.id}
    if cmd == "backup":
        vault.backup(args.destination)
        return {"encrypted_backup": str(args.destination)}
    cutoff = getattr(args, "known_before", None)
    if cutoff is None:
        revision, rows = vault.records_with_revision()
    else:
        revision, rows = vault.records_with_revision(known_before=cutoff)
    history = select_history(rows, since=args.since, before=args.before, modality=args.modality)
    if cmd == "timeline":
        return timeline(history)
    cue_inputs = {
        "image": getattr(args, "cue_image", None),
        "audio": getattr(args, "cue_audio", None),
    }
    cue_options = {}
    if any(source is not None for source in cue_inputs.values()):
        from .sensory_cue import SensoryCue

        cue_options["cue"] = SensoryCue.from_files(**cue_inputs)
    model = PersonalModel(
        history,
        semantic_model=args.semantic_model,
        _document_cache=DocumentEmbeddings(vault) if args.semantic_model is not None else None,
        _revision=revision,
    )
    query = args.query or ("" if cue_options and cmd != "draw" else input("Cue: "))
    if cmd == "recall":
        return model.recall(query, limit=args.limit, **cue_options)
    brief = model.brief(query, limit=args.limit, **cue_options)
    if cutoff is not None:
        brief["known_before"] = _instant(cutoff).isoformat()
    if cmd == "draw":
        if args.output.exists():
            raise FileExistsError(args.output)
        if args.flux_model:
            from .generation import generate_flux

            image = generate_flux(brief, args.flux_model, device=args.device, seed=args.seed)
        else:
            image = generate_scene(brief)
        with vault.guard_revision(revision):
            save_generated_png(image, args.output)
    return brief


def main(argv=None):
    args = parser().parse_args(argv)
    path = args.vault or default_vault()
    if args.command in {"withdraw", "reset-preferences", "replay-blocks"}:
        args.vault = path
    try:
        if args.command == "desktop":
            from .desktop import launch

            launch(path)
            return 0
        if args.command == "demo":
            from .demo import demonstration

            print(demonstration(args.directory))
            return 0
        if args.command == "aria-clock" and args.clock_action == "fit":
            from .aria_clock import fit_recording

            _print(fit_recording(args))
            return 0
        if args.password_stdin:
            password = sys.stdin.readline().rstrip("\r\n")
        else:
            password = getpass.getpass("Vault passphrase: ")
        if args.command == "init":
            if not args.password_stdin and password != getpass.getpass("Repeat passphrase: "):
                raise ValueError("Passphrases differ.")
            if args.vault is None:
                path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with Vault.create(path, password):
                print(path)
        else:
            with Vault.open(path, password) as vault:
                revision = (
                    vault.revision() if args.command in {"recall", "brief", "timeline"} else None
                )
                result = _unlocked(args, vault)
                if args.command == "journey" and "assistance" in result:
                    revision = result["assistance"]["revision"]
                if args.command == "remind":
                    revision = result.get("revision")
                if args.command == "contrast":
                    if args.key_file is not None:
                        _print({"trial_id": result["trial_id"], "status": "saved"})
                        return 0
                    revision = result["revision"]
                if (
                    args.command
                    in {
                        "withdraw",
                        "reset-preferences",
                        "review-preferences",
                        "aria-clock",
                        "replay-blocks",
                    }
                    and result["status"] == "preview"
                ):
                    revision = result["revision"]
                if revision:
                    with vault.guard_revision(revision):
                        _print(result)
                        sys.stdout.flush()
                else:
                    _print(result)
        return 0
    except (OSError, EOFError, ValueError, KeyError, wave.Error, RuntimeError) as exc:
        print(f"aitwin: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
