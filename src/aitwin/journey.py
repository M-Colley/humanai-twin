"""Run local sensory replay, owner review, contextual learning and guarded generation."""

import hashlib
import json
from pathlib import Path

from . import capture
from .episodes import ReviewSplit, review
from .images import save_generated_png
from .preferences import comparison, instant
from .replay_policy import overlaps_block
from .sensory_cue import SensoryCue
from .vault import ReplayOverlapError
from .workflow import LiveTwin


def replay(
    manifest, *, visual_memory=False, audio_memory=False, vision_model=None, speech_model=None
):
    """Stream a study's chronological JSON Lines manifest into unapproved memory drafts."""
    for _, draft in _indexed_replay(
        manifest,
        visual_memory=visual_memory,
        audio_memory=audio_memory,
        vision_model=vision_model,
        speech_model=speech_model,
    ):
        yield draft


def _indexed_replay(
    manifest, *, visual_memory, audio_memory, vision_model, speech_model, blocked=(), skipped=None
):
    manifest = Path(manifest).resolve()
    previous = None
    slot = -1
    with manifest.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            slot += 1
            if overlaps_block(blocked, slot, slot):
                skipped()
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict) or set(item) - {
                    "at",
                    "image",
                    "audio",
                    "note",
                    "tags",
                    "reaction",
                }:
                    raise ValueError(
                        "Expected at, image/audio/note, and optional tags or reaction."
                    )
                stamp = instant(item["at"])
                if not item["at"] or (previous and stamp < previous):
                    raise ValueError("Use nondecreasing timestamps with an explicit UTC offset.")
                previous = stamp
                paths = {}
                for name in ("image", "audio"):
                    if name in item:
                        path = (manifest.parent / item[name]).resolve()
                        if (
                            not path.is_relative_to(manifest.parent)
                            or Path(item[name]).is_absolute()
                        ):
                            raise ValueError(
                                "Media paths must be relative to the manifest directory."
                            )
                        paths[name] = path
                if len(paths) == 2:
                    draft = capture.encode_episode(
                        paths["image"],
                        paths["audio"],
                        vision_model=vision_model,
                        speech_model=speech_model,
                        visual_memory=visual_memory,
                        audio_memory=audio_memory,
                    )
                elif "image" in paths:
                    draft = capture.encode_image(
                        paths["image"], vision_model, visual_memory=visual_memory
                    )
                elif "audio" in paths:
                    draft = capture.encode_audio(
                        paths["audio"], speech_model, audio_memory=audio_memory
                    )
                else:
                    draft = capture.observation(item["note"])
                if paths and "note" in item:
                    draft["description"] += "\nOwner note: " + item["note"]
                draft.pop("schema_version")
                draft.update(
                    occurred_at=stamp.isoformat(),
                    tags=item.get("tags", []),
                    reaction=item.get("reaction", "unspecified"),
                )
                yield slot, capture.observation(**draft)
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise ValueError(f"Manifest line {n}: {exc}") from exc


def review_manifest(
    vault,
    manifest,
    stream,
    *,
    uses=(),
    visual_memory=False,
    audio_memory=False,
    vision_model=None,
    speech_model=None,
    max_gap_seconds=30,
    semantic_model=None,
):
    if not isinstance(stream, str) or not stream.strip() or len(stream) > 200:
        raise ValueError("Give this recording a stable stream name of 1 to 200 characters.")
    if vault.format_version < 2:
        raise ValueError("Replay needs a version 2 vault. Use migrate to make a copy first.")
    counts = {"added": 0, "already_present": 0, "replay_blocked": 0}

    stream_digest = hashlib.sha256(stream.encode("utf-8")).hexdigest()
    blocked = vault.replay_block_ranges(stream_digest)

    def disclose(action):
        with vault.guard_replay_blocks(stream_digest, blocked):
            return action()

    def skipped():
        counts["replay_blocked"] += 1

    def save(edited, original):
        episode = original["features"]["episode"]
        # Stream name + schedule locations identify a segment of an immutable acquisition.
        # Owner edits, on-disk filenames, and time of review do not change its identity.
        key = json.dumps(
            [
                stream,
                original["occurred_at"],
                episode["last_sample_at"],
                episode["first_slot"],
                episode["last_slot"],
            ],
            ensure_ascii=False,
        )
        source_span = (stream_digest, episode["first_slot"], episode["last_slot"])
        try:
            uid, created = vault.add_once(
                edited,
                ingest_key=hashlib.sha256(key.encode()).hexdigest(),
                source_span=source_span,
            )
        except ReplayOverlapError as conflict:
            return ReviewSplit(conflict.cuts, str(conflict))
        if not created:
            print(
                f"These slots already belong to {uid}. Its saved description and permissions were preserved."
            )
        counts["added" if created else "already_present"] += 1
        return uid

    drafts = _indexed_replay(
        manifest,
        visual_memory=visual_memory,
        audio_memory=audio_memory,
        vision_model=vision_model,
        speech_model=speech_model,
        blocked=blocked,
        skipped=skipped,
    )
    result = review(
        drafts,
        vault,
        default_uses=uses,
        max_gap_seconds=max_gap_seconds,
        semantic_model=semantic_model,
        save=save,
        disclose=disclose,
        indexed=True,
    )
    return {**result, **counts}


def image_prompt(brief):
    """Give neural generation a neutral request for a media-only creation brief."""
    query = brief.get("query")
    if isinstance(query, str) and not query.strip() and brief.get("cue_modalities"):
        return "Create a scene grounded in the selected experiences."
    return query


def export(live, brief, path, *, seed=0, size=512, neural_model=None, device="cpu"):
    """Publish only if the vault revision still matches after the full inference time."""
    twin = live.current()
    before = twin.before.isoformat() if twin.before is not None else None
    known_before = twin.known_before.isoformat() if twin.known_before is not None else None
    if (
        brief.get("purpose") != "create"
        or not brief["revision"]
        or brief["revision"] != twin.revision
        or brief.get("before") != before
        or brief.get("known_before") != known_before
    ):
        raise ValueError("The vault or activity changed. Review a new creation brief.")
    if neural_model:
        from .neural import generate_neural

        image, trace = generate_neural(
            {**brief, "query": image_prompt(brief)},
            list(twin.records.values()),
            neural_model,
            weights=brief["weights"],
            seed=seed,
            size=size,
            device=device,
        )
    else:
        from .visual_memory import render_visual

        image, trace = render_visual(
            twin.records.values(),
            brief["evidence_ids"],
            weights=brief["weights"],
            seed=seed,
            size=size,
        )
    with live.vault.guard_revision(brief["revision"]):
        save_generated_png(image, path)
    if "preference_reset" in brief:
        trace["preference_reset"] = brief["preference_reset"]
    if before is not None:
        trace["before"] = before
    if known_before is not None:
        trace["known_before"] = known_before
    if "cue_modalities" in brief:
        trace["cue_modalities"] = brief["cue_modalities"]
    return trace


def add_arguments(parser):
    parser.add_argument("query", nargs="?", help="describe the intended task")
    parser.add_argument("--cue-image", type=Path, help="local image used as a private cue")
    parser.add_argument(
        "--cue-audio", type=Path, help="local mono PCM16 WAV used as a private cue"
    )
    parser.add_argument(
        "--context", required=True, help="activity in which this feedback applies"
    )
    parser.add_argument("--purpose", default="create", choices=["recall", "create"])
    parser.add_argument(
        "--manifest", type=Path, help="review chronological local media before assistance"
    )
    parser.add_argument("--stream", help="stable name of this immutable recording")
    parser.add_argument("--use", action="append", choices=capture.USES, default=[])
    parser.add_argument(
        "--visual-memory", action="store_true", help="propose spatial statistics during replay"
    )
    parser.add_argument("--vision-model", type=Path)
    parser.add_argument("--speech-model", type=Path)
    parser.add_argument(
        "--audio-memory",
        action="store_true",
        help="propose broad sound-band energy during replay",
    )
    parser.add_argument("--semantic-model", type=Path)
    parser.add_argument("--max-gap-seconds", type=float, default=30)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--teach", action="store_true", help="compare two source experiences")
    parser.add_argument("--before", help="fit on earlier events and decisions only")
    parser.add_argument(
        "--known-before", help="use retained versions approved before this ISO 8601 time"
    )
    parser.add_argument(
        "--around-seconds",
        type=int,
        help="show the nearest permitted observations before and after each recalled event",
    )
    parser.add_argument(
        "--group-repeats-within",
        type=int,
        metavar="SECONDS",
        help="show one representative for similar nearby recall observations",
    )
    parser.add_argument("--output", type=Path, help="export an evidence-conditioned PNG")
    parser.add_argument(
        "--klein-model", type=Path, help="render a semantic image with local Klein weights"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--size", type=int, default=512)


def run(args, vault):
    known_before = getattr(args, "known_before", None)
    if args.audio_memory and not args.manifest:
        raise ValueError("--audio-memory requires a replay manifest with audio.")
    if args.output and args.purpose != "create":
        raise ValueError("Image export needs creation permission.")
    if (args.before is not None or known_before is not None) and args.teach:
        raise ValueError("Use a current activity when recording feedback.")
    before = instant(args.before).isoformat() if args.before is not None else None
    if known_before is not None:
        known_before = instant(known_before).isoformat()
    repeat_within = getattr(args, "group_repeats_within", None)
    if repeat_within is not None:
        from .recall_groups import check_repeat_window

        if args.purpose != "recall":
            raise ValueError("Grouping nearby repeats requires recall permission.")
        check_repeat_window(repeat_within)
    if args.klein_model and not args.output:
        raise ValueError("Choose an output path for local neural generation.")
    if args.output and args.output.exists():
        raise FileExistsError(args.output)
    image = getattr(args, "cue_image", None)
    audio = getattr(args, "cue_audio", None)
    cue = SensoryCue.from_files(image=image, audio=audio) if image or audio else None
    report = {}
    if args.manifest:
        report["review"] = review_manifest(
            vault,
            args.manifest,
            args.stream,
            uses=args.use,
            visual_memory=args.visual_memory,
            audio_memory=args.audio_memory,
            vision_model=args.vision_model,
            speech_model=args.speech_model,
            max_gap_seconds=args.max_gap_seconds,
            semantic_model=args.semantic_model,
        )
        if report["review"]["quit"]:
            return report
    query = args.query or ("" if cue is not None else input("What would you like help with? "))
    live = LiveTwin(
        vault, before=before, known_before=known_before, semantic_model=args.semantic_model
    )

    def suggest():
        return live.current().assist(
            query,
            args.context,
            purpose=args.purpose,
            limit=args.limit,
            visual=bool(args.output) and not args.klein_model,
            require_guide=bool(args.klein_model),
            around_seconds=args.around_seconds,
            repeat_within_seconds=repeat_within,
            cue=cue,
        )

    brief = suggest()
    if args.teach and brief["alternatives"]:
        with vault.guard_revision(brief["revision"]):
            for i, alt in enumerate(brief["alternatives"], 1):
                print(f"{i}. {alt['occurred_at']}  {alt['description']} [{alt['source']['id']}]")
                if alt.get("appearance"):
                    print(alt["appearance"])
                if alt.get("sound"):
                    print(alt["sound"])
        choice = input(f"For {args.context}, prefer source 1 or 2? Enter skips. ").strip()
        if choice in ("1", "2"):
            winner = brief["alternatives"][int(choice) - 1]["source"]["id"]
            report["comparison"] = comparison(vault, brief, winner)
            brief = suggest()
        elif choice:
            raise ValueError("Choose 1, 2, or Enter.")
    report["assistance"] = brief
    if args.output:
        report["generation"] = export(
            live,
            brief,
            args.output,
            seed=args.seed,
            size=args.size,
            neural_model=args.klein_model,
            device=args.device,
        )
    return report
