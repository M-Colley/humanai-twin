"""Run bounded Aria callback capture in the existing supervised field worker."""

from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from . import aria, capture
from .episodes import ReviewSkipped, ReviewSplit
from .replay_policy import overlaps_block
from .vault import ReplayOverlapError
from .visual_memory import GAZE_VISUAL_MEMORY

if TYPE_CHECKING:
    from .aria_clock import ClockAlignment

_NS = 1_000_000_000


@dataclass(frozen=True)
class AriaSource:
    replay: Path | None = None
    speed: float = 1.0
    serial: str | None = None
    profile: str | None = None
    cert_name: str | None = None
    channel: int = 0
    rate: int = 48_000
    anchor: datetime | None = None
    anchor_ns: int | None = None
    alignment: ClockAlignment | None = None
    replay_stamp: tuple[tuple[int, int, int, int, int | None], ...] | None = None
    replay_blocks: tuple[tuple[int, int], ...] = ()
    gaze_memory: bool = False


def add_arguments(parser):
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument(
        "--aria-replay", type=Path, help="play a local Gen 2 VRS through callbacks"
    )
    devices.add_argument("--aria-serial", help="serial of a paired Gen 2 device attached by USB")
    parser.add_argument("--aria-profile", help="profile with RGB and microphone streams")
    parser.add_argument("--aria-cert-name", help="name of an existing SDK streaming certificate")
    parser.add_argument("--aria-channel", type=int, help="zero-based microphone channel")
    parser.add_argument(
        "--aria-rate", type=int, help="microphone sample rate in the selected profile"
    )
    parser.add_argument("--aria-replay-speed", type=float, choices=(0, 1))
    parser.add_argument(
        "--aria-gaze-memory", action="store_true", help="propose appearance around Aria gaze"
    )
    clock = parser.add_mutually_exclusive_group()
    clock.add_argument("--aria-first-frame-at", help="known wall time with UTC offset")
    clock.add_argument(
        "--aria-clock-alignment", type=Path, help="measured clock alignment for Aria replay"
    )
    parser.add_argument(
        "--aria-anchor-device-ns", type=int, help="device time of the live wall anchor"
    )


def source_from_args(args):
    names = (
        "aria_replay",
        "aria_serial",
        "aria_profile",
        "aria_cert_name",
        "aria_channel",
        "aria_rate",
        "aria_replay_speed",
        "aria_first_frame_at",
        "aria_anchor_device_ns",
        "aria_clock_alignment",
    )
    configured = tuple(getattr(args, name, None) for name in names)
    gaze_memory = getattr(args, "aria_gaze_memory", False)
    if not gaze_memory and all(value is None for value in configured):
        return None
    replay, serial, profile, cert, channel, rate, speed, origin, device_ns, clock_path = (
        configured
    )
    if (serial is None) == (replay is None):
        raise ValueError("Select --aria-serial or --aria-replay for Aria capture.")
    if args.mode != "paired":
        raise ValueError("Aria capture requires --mode paired.")
    if getattr(args, "recover_devices", False):
        raise ValueError("Start a new Aria session when the selected source needs reopening.")
    if args.camera_index != 0 or args.microphone_index is not None:
        raise ValueError(
            "Select Aria sensors with --aria-serial, --aria-profile and --aria-channel."
        )
    if channel is not None and not 0 <= channel < 255:
        raise ValueError("Choose a nonnegative Aria channel index below 255.")
    if rate is None or not 8000 <= rate <= 48000:
        raise ValueError(
            "Supply the selected Aria profile's sample rate with --aria-rate (8000 to 48000 Hz)."
        )
    anchor = datetime.fromisoformat(origin) if origin is not None else None
    if anchor is not None:
        if anchor.utcoffset() is None:
            raise ValueError("Include a UTC offset in the Aria wall-clock anchor.")
        anchor = anchor.astimezone(UTC)
    alignment = None
    if replay is not None:
        if profile is not None or cert is not None or device_ns is not None:
            raise ValueError(
                "Set the recording's first RGB time for replay. Live controls use --aria-serial."
            )
        if (anchor is None) == (clock_path is None):
            raise ValueError(
                "Use --aria-first-frame-at or --aria-clock-alignment for the recording."
            )
        replay = replay.resolve(strict=True)
        if clock_path is not None:
            from .aria_clock import load_alignment

            alignment = load_alignment(clock_path)
    else:
        if clock_path is not None:
            raise ValueError("--aria-clock-alignment requires --aria-replay.")
        if not serial or not profile or not cert or speed is not None:
            raise ValueError(
                "Live Aria capture requires its serial, profile and existing certificate name."
            )
        if (anchor is None) != (device_ns is None) or (
            device_ns is not None and not 0 <= device_ns < 2**63
        ):
            raise ValueError("Supply both the live UTC anchor and its nonnegative device time.")
    return AriaSource(
        replay,
        speed if speed is not None else 1.0,
        serial,
        profile,
        cert,
        channel or 0,
        rate,
        anchor,
        device_ns,
        alignment,
        gaze_memory=gaze_memory,
    )


def _clock_basis(source):
    if source.replay is not None:
        return "recording_rgb_anchor"
    if source.anchor is not None:
        return "explicit_device_anchor"
    return "first_rgb_host_receipt"


def _encode_pair(plan, pair, occurred_at, first_ns):
    with io.BytesIO() as rgb, io.BytesIO() as sound:
        with Image.fromarray(pair.rgb) as image:
            image.save(rgb, format="PPM")
        with wave.open(sound, "wb") as wav:
            wav.setparams((1, 2, plan.aria.rate, 0, "NONE", "not compressed"))
            wav.writeframes(pair.pcm16)
        rgb.seek(0)
        sound.seek(0)
        draft = capture.encode_episode(
            rgb,
            sound,
            vision_model=plan.vision_model,
            speech_model=plan.speech_model,
            visual_memory=plan.visual_memory,
            audio_memory=plan.audio_memory,
        )
    draft["features"].update(
        rgb_offset_ns=pair.rgb_ns - first_ns,
        audio_offset_ns=pair.audio_first_ns - first_ns,
        audio_last_offset_ns=pair.audio_last_ns - first_ns,
        audio_channel=plan.aria.channel,
        audio_status="complete",
    )
    draft["encoder"] = "aria-rgb-mic+" + draft["encoder"]
    draft["occurred_at"] = occurred_at.isoformat()
    draft["uses"] = []
    return draft


def sample_slots(plan, emit, stop):
    """Select device-time slots and send only encoded observations to the supervisor."""
    from .aria_buffer import CallbackBuffer
    from .aria_gaze import CallbackGaze
    from .aria_stream import open_source

    source = plan.aria
    # Load local encoders before starting either replay or the physical stream.
    if plan.vision_model:
        capture._classifier(Path(plan.vision_model).resolve())
    if plan.speech_model:
        capture._speech(Path(plan.speech_model).resolve())
    if plan.audio_memory or (plan.speech_model and source.rate != 16000):
        import_module("scipy.signal")
    if stop.is_set():
        return "participant stopped"
    require_replay_source(source)
    buffer = CallbackBuffer(clip_seconds=plan.clip, channel=source.channel, rate=source.rate)
    gaze = CallbackGaze(plan.clip) if source.gaze_memory else None
    try:
        with open_source(
            source,
            on_rgb=buffer.on_rgb,
            on_audio=buffer.on_audio,
            stop=stop,
            status=lambda state: emit(("aria_status", state)),
            gaze=gaze,
        ) as stream:
            try:
                return _consume(plan, emit, stop, stream, buffer, gaze=gaze)
            finally:
                buffer.close()
                if gaze is not None:
                    gaze.close()
    finally:
        buffer.close()
        if gaze is not None:
            gaze.close()


def _consume(plan, emit, stop, stream, buffer, *, gaze=None):
    source = plan.aria
    start = time.perf_counter()
    stop_at = start + plan.duration
    emit(("ready", start))
    initial = buffer.first_rgb(stop, stop_at, finished=stream.finished)
    if initial is None:
        return "Aria source supplied no RGB frame"
    first_ns, arrival = initial
    first_host_s = getattr(buffer, "first_rgb_host_s", None) if source.replay is None else None
    if source.replay is not None:
        first_ns = stream.first_rgb_ns
        origin, clock_ns = source.anchor, first_ns
    elif source.anchor is not None:
        origin, clock_ns = source.anchor, source.anchor_ns
    else:
        origin, clock_ns = arrival, first_ns

    pending = None
    for index, offset in enumerate(plan.offsets()):
        if stop.is_set():
            break
        target = first_ns + round(offset * _NS)
        end = first_ns + round(min(offset + plan.interval, plan.duration) * _NS)
        emit(("slot", index, {"status": "started"}))
        pair, ready_host_s = pending if pending is not None else (None, None)
        pending = None
        if pair is None or pair.rgb_ns < target:
            pair = buffer.sample(stop, stop_at, not_before=target, finished=stream.finished)
            ready_host_s = time.perf_counter()
        if pair is None:
            reason = (
                "Aria source ended before a complete pair"
                if stream.finished()
                else "Aria capture deadline"
            )
            emit(("slot", index, {"status": "missed", "reason": reason}))
            return reason
        if pair.audio_last_ns >= end:
            if pair.rgb_ns >= end:
                pending = (pair, ready_host_s)
            emit(
                (
                    "slot",
                    index,
                    {"status": "missed", "reason": "Complete clip outside scheduled slot"},
                )
            )
            continue
        rgb_offset = pair.rgb_ns - first_ns
        audio_last_offset = pair.audio_last_ns - first_ns
        if overlaps_block(source.replay_blocks, rgb_offset, audio_last_offset):
            emit(("slot", index, {"status": "replay_blocked"}))
            del pair
            continue
        if source.alignment is None:
            occurred_at = origin + timedelta(microseconds=(pair.rgb_ns - clock_ns) // 1000)
            timing_features = {"aria_wall_time_basis": _clock_basis(source)}
        else:
            try:
                estimate = source.alignment.estimate(rgb_offset, audio_last_offset)
            except ValueError as exc:
                reason = f"Aria clock alignment could not cover the selected clip. {exc}"
                emit(("slot", index, {"status": "missed", "reason": reason}))
                return reason
            occurred_at, timing_features = estimate.occurred_at, estimate.features()
        descriptor = None
        if gaze is not None:
            descriptor = gaze.describe(pair.rgb, pair.rgb_ns, pair.audio_last_ns, stop, stop_at)
        if stop.is_set():
            break
        draft = _encode_pair(plan, pair, occurred_at, first_ns)
        if descriptor is not None:
            draft["features"][GAZE_VISUAL_MEMORY] = descriptor
        draft["features"].update(timing_features)
        if stop.is_set():
            break
        clip_start = (pair.rgb_ns - clock_ns) // 1000
        clip_end = (pair.audio_last_ns - clock_ns + 999) // 1000
        timing = {
            "status": "completed",
            "rgb_offset_ns": rgb_offset,
            "audio_last_offset_ns": audio_last_offset,
            "aria_clip_start_us": clip_start,
            "aria_clip_end_us": clip_end,
            "encoded_s": time.perf_counter() - start,
        }
        if first_host_s is not None and pair.rgb_received_host_s is not None:
            window_start = max(first_host_s + offset, pair.rgb_received_host_s)
            window_end = min(stop_at, first_host_s + min(offset + plan.interval, plan.duration))
            if window_start < window_end and ready_host_s < window_end:
                timing["_reaction_window"] = (window_start, window_end)
        emit(("draft", index, timing, draft))
        del pair, draft
    return "participant stopped" if stop.is_set() else "finished schedule"


def prepare_replay(source, vault):
    if source.replay is None:
        return None
    if vault.format_version < 2:
        raise ValueError("Aria replay needs a version 2 vault. Use migrate to make a copy first.")
    return identify_replay(source)


def identify_replay(source, *, check=None):
    """Authenticate the local source without accessing the owner's vault."""
    if source is None or source.replay is None:
        return None
    identity, stamp = aria._source_identity(source.replay, check=check)
    if source.alignment is not None:
        source.alignment.require_source(identity)
    return identity, stamp


def require_replay_source(source):
    if source.replay_stamp is not None:
        aria._require_same_source(source.replay, source.replay_stamp)


def review_options(source, vault, report, replay_identity, *, grouped=False, notify=print):
    """Prepare and save the selected capture span through Aria review."""
    slots = report["slots"]
    by_offset = {
        slot["rgb_offset_ns"]: i for i, slot in enumerate(slots) if slot["status"] == "completed"
    }

    def capture_span(original):
        features = original["features"]
        if episode := features.get("episode"):
            left, right = episode["first_slot"], episode["last_slot"]
        else:
            left = right = by_offset[features["rgb_offset_ns"]]
        first_slot = slots[left]
        last_slot = max(slots[left : right + 1], key=lambda slot: slot["audio_last_offset_ns"])
        return left, right, first_slot, last_slot

    def prepare(draft, original):
        _, _, first_slot, last_slot = capture_span(original)
        return aria._apply_clock_timing(
            draft,
            source.alignment,
            first_slot["rgb_offset_ns"],
            last_slot["audio_last_offset_ns"],
        )

    def save(edited, original):
        left, right, first_slot, last_slot = capture_span(original)
        first, last = first_slot["rgb_offset_ns"], last_slot["audio_last_offset_ns"]
        if source.alignment is None:
            edited["features"]["aria_coverage_us"] = (
                last_slot["aria_clip_end_us"] - first_slot["aria_clip_start_us"]
            )
            edited["features"]["aria_wall_time_basis"] = _clock_basis(source)
        else:
            aria._apply_clock_timing(edited, source.alignment, first, last)
        if replay_identity is None:
            return vault.add(edited)
        identity, stamp = replay_identity
        try:
            uid, stored = aria._save_capture_span(
                vault, source.replay, identity, stamp, edited, first, last
            )
        except ReplayOverlapError as exc:
            cuts = {
                next(
                    (i for i in range(left + 1, right + 1) if slots[i]["rgb_offset_ns"] >= bound),
                    None,
                )
                for bound in exc.cuts
            } - {None}
            if cuts:
                return ReviewSplit(
                    tuple(sorted(cuts)), "This episode crosses previously approved Aria ranges."
                )
            return ReviewSkipped("The clip crosses a previously approved Aria range.")
        if not stored and notify is not None:
            notify(f"Earlier approval for this range is stored at {uid}.")
        return uid

    options = {"save": save, "prepare": prepare if source.alignment is not None else None}
    if replay_identity is not None:
        identity, _ = replay_identity
        options["disclose"] = aria._replay_disclosure(vault, identity, source.replay_blocks)
        if grouped and source.replay_blocks:
            windows = (
                (index, slot["rgb_offset_ns"], slot["audio_last_offset_ns"])
                for index, slot in enumerate(slots)
                if slot["status"] == "completed"
            )
            options["cuts"] = aria._replay_cuts(source.replay_blocks, windows)
    return options
