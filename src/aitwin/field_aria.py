"""Run bounded Aria callback capture in the existing supervised field worker."""

from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib import import_module
from pathlib import Path

from PIL import Image

from . import aria, capture
from .episodes import ReviewSkipped, ReviewSplit
from .vault import ReplayOverlapError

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
    parser.add_argument("--aria-first-frame-at", help="known wall time with UTC offset")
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
    )
    replay, serial, profile, cert, channel, rate, speed, origin, device_ns = (
        getattr(args, name, None) for name in names
    )
    if all(
        value is None
        for value in (replay, serial, profile, cert, channel, rate, speed, origin, device_ns)
    ):
        return None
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
    if replay is not None:
        if profile is not None or cert is not None or device_ns is not None:
            raise ValueError(
                "Set the recording's first RGB time for replay. Live controls use --aria-serial."
            )
        if anchor is None:
            raise ValueError(
                "Supply the recording's first RGB wall time with --aria-first-frame-at."
            )
        replay = replay.resolve(strict=True)
    else:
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
    )


def _encode_pair(plan, pair, origin, clock_ns, first_ns, clock_kind):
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
        aria_wall_time_basis=clock_kind,
    )
    draft["encoder"] = "aria-rgb-mic+" + draft["encoder"]
    draft["occurred_at"] = (
        origin + timedelta(microseconds=(pair.rgb_ns - clock_ns) // 1000)
    ).isoformat()
    draft["uses"] = []
    return draft


def sample_slots(plan, emit, stop):
    """Select device-time slots and send only encoded observations to the supervisor."""
    from .aria_buffer import CallbackBuffer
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
    buffer = CallbackBuffer(clip_seconds=plan.clip, channel=source.channel, rate=source.rate)
    try:
        with open_source(
            source,
            on_rgb=buffer.on_rgb,
            on_audio=buffer.on_audio,
            stop=stop,
            status=lambda state: emit(("aria_status", state)),
        ) as stream:
            try:
                return _consume(plan, emit, stop, stream, buffer)
            finally:
                buffer.close()
    finally:
        buffer.close()


def _consume(plan, emit, stop, stream, buffer):
    source = plan.aria
    start = time.perf_counter()
    stop_at = start + plan.duration
    emit(("ready", start))
    initial = buffer.first_rgb(stop, stop_at, finished=stream.finished)
    if initial is None:
        return "Aria source supplied no RGB frame"
    first_ns, arrival = initial
    if source.replay is not None:
        first_ns = stream.first_rgb_ns
        origin, clock_ns, clock_kind = source.anchor, first_ns, "recording_rgb_anchor"
    elif source.anchor is not None:
        origin, clock_ns, clock_kind = source.anchor, source.anchor_ns, "explicit_device_anchor"
    else:
        origin, clock_ns, clock_kind = arrival, first_ns, "first_rgb_host_receipt"

    pending = None
    for index, offset in enumerate(plan.offsets()):
        if stop.is_set():
            break
        target = first_ns + round(offset * _NS)
        end = first_ns + round(min(offset + plan.interval, plan.duration) * _NS)
        emit(("slot", index, {"status": "started"}))
        pair = pending
        pending = None
        if pair is None or pair.rgb_ns < target:
            pair = buffer.sample(stop, stop_at, not_before=target, finished=stream.finished)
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
                pending = pair
            emit(
                (
                    "slot",
                    index,
                    {"status": "missed", "reason": "Complete clip outside scheduled slot"},
                )
            )
            continue
        draft = _encode_pair(plan, pair, origin, clock_ns, first_ns, clock_kind)
        if stop.is_set():
            break
        clip_start = (pair.rgb_ns - clock_ns) // 1000
        clip_end = (pair.audio_last_ns - clock_ns + 999) // 1000
        timing = {
            "status": "completed",
            "rgb_offset_ns": pair.rgb_ns - first_ns,
            "audio_last_offset_ns": pair.audio_last_ns - first_ns,
            "aria_clip_start_us": clip_start,
            "aria_clip_end_us": clip_end,
            "encoded_s": time.perf_counter() - start,
        }
        emit(("draft", index, timing, draft))
        del pair, draft
    return "participant stopped" if stop.is_set() else "finished schedule"


def prepare_replay(source, vault):
    if source.replay is None:
        return None
    if vault.format_version < 2:
        raise ValueError("Aria replay needs a version 2 vault. Use migrate to make a copy first.")
    return aria._source_identity(source.replay)


def approval(source, vault, report, replay_identity):
    """Persist exact coverage even when the owner clears descriptive features."""
    slots = report["slots"]
    by_offset = {
        slot["rgb_offset_ns"]: i for i, slot in enumerate(slots) if slot["status"] == "completed"
    }

    def save(edited, original):
        features = original["features"]
        if episode := features.get("episode"):
            left, right = episode["first_slot"], episode["last_slot"]
        else:
            left = right = by_offset[features["rgb_offset_ns"]]
        first_slot = slots[left]
        last_slot = max(slots[left : right + 1], key=lambda slot: slot["audio_last_offset_ns"])
        edited["features"]["aria_coverage_us"] = (
            last_slot["aria_clip_end_us"] - first_slot["aria_clip_start_us"]
        )
        edited["features"]["aria_wall_time_basis"] = features["aria_wall_time_basis"]
        if replay_identity is None:
            return vault.add(edited)
        identity, stamp = replay_identity
        first, last = first_slot["rgb_offset_ns"], last_slot["audio_last_offset_ns"]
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
        if not stored:
            print(f"Earlier approval for this range is stored at {uid}.")
        return uid

    return save
