"""Import reviewed RGB frames and optional timestamp-aligned microphone clips."""

from __future__ import annotations

import io
import os
import wave
from contextlib import closing, nullcontext
from datetime import UTC, datetime, timedelta
from hashlib import file_digest, sha256
from itertools import count, pairwise
from pathlib import Path

import numpy as np
from PIL import Image

from .aria_gaze import LOOKAHEAD_NS, RecordedGaze
from .aria_range import coverage_microseconds, replay_key
from .capture import MAX_PIXELS, USES, encode_episode, encode_image
from .episodes import ReviewSkipped, ReviewSplit, review
from .replay_policy import overlaps_block
from .vault import ReplayOverlapError
from .visual_memory import GAZE_VISUAL_MEMORY

_SOURCE_DOMAIN = b"aitwin/aria-vrs/device-clock/v1\x00"
_SOURCE_CHANGED = (
    "The Aria recording changed during review. Reopen the completed recording to continue."
)
# VRS AudioSampleFormat enum values for signed 16-bit and signed 32-bit little endian.
_S16_LE, _S32_LE = 5, 13


def _source_stamp(info):
    # Windows path and handle stats can report different ctime values for the same file.
    change_time = None if os.name == "nt" else info.st_ctime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, change_time


def _source_chunks(path):
    """Follow the VRS reader's contiguous local part naming convention."""
    yield path
    prefix = path.name[:-1] if path.name.endswith("_0") else path.name + "_"
    for number in count(1):
        chunk = path.with_name(f"{prefix}{number}")
        if not chunk.is_file():
            return
        yield chunk


def _require_same_source(path, stamp):
    try:
        current = tuple(_source_stamp(chunk.stat()) for chunk in _source_chunks(path))
    except FileNotFoundError as exc:
        raise ValueError(_SOURCE_CHANGED) from exc
    if current != stamp:
        raise ValueError(_SOURCE_CHANGED)


def _source_identity(path, *, check=None):
    if not path.is_file():
        raise FileNotFoundError(path)
    identity = sha256(_SOURCE_DOMAIN)
    stamps = []
    for chunk in _source_chunks(path):
        with chunk.open("rb") as source:
            before = _source_stamp(os.fstat(source.fileno()))
            if check is None:
                file_digest(source, lambda: identity)
            else:
                for chunk_bytes in iter(lambda: source.read(1 << 20), b""):
                    check()
                    identity.update(chunk_bytes)
            if _source_stamp(os.fstat(source.fileno())) != before:
                raise ValueError(_SOURCE_CHANGED)
            stamps.append(before)
    stamp = tuple(stamps)
    _require_same_source(path, stamp)
    return identity.digest(), stamp


def _sdk():
    try:
        from projectaria_tools.core import data_provider
        from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
    except (ImportError, OSError) as exc:
        raise ValueError(
            "Install a compatible local Project Aria Tools wheel (see docs/aria.md)."
        ) from exc
    return data_provider.create_vrs_data_provider, TimeDomain.DEVICE_TIME, TimeQueryOptions.AFTER


class _Microphone:
    """Read bounded PCM16 clips by the per-sample device times of the mic stream."""

    def __init__(self, provider, domain, after, channel):
        self.provider, self.domain, self.after = provider, domain, after
        self.stream = provider.get_stream_id_from_label("mic")
        self.count = provider.get_num_data(self.stream) if self.stream is not None else 0
        if self.count < 1:
            raise ValueError("This option requires a nonempty mic stream.")
        config = provider.get_audio_configuration(self.stream)
        self.channels, self.rate, self.channel = config.num_channels, config.sample_rate, channel
        if config.sample_format not in (_S16_LE, _S32_LE) or not 8000 <= self.rate <= 48000:
            raise ValueError(
                "Choose Aria audio with signed 16-bit or 32-bit samples at 8 to 48 kHz."
            )
        if type(channel) is not int or not 0 <= channel < self.channels:
            raise ValueError("Choose a microphone channel present in this recording.")
        self.shift = 16 if config.sample_format == _S32_LE else 0
        self.sample_limit = 1 << (15 + self.shift)
        if not self.shift:
            # The SDK recognizes Opus on its first decoded packet and prerolls later seeks.
            self.provider.get_audio_data_by_index(self.stream, 0)

    def clip(self, start, seconds, first_rgb):
        """Return an in-memory WAV and exact offsets, or a reason for missing coverage."""
        index = self.provider.get_index_by_time_ns(self.stream, start, self.domain, self.after)
        status = {"audio_status": "uncovered", "audio_channel": self.channel}
        if not 0 <= index < self.count:
            return None, status
        end = start + round(seconds * 1e9)
        period = 1e9 / self.rate
        first = previous = None
        pcm = bytearray()
        for i in range(index, self.count):
            chunk, metadata = self.provider.get_audio_data_by_index(self.stream, i)
            times = np.asarray(metadata.capture_timestamps_ns, dtype=np.int64)
            if times.ndim != 1 or not times.size or np.any(np.diff(times) <= 0):
                return None, status | {"audio_status": "discontinuous"}
            data = np.asarray(chunk.data)
            if not self.shift and data.size != len(times) * self.channels:
                # A block timestamp alone cannot establish which samples cover the window.
                return None, status | {"audio_status": "discontinuous"}
            left, right = np.searchsorted(times, (start, end))
            if left == right:
                if times[0] >= end:
                    break
                continue
            if metadata.audio_muted:
                return None, status | {"audio_status": "muted"}
            selected = times[left:right]
            if first is None:
                first = int(selected[0])
                if first - start > 1.5 * period:
                    return None, status
            if (
                previous is not None and not 0 < selected[0] - previous <= 1.5 * period
            ) or np.any(np.diff(selected) > 1.5 * period):
                return None, status | {"audio_status": "discontinuous"}
            previous = int(selected[-1])
            if (
                data.ndim != 1
                or data.size != len(times) * self.channels
                or data.dtype.kind != "i"
                or data.min() < -self.sample_limit
                or data.max() >= self.sample_limit
            ):
                raise ValueError("Invalid interleaved microphone block.")
            if not self.shift and getattr(chunk, "max_amplitude", None) != self.sample_limit - 1:
                raise ValueError("Project Aria Tools did not return decoded 16-bit audio.")
            mono = data.reshape(-1, self.channels)[left:right, self.channel]
            pcm.extend((mono >> self.shift).astype("<i2").tobytes())
            if len(pcm) > 2 * (round(seconds * self.rate) + 2):
                return None, status | {"audio_status": "discontinuous"}
            if right < len(times) or end - previous <= period:
                break
        if previous is None or end - previous > 1.5 * period:
            return None, status
        output = io.BytesIO()
        with wave.open(output, "wb") as handle:
            handle.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
            handle.writeframes(pcm)
        output.seek(0)
        return output, status | {
            "audio_status": "complete",
            "audio_offset_ns": first - first_rgb,
            "audio_last_offset_ns": previous - first_rgb,
        }


def frame_drafts(
    path,
    *,
    interval_seconds,
    first_frame_at=None,
    max_frames=10,
    offset_seconds=0,
    vision_model=None,
    visual_memory=False,
    audio_seconds=0,
    audio_channel=0,
    speech_model=None,
    audio_memory=False,
    gaze_memory=False,
    _alignment=None,
    _replay_blocks=(),
):
    """Yield RGB drafts using an explicit first-frame time or checked alignment."""
    if (first_frame_at is None) == (_alignment is None):
        raise ValueError("Supply the first RGB frame time or one recording clock alignment.")
    if first_frame_at is not None:
        origin = datetime.fromisoformat(first_frame_at)
        if origin.utcoffset() is None:
            raise ValueError("The first RGB frame time requires an explicit UTC offset.")
        origin = origin.astimezone(UTC)
    max_seconds = (2**63 - 1) / 1_000_000_000
    if not 1e-9 <= interval_seconds <= max_seconds:
        raise ValueError("Choose a positive interval representable in device-clock nanoseconds.")
    if not 0 <= offset_seconds <= max_seconds:
        raise ValueError("Choose a nonnegative offset representable in device-clock nanoseconds.")
    if type(max_frames) is not int or not 1 <= max_frames <= 120:
        raise ValueError("Choose between 1 and 120 frames per import.")
    if audio_seconds and not 0.001 <= audio_seconds <= min(30, interval_seconds):
        raise ValueError(
            "Use a clip of 1 ms to 30 seconds that fits inside the sampling interval."
        )
    if (audio_channel or speech_model or audio_memory) and not audio_seconds:
        raise ValueError("Select --audio-seconds to enable the microphone stream.")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    create_provider, device_time, after = _sdk()
    try:
        provider = create_provider(str(path.resolve()))
    except RuntimeError as exc:
        raise ValueError(
            "Project Aria Tools could not open this recording. "
            f"Check the recording and reader compatibility (see docs/aria.md). {exc}"
        ) from exc
    if provider is None:
        raise ValueError("Project Aria Tools could not open this recording.")
    stream = provider.get_stream_id_from_label("camera-rgb")
    if stream is None or provider.get_num_data(stream) < 1:
        raise ValueError("The recording needs a nonempty camera-rgb stream.")
    mic = _Microphone(provider, device_time, after, audio_channel) if audio_seconds else None
    gaze = RecordedGaze(provider, device_time, after) if gaze_memory else None
    first = provider.get_first_time_ns(stream, device_time)
    last = provider.get_last_time_ns(stream, device_time)
    step = round(interval_seconds * 1_000_000_000)
    target = first + round(offset_seconds * 1_000_000_000)
    for _ in range(max_frames):
        if target > last:
            return
        image, metadata = provider.get_image_data_by_time_ns(stream, target, device_time, after)
        actual = metadata.capture_timestamp_ns
        if not image.is_valid() or not target <= actual <= last:
            raise ValueError("Project Aria Tools returned an invalid RGB sample or capture time.")
        delta = actual - first
        target = actual + step
        clip, coverage = mic.clip(actual, audio_seconds, first) if mic else (None, {})
        source_end = coverage.get("audio_last_offset_ns", delta)
        if overlaps_block(_replay_blocks, delta, source_end):
            if clip is not None:
                clip.close()
            del image, metadata
            # Keep the original sample index without creating any observation descriptor.
            yield None
            continue
        with io.BytesIO() as buffer, clip if clip is not None else nullcontext():
            pixels = image.to_numpy_array()
            if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
                raise ValueError("Choose a recording with decoded 8-bit RGB camera frames.")
            if pixels.shape[0] * pixels.shape[1] > MAX_PIXELS:
                raise ValueError("Choose a recording with frames of at most 32 megapixels.")
            Image.fromarray(pixels).save(buffer, format="PPM")
            buffer.seek(0)
            if clip is None:
                draft = encode_image(buffer, vision_model, visual_memory=visual_memory)
            else:
                draft = encode_episode(
                    buffer,
                    clip,
                    vision_model=vision_model,
                    speech_model=speech_model,
                    visual_memory=visual_memory,
                    audio_memory=audio_memory,
                )
            if gaze is not None:
                gaze_end = actual + min(step - 1, LOOKAHEAD_NS)
                if not overlaps_block(_replay_blocks, delta, gaze_end - first):
                    descriptor = gaze.describe(pixels, actual, gaze_end)
                    if descriptor is not None:
                        draft["features"][GAZE_VISUAL_MEMORY] = descriptor
                        source_end = max(source_end, gaze_end - first)
        if _alignment is None:
            occurred_at = origin + timedelta(microseconds=delta // 1000)
        else:
            estimate = _alignment.estimate(delta, source_end)
            occurred_at = estimate.occurred_at
            coverage.update(estimate.features())
        draft["features"].update(coverage)
        draft["occurred_at"] = occurred_at.isoformat()
        draft["encoder"] = ("aria-rgb-mic+" if clip is not None else "aria-rgb+") + draft[
            "encoder"
        ]
        draft["features"]["rgb_offset_ns"] = delta
        draft["uses"] = []
        # Release the decoded image before handing a draft to a participant for review.
        del pixels, image, metadata
        yield draft


def add_arguments(parser):
    parser.add_argument("vrs", type=Path, help="local Aria recording with a camera-rgb stream")
    clock = parser.add_mutually_exclusive_group(required=True)
    clock.add_argument(
        "--first-frame-at", help="known wall time of the first RGB frame, with offset"
    )
    clock.add_argument(
        "--clock-alignment", type=Path, help="use a measured clock alignment for this recording"
    )
    parser.add_argument(
        "--interval-seconds", required=True, type=float, help="minimum RGB capture spacing"
    )
    parser.add_argument(
        "--offset-seconds", type=float, default=0, help="start after this many seconds"
    )
    parser.add_argument(
        "--max-frames", type=int, default=10, help="maximum drafts to review (1 to 120)"
    )
    parser.add_argument(
        "--episodes", action="store_true", help="review groups of similar camera samples"
    )
    parser.add_argument("--vision-model", type=Path, help="optional local image encoder folder")
    parser.add_argument(
        "--episode-text-model", type=Path, help="local MiniLM model for episode text"
    )
    parser.add_argument(
        "--audio-seconds",
        type=float,
        default=0,
        help="pair each RGB sample with a bounded device-time microphone clip",
    )
    parser.add_argument(
        "--audio-channel", type=int, default=0, help="zero-based microphone channel"
    )
    parser.add_argument("--speech-model", type=Path, help="optional local Vosk folder")
    parser.add_argument(
        "--audio-memory",
        action="store_true",
        help="propose broad sound-band energy for microphone clips",
    )
    parser.add_argument(
        "--visual-memory", action="store_true", help="propose a compact appearance descriptor"
    )
    parser.add_argument(
        "--gaze-memory",
        action="store_true",
        help="propose appearance around an on-device Gen 2 gaze estimate if available",
    )
    parser.add_argument(
        "--use",
        action="append",
        choices=USES,
        default=[],
        help="allow recall or creation on accepted drafts",
    )


def _save_capture_span(vault, source, identity, stamp, edited, first, last):
    """Revalidate an approved VRS range and reuse its durable identity across readers."""
    key = replay_key(identity, first, last).hex()
    _require_same_source(source, stamp)
    return vault.add_once(edited, ingest_key=key, source_span=(identity.hex(), first, last))


def _apply_clock_timing(draft, alignment, first, last):
    estimate = alignment.estimate(first, last)
    draft["occurred_at"] = estimate.occurred_at.isoformat()
    draft["features"].update(estimate.features())
    return f"Calibrated UTC capture end {estimate.ended_at.isoformat()} ±{estimate.uncertainty_us} µs"


def _replay_cuts(blocks, capture_slots):
    """Keep a group from spanning a protected gap between individually allowed samples."""
    return tuple(
        slot
        for (_, _, prior_end), (slot, start, _) in pairwise(capture_slots)
        if prior_end < start and overlaps_block(blocks, prior_end, start)
    )


def _replay_disclosure(vault, identity, blocks):
    def disclose(action):
        with vault.guard_replay_blocks(identity.hex(), blocks):
            return action()

    return disclose


def review_import(args, vault):
    """Show each complete derived descriptor and require explicit consent to store it."""
    if args.episode_text_model is not None and not args.episodes:
        raise ValueError("--episode-text-model requires --episodes.")
    if vault.format_version < 2:
        raise ValueError("Aria replay needs a version 2 vault. Use migrate to make a copy first.")
    source = Path(args.vrs).resolve(strict=True)
    identity, stamp = _source_identity(source)
    blocks = vault.replay_block_ranges(identity.hex())
    alignment = None
    if (path := getattr(args, "clock_alignment", None)) is not None:
        from .aria_clock import load_alignment

        alignment = load_alignment(path)
        alignment.require_source(identity)
    capture_slots, slots_by_rgb = {}, {}
    counts = {"added": 0, "already_present": 0, "overlap_skipped": 0, "replay_blocked": 0}
    gaze_memory = getattr(args, "gaze_memory", False)
    if gaze_memory:
        counts["gaze_proposed"] = 0
    drafts = frame_drafts(
        source,
        first_frame_at=args.first_frame_at,
        interval_seconds=args.interval_seconds,
        max_frames=args.max_frames,
        offset_seconds=args.offset_seconds,
        vision_model=args.vision_model,
        visual_memory=args.visual_memory,
        audio_seconds=args.audio_seconds,
        audio_channel=args.audio_channel,
        speech_model=args.speech_model,
        audio_memory=args.audio_memory,
        gaze_memory=gaze_memory,
        _alignment=alignment,
        _replay_blocks=blocks,
    )

    def tracked_drafts():
        _require_same_source(source, stamp)
        previous_rgb = -1
        for slot, draft in enumerate(drafts):
            _require_same_source(source, stamp)
            if draft is None:
                counts["replay_blocked"] += 1
                continue
            features = draft["features"]
            rgb = features["rgb_offset_ns"]
            end = (
                features["audio_last_offset_ns"]
                if features.get("audio_status") == "complete"
                else rgb
            )
            if (
                type(rgb) is not int
                or type(end) is not int
                or not 0 <= rgb <= end < 2**64
                or rgb <= previous_rgb
            ):
                raise ValueError("The recording returned inconsistent Aria capture offsets.")
            if gaze_memory and GAZE_VISUAL_MEMORY in features:
                end = max(
                    end, rgb + min(round(args.interval_seconds * 1_000_000_000) - 1, LOOKAHEAD_NS)
                )
                counts["gaze_proposed"] += 1
            capture_slots[slot] = (rgb, end)
            slots_by_rgb[rgb] = slot
            previous_rgb = rgb
            yield draft

    def capture_span(original):
        features = original["features"]
        if (episode := features.get("episode")) is not None:
            start_slot, end_slot = episode["first_slot"], episode["last_slot"]
        else:
            start_slot = end_slot = slots_by_rgb[features["rgb_offset_ns"]]
        first = capture_slots[start_slot][0]
        last = max(capture_slots[i][1] for i in range(start_slot, end_slot + 1))
        return start_slot, end_slot, first, last

    def prepare(draft, original):
        _, _, first, last = capture_span(original)
        return _apply_clock_timing(draft, alignment, first, last)

    def save(edited, original):
        # Use the original review metadata even when the owner clears all saved features.
        start_slot, end_slot, first, last = capture_span(original)
        if alignment is not None:
            _apply_clock_timing(edited, alignment, first, last)
        elif "episode" in original["features"] or last > first:
            edited["features"]["aria_coverage_us"] = coverage_microseconds(first, last)
        try:
            uid, created = _save_capture_span(vault, source, identity, stamp, edited, first, last)
        except ReplayOverlapError as exc:
            # A boundary between RGB samples maps to the next sample in this review.
            boundaries = {
                next(
                    (
                        i
                        for i in range(start_slot + 1, end_slot + 1)
                        if capture_slots[i][0] >= cut
                    ),
                    None,
                )
                for cut in exc.cuts
            }
            cuts = tuple(sorted(boundaries - {None}))
            if cuts:
                return ReviewSplit(cuts, "This episode crosses previously approved Aria ranges.")
            counts["overlap_skipped"] += 1
            return ReviewSkipped(
                "This sample crosses a previously approved Aria range. Use a shorter or disabled "
                "audio window, turn off gaze sampling, or use a later offset to review unused material."
                if gaze_memory
                else "This sample crosses a previously approved Aria range. Use a shorter or disabled "
                "audio window, or a later offset, to review unused material."
            )
        if not created:
            print(
                f"This range is already covered by {uid}. Its saved description and permissions "
                "were preserved."
            )
        counts["added" if created else "already_present"] += 1
        return uid

    with closing(drafts), closing(tracked_drafts()) as tracked:
        eligible = list(tracked) if alignment is not None or blocks else tracked
        cuts = (
            _replay_cuts(blocks, ((slot, *span) for slot, span in capture_slots.items()))
            if blocks and args.episodes
            else ()
        )
        result = review(
            eligible,
            vault,
            slots=capture_slots if blocks else None,
            grouped=args.episodes,
            default_uses=args.use,
            cuts=cuts,
            max_gap_seconds=max(0.001, 2.0 * args.interval_seconds),
            semantic_model=args.episode_text_model,
            save=save,
            prepare=prepare if alignment is not None else None,
            disclose=_replay_disclosure(vault, identity, blocks),
        )
    return {**result, **counts}
