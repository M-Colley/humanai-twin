"""Import owner-reviewed RGB observations from a bounded segment of an Aria VRS."""

from __future__ import annotations

import io
import json
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from .capture import MAX_PIXELS, USES, encode_image


def _sdk():
    try:
        from projectaria_tools.core import data_provider
        from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
    except (ImportError, OSError) as exc:
        raise ValueError(
            "Install a compatible local Project Aria Tools wheel (see docs/aria.md)."
        ) from exc
    return data_provider.create_vrs_data_provider, TimeDomain.DEVICE_TIME, TimeQueryOptions.AFTER


def frame_drafts(
    path,
    *,
    first_frame_at,
    interval_seconds,
    max_frames=10,
    offset_seconds=0,
    vision_model=None,
):
    """Yield RGB drafts anchored to the owner-supplied wall time of the first RGB frame."""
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
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    create_provider, device_time, after = _sdk()
    provider = create_provider(str(path.resolve()))
    if provider is None:
        raise ValueError("Project Aria Tools could not open this recording.")
    stream = provider.get_stream_id_from_label("camera-rgb")
    if stream is None or provider.get_num_data(stream) < 1:
        raise ValueError("The recording needs a nonempty camera-rgb stream.")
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
        pixels = image.to_numpy_array()
        if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
            raise ValueError("Choose a recording with decoded 8-bit RGB camera frames.")
        if pixels.shape[0] * pixels.shape[1] > MAX_PIXELS:
            raise ValueError("Choose a recording with frames of at most 32 megapixels.")
        with io.BytesIO() as buffer:
            Image.fromarray(pixels).save(buffer, format="PPM")
            buffer.seek(0)
            draft = encode_image(buffer, vision_model)
        delta = actual - first
        draft["occurred_at"] = (origin + timedelta(microseconds=delta // 1000)).isoformat()
        draft["encoder"] = "aria-rgb+" + draft["encoder"]
        draft["features"]["rgb_offset_ns"] = delta
        draft["uses"] = []
        target = actual + step
        # Release the decoded image before handing a draft to a participant for review.
        del pixels, image, metadata
        yield draft


def add_arguments(parser):
    parser.add_argument("vrs", type=Path, help="local Aria recording with a camera-rgb stream")
    parser.add_argument(
        "--first-frame-at",
        required=True,
        help="known wall time of the first RGB frame, with offset",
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
    parser.add_argument("--vision-model", type=Path, help="optional local SqueezeNet folder")
    parser.add_argument(
        "--use",
        action="append",
        choices=USES,
        default=[],
        help="allow recall or creation on accepted drafts",
    )


def review_import(args, vault):
    """Show each complete derived descriptor and require explicit consent to store it."""
    reviewed = 0
    saved = []
    drafts = frame_drafts(
        args.vrs,
        first_frame_at=args.first_frame_at,
        interval_seconds=args.interval_seconds,
        max_frames=args.max_frames,
        offset_seconds=args.offset_seconds,
        vision_model=args.vision_model,
    )
    with closing(drafts):
        for draft in drafts:
            reviewed += 1
            draft["uses"] = [name for name in USES if name in args.use]
            while True:
                print(json.dumps(draft, ensure_ascii=False, indent=2))
                try:
                    action = (
                        input(
                            "Save / edit description / clear features / next / quit [s/e/c/N/q]: "
                        )
                        .strip()
                        .casefold()
                    )
                    if action == "e":
                        text = input("Replacement description: ").strip()
                        if not 0 < len(text) <= 32000:
                            print("Enter 1 to 32000 characters.")
                            continue
                        draft["description"] = text
                    elif action == "c":
                        draft["features"] = {}
                    elif action == "s":
                        saved.append(vault.add(draft))
                        break
                    elif action == "q":
                        return {"reviewed": reviewed, "saved_ids": saved}
                    elif action in ("", "n"):
                        break
                except EOFError:
                    return {"reviewed": reviewed, "saved_ids": saved}
    return {"reviewed": reviewed, "saved_ids": saved}
