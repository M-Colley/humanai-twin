"""Bounded, participant-started sampling of a local camera or microphone."""

from __future__ import annotations

import io
import json
import math
import multiprocessing as mp
import signal
import time
import wave
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from . import capture
from .episodes import ReviewStopped, review


@dataclass(frozen=True)
class SessionPlan:
    mode: str
    duration: float
    interval: float
    clip: float = 2
    camera: int = 0
    microphone: int | None = None
    vision_model: Path | None = None
    speech_model: Path | None = None
    visual_memory: bool = False

    def offsets(self):
        if self.mode not in {"image", "audio", "paired"}:
            raise ValueError("Choose image, audio or paired sampling.")
        if self.visual_memory and self.mode == "audio":
            raise ValueError("Visual memory requires image or paired sampling.")
        if (
            not 0 < self.duration <= 3600
            or not math.isfinite(self.interval)
            or self.interval <= 0
        ):
            raise ValueError("Set a positive interval and a finite duration of at most one hour.")
        if self.camera < 0 or (self.microphone is not None and self.microphone < 0):
            raise ValueError("Select a nonnegative local device index.")
        required = 0.0 if self.mode == "image" else self.clip
        if self.mode != "image" and not 0.05 <= required <= min(30, self.interval, self.duration):
            raise ValueError(
                "Clips must fit the interval and session and last 0.05 to 30 seconds."
            )
        # A camera-only capture can start before the endpoint. A clip must fit in its slot.
        available = self.duration - required
        if available / self.interval > 120:
            raise ValueError("Choose at most 120 scheduled drafts per session.")
        slots = (
            math.ceil(available / self.interval)
            if required == 0
            else 1 + math.floor(available / self.interval + 1e-12)
        )
        if slots > 120:
            raise ValueError("Choose at most 120 scheduled drafts per session.")
        return [index * self.interval for index in range(slots)]


class _Microphone:
    def __init__(self, sd, device, seconds, resources):
        native = round(sd.query_devices(device=device, kind="input")["default_samplerate"])
        self.rate = native if 8000 <= native <= 48000 else 16000
        self.pcm = bytearray(round(seconds * self.rate) * 2)
        self.used = 0
        self.overflow = False
        self.stream = sd.RawInputStream(
            device=device, channels=1, samplerate=self.rate, dtype="int16", callback=self._receive
        )
        resources.callback(self.stream.close)

    def _receive(self, indata, frames, _timing, status):
        if self.used == len(self.pcm):
            return
        self.overflow |= status.input_overflow
        count = min(len(self.pcm) - self.used, frames * 2)
        self.pcm[self.used : self.used + count] = memoryview(indata).cast("B")[:count]
        self.used += count

    def start(self):
        self.used, self.overflow = 0, False
        self.stream.start()

    def wav(self, stop, deadline):
        while self.used < len(self.pcm):
            if stop.wait(0.01):
                raise InterruptedError("Participant stopped the audio clip.")
            if self.used == len(self.pcm):
                break
            if not self.stream.active:
                raise OSError("Microphone stream became inactive during the clip.")
            if time.perf_counter() >= deadline:
                raise TimeoutError("Microphone returned an incomplete clip at the slot deadline.")
        if self.overflow:
            raise RuntimeError("PortAudio reported input overflow. The draft was dropped.")
        with io.BytesIO() as out:
            with wave.open(out, "wb") as wav:
                wav.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
                wav.writeframes(np.frombuffer(self.pcm, dtype=np.int16).astype("<i2", copy=False))
            return out.getvalue()


class _Devices:
    def __init__(self, plan, resources):
        self.camera = self.mic = None
        if plan.mode in {"paired", "image"}:
            try:
                import cv2
            except ImportError as exc:
                raise ValueError("Install the devices extra for local camera capture.") from exc
            self.camera = cv2.VideoCapture(plan.camera)
            resources.callback(self.camera.release)
            if not self.camera.isOpened():
                raise ValueError("The selected camera could not be opened.")
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if plan.mode in {"paired", "audio"}:
            try:
                import sounddevice as sd
            except (ImportError, OSError) as exc:
                raise ValueError(
                    "Install the devices extra and PortAudio for audio capture."
                ) from exc
            self.mic = _Microphone(sd, plan.microphone, plan.clip, resources)

    def sample(self, stop, deadline, session_start):
        image_bytes = audio_bytes = None
        timing = {}
        with ExitStack() as cleanup:
            if self.mic:
                timing["mic_start_request_s"] = time.perf_counter() - session_start
                self.mic.start()
                cleanup.callback(self.mic.stream.abort)
            if self.camera:
                timing["camera_read_start_s"] = time.perf_counter() - session_start
                ok, frame = self.camera.read()
                timing["camera_read_return_s"] = time.perf_counter() - session_start
                if not ok:
                    raise RuntimeError("Camera read failed.")
                if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                    raise ValueError("Camera did not return an 8-bit BGR image.")
                if frame.shape[0] * frame.shape[1] > capture.MAX_PIXELS:
                    raise ValueError("Camera frame exceeded the 32 megapixel limit.")
                with io.BytesIO() as out:
                    Image.fromarray(frame[:, :, ::-1]).save(out, format="PPM")
                    image_bytes = out.getvalue()
            if self.mic:
                audio_bytes = self.mic.wav(stop, deadline)
                timing["mic_clip_collected_s"] = time.perf_counter() - session_start
        return image_bytes, audio_bytes, timing


def _encode(plan, image, audio):
    with ExitStack() as stack:
        visual = stack.enter_context(io.BytesIO(image)) if image is not None else None
        sound = stack.enter_context(io.BytesIO(audio)) if audio is not None else None
        visual_options = {"visual_memory": True} if plan.visual_memory else {}
        if plan.mode == "image":
            return capture.encode_image(visual, plan.vision_model, **visual_options)
        if plan.mode == "audio":
            return capture.encode_audio(sound, plan.speech_model)
        return capture.encode_episode(
            visual,
            sound,
            vision_model=plan.vision_model,
            speech_model=plan.speech_model,
            **visual_options,
        )


def _sample_slots(plan, devices, emit, stop, clock=time.perf_counter):
    offsets = plan.offsets()
    start = clock()
    origin = datetime.now(UTC)
    deadline = start + plan.duration
    emit(("ready", start))
    for index, offset in enumerate(offsets):
        if stop.wait(max(0.0, start + offset - clock())):
            break
        actual = clock() - start
        timing = {"start_s": actual, "lateness_s": actual - offset}
        if actual >= plan.duration or actual - offset >= plan.interval:
            emit(("slot", index, {"status": "missed", **timing, "reason": "Past scheduled slot"}))
            continue
        emit(("slot", index, {"status": "started", **timing}))
        try:
            slot_deadline = min(start + offset + plan.interval, deadline)
            image, audio, measured = devices.sample(stop, slot_deadline, start)
            timing.update(measured)
            if stop.is_set():
                break
            draft = _encode(plan, image, audio)
            if stop.is_set():
                break
            draft["occurred_at"] = (origin + timedelta(seconds=actual)).isoformat()
            draft["uses"] = []
            timing["encoded_s"] = clock() - start
            emit(("draft", index, {"status": "completed", **timing}, draft))
            del image, audio, draft
        except InterruptedError:
            return "participant stopped" if stop.is_set() else "device read interrupted"
        except Exception as exc:  # noqa: BLE001
            # Device and model backends report independent per-slot failures.
            emit(("slot", index, {"status": "failed", **timing, "reason": str(exc)}))
    return "participant stopped" if stop.is_set() else "finished schedule"


def _worker(plan, sender, stop):
    # The foreground process handles Ctrl+C and supervises blocked native driver calls.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with ExitStack() as resources:
            reason = "participant stopped"
            if not stop.is_set():
                devices = _Devices(plan, resources)
                reason = _sample_slots(plan, devices, sender.send, stop)
        sender.send(("end", reason))
    except Exception as exc:  # noqa: BLE001
        sender.send(("end", f"Device session failed: {exc}"))
    finally:
        sender.close()


def _retract(report, saved_slots=()):
    report["reason"] = "bystander veto"
    report["completed"] = len(saved_slots)
    for index, slot in enumerate(report.get("slots", ())):
        slot.pop("reason", None)
        if index not in saved_slots and slot["status"] in {"started", "completed", "incomplete"}:
            slot["status"] = "retracted"


def collect(plan, *, worker=_worker, progress=None, vetoed=None):
    """Run a foreground-supervised capture worker. Return derived drafts and slot timings."""
    offsets = plan.offsets()
    report = {
        "reason": "worker exited",
        "clock_resolution_s": time.get_clock_info("perf_counter").resolution,
        "slots": [{"offset_s": offset, "status": "unattempted"} for offset in offsets],
    }
    drafts = []
    if vetoed is not None and vetoed():
        _retract(report)
        return drafts, report
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    stop = context.Event()
    process = context.Process(target=worker, args=(plan, sender, stop), daemon=True)
    try:
        process.start()
    except BaseException:
        receiver.close()
        sender.close()
        raise
    sender.close()
    deadline = time.perf_counter() + 15  # Upper bound on device initialization.
    try:
        while True:
            if vetoed is not None and vetoed():
                break
            if receiver.poll(0.05):
                try:
                    event = receiver.recv()
                except EOFError:
                    break
                kind = event[0]
                if kind == "ready":
                    deadline = event[1] + plan.duration + 0.25
                    report["ready"] = True
                    if progress:
                        progress("Sampling started. Ctrl+C stops capture.")
                elif kind == "end":
                    report["reason"] = event[1]
                    break
                else:
                    _, index, timing, *payload = event
                    report["slots"][index].update(timing)
                    drafts.extend(payload)
                    if progress and timing["status"] != "started":
                        progress(f"Slot {index + 1}/{len(offsets)} {timing['status']}.")
            if time.perf_counter() >= deadline:
                report["reason"] = (
                    "session deadline" if report.get("ready") else "startup timeout"
                )
                break
    except KeyboardInterrupt:
        report["reason"] = "participant stopped"
    finally:
        stop.set()
        process.join(0.25)
        if process.is_alive():
            process.terminate()
            process.join(1.0)
        if process.is_alive():
            process.kill()
            process.join()
        report["worker_exit_code"] = process.exitcode
        process.close()
        receiver.close()
    # Include vetoes during driver teardown or while its final message was in flight.
    if vetoed is not None and vetoed():
        drafts.clear()
        _retract(report)
        return drafts, report
    for slot in report["slots"]:
        if slot["status"] == "started":
            slot["status"] = "incomplete"
    report["completed"] = len(drafts)
    return drafts, report


def add_arguments(parser):
    parser.add_argument("--mode", choices=["image", "audio", "paired"], required=True)
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--interval-seconds", type=float, required=True)
    parser.add_argument("--clip-seconds", type=float, default=2)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--microphone-index", type=int, help="default is the system input device")
    parser.add_argument(
        "--bystander-control",
        action="store_true",
        help="open a local stop-and-discard control for people nearby",
    )
    parser.add_argument("--vision-model", type=Path)
    parser.add_argument("--speech-model", type=Path)
    parser.add_argument(
        "--visual-memory",
        action="store_true",
        help="encode image color and structure for personal synthesis",
    )
    parser.add_argument(
        "--episodes", action="store_true", help="group related samples into reviewable episodes"
    )
    parser.add_argument(
        "--episode-text-model",
        type=Path,
        help="local MiniLM directory for text change detection with --episodes",
    )
    parser.add_argument("--use", action="append", choices=capture.USES, default=[])


def review_session(args, vault):
    if args.episode_text_model is not None and not args.episodes:
        raise ValueError("--episode-text-model requires --episodes.")
    plan = SessionPlan(
        args.mode,
        args.duration_seconds,
        args.interval_seconds,
        args.clip_seconds,
        args.camera_index,
        args.microphone_index,
        args.vision_model,
        args.speech_model,
        args.visual_memory,
    )
    count = len(plan.offsets())
    if getattr(args, "bystander_control", False):
        from .field_control import BystanderControl, FieldVeto

        with BystanderControl(mode=plan.mode) as control:
            try:
                control.set_phase("ready")
                return _run_session(args, vault, plan, count, control)
            except FieldVeto:
                # A veto before START has no capture report or accepted observations.
                return {"reason": "bystander veto", "saved_ids": []}
    return _run_session(args, vault, plan, count)


def _run_session(args, vault, plan, count, control=None):
    print(f"{plan.mode} session: up to {count} drafts over {plan.duration:g} seconds.")
    if plan.mode != "audio":
        print(f"Camera {plan.camera} will be active during the session.")
    if plan.mode != "image":
        device = "system default" if plan.microphone is None else str(plan.microphone)
        print(f"Microphone ({device}) will acquire {plan.clip:g}-second clips.")
    print("Ctrl+C stops capture. You can review or discard completed drafts after capture ends.")
    if control is not None:
        print(
            "The bystander control can stop capture and discard all pending drafts through review."
        )
        control.check()
    start = input("Type START to begin capture: ").strip()
    if control is not None:
        control.check()
    if start != "START":
        return {"reason": "start declined", "saved_ids": []}
    options = {}
    if control is not None:
        control.set_phase("capturing")
        options["vetoed"] = control.vetoed
    drafts, report = collect(plan, progress=print, **options)
    print("Capture stopped. Device worker closed.")
    completed = (i for i, slot in enumerate(report["slots"]) if slot["status"] == "completed")
    guard = None
    if control is not None:
        from .field_control import FieldVeto

        def guard(action):
            try:
                return control.commit(action)
            except FieldVeto as exc:
                raise ReviewStopped from exc

        try:
            control.set_phase("review")
            control.commit(lambda: print(json.dumps(report, indent=2)))
        except FieldVeto:
            drafts.clear()
            _retract(report)
            return {**report, "saved_ids": [], "slot_ids": {}, "quit": True}
    else:
        print(json.dumps(report, indent=2))
    result = review(
        drafts,
        vault,
        slots=completed,
        grouped=args.episodes,
        default_uses=args.use,
        max_gap_seconds=max(30.0, 1.5 * plan.interval),
        semantic_model=args.episode_text_model,
        guard=guard,
    )
    for index, uid in result["slot_ids"].items():
        report["slots"][index]["saved_id"] = uid
    if control is not None and control.vetoed():
        drafts.clear()
        _retract(report, result["slot_ids"])
        result["quit"] = True
    return {**report, **result}
