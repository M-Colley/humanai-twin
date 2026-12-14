"""Bounded, participant-started sampling of a local camera or microphone."""

from __future__ import annotations

import io
import json
import math
import multiprocessing as mp
import os
import signal
import threading
import time
import wave
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from . import capture, field_aria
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
    recover: bool = False
    audio_memory: bool = False
    aria: field_aria.AriaSource | None = None

    def offsets(self):
        if self.mode not in {"image", "audio", "paired"}:
            raise ValueError("Choose image, audio or paired sampling.")
        if self.aria is not None and (self.mode != "paired" or self.recover):
            raise ValueError("Use paired sampling and start a fresh session to reconnect Aria.")
        if self.visual_memory and self.mode == "audio":
            raise ValueError("Visual memory requires image or paired sampling.")
        if self.audio_memory and self.mode == "image":
            raise ValueError("A sound summary requires audio or paired sampling.")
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


@dataclass(frozen=True)
class CaptureWindow:
    """Original session clocks and first slot the supervisor authorizes this worker to try."""

    start: float
    origin: datetime
    first_slot: int = 0


class _DeviceUnavailable(OSError):
    """An operation on a selected sensor failed before it supplied a usable sample."""


@contextmanager
def _device_access(operation, backend_error):
    try:
        yield
    except (OSError, RuntimeError, backend_error) as exc:
        raise _DeviceUnavailable(f"{operation}: {exc}") from exc


class _Microphone:
    def __init__(self, sd, device, seconds, resources):
        self.backend_error = getattr(sd, "PortAudioError", OSError)
        with _device_access("Microphone query failed", self.backend_error):
            info = sd.query_devices(device=device, kind="input")
        native = round(info["default_samplerate"])
        self.rate = native if 8000 <= native <= 48000 else 16000
        self.pcm = bytearray(round(seconds * self.rate) * 2)
        self.used = 0
        self.overflow = False
        with _device_access("Microphone open failed", self.backend_error):
            self.stream = sd.RawInputStream(
                device=device,
                channels=1,
                samplerate=self.rate,
                dtype="int16",
                callback=self._receive,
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
        with _device_access("Microphone start failed", self.backend_error):
            self.stream.start()

    def abort(self):
        with _device_access("Microphone stop failed", self.backend_error):
            self.stream.abort()

    def wav(self, stop, deadline):
        while self.used < len(self.pcm):
            if stop.wait(0.01):
                raise InterruptedError("Participant stopped the audio clip.")
            if self.used == len(self.pcm):
                break
            with _device_access("Microphone status read failed", self.backend_error):
                active = self.stream.active
            if not active:
                raise _DeviceUnavailable("Microphone stream became inactive during the clip.")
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
            self.camera_error = getattr(cv2, "error", OSError)
            with _device_access("Camera open failed", self.camera_error):
                self.camera = cv2.VideoCapture(plan.camera)
                resources.callback(self.camera.release)
                opened = self.camera.isOpened()
                if opened:
                    self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not opened:
                raise _DeviceUnavailable("The selected camera could not be opened.")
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
                cleanup.callback(self.mic.abort)
            if self.camera:
                timing["camera_read_start_s"] = time.perf_counter() - session_start
                with _device_access("Camera read failed", self.camera_error):
                    ok, frame = self.camera.read()
                timing["camera_read_return_s"] = time.perf_counter() - session_start
                if not ok:
                    raise _DeviceUnavailable("Camera read failed.")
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
            return capture.encode_audio(sound, plan.speech_model, audio_memory=plan.audio_memory)
        return capture.encode_episode(
            visual,
            sound,
            vision_model=plan.vision_model,
            speech_model=plan.speech_model,
            audio_memory=plan.audio_memory,
            **visual_options,
        )


def _sample_slots(plan, devices, emit, stop, clock=None, window=None):
    if clock is None:
        clock = time.perf_counter
    offsets = plan.offsets()
    if window is None:
        window = CaptureWindow(clock(), datetime.now(UTC))
    start, origin = window.start, window.origin
    deadline = start + plan.duration
    emit(("ready", start, origin) if plan.recover else ("ready", start))
    for index in range(window.first_slot, len(offsets)):
        offset = offsets[index]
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
            collected_in_window = clock() < slot_deadline
            timing.update(measured)
            if stop.is_set():
                break
            if plan.recover:
                emit(("slot", index, {"status": "encoding", **timing}))
            draft = _encode(plan, image, audio)
            if stop.is_set():
                break
            draft["occurred_at"] = (origin + timedelta(seconds=actual)).isoformat()
            draft["uses"] = []
            timing["encoded_s"] = clock() - start
            if collected_in_window:
                timing["_reaction_window"] = (start + actual, slot_deadline)
            emit(("draft", index, {"status": "completed", **timing}, draft))
            del image, audio, draft
        except InterruptedError:
            return "participant stopped" if stop.is_set() else "device read interrupted"
        except _DeviceUnavailable as exc:
            if plan.recover:
                timing["device_lost"] = True
            emit(("slot", index, {"status": "failed", **timing, "reason": str(exc)}))
            if plan.recover:
                raise
        except Exception as exc:  # noqa: BLE001
            # Device and model backends report independent per-slot failures.
            emit(("slot", index, {"status": "failed", **timing, "reason": str(exc)}))
    return "participant stopped" if stop.is_set() else "finished schedule"


def _exit_on_parent_loss(parent, stop=None):
    # When this watcher can run during a blocked driver call, parent loss terminates
    # the worker without waiting for the call to return or Python cleanup to run.
    try:
        parent.join()
    finally:
        if stop is not None:
            # A connected Aria device needs a stop request beyond closing the host process.
            stop.set()
            threading.Event().wait(2.0)
        os._exit(1)


def _worker(plan, sender, stop, window=None):
    # The foreground process handles Ctrl+C and supervises blocked native driver calls.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent = mp.parent_process()
    if parent is not None:
        if not parent.is_alive():
            os._exit(1)
        callback_stop = stop if plan.aria is not None else None
        threading.Thread(
            target=_exit_on_parent_loss, args=(parent, callback_stop), daemon=True
        ).start()
    try:
        with ExitStack() as resources:
            reason = "participant stopped"
            if not stop.is_set():
                expired = False
                if window is not None:
                    offsets = plan.offsets()
                    last_deadline = min(plan.duration, offsets[-1] + plan.interval)
                    expired = (
                        window.first_slot >= len(offsets)
                        or time.perf_counter() >= window.start + last_deadline
                    )
                if plan.aria is None:
                    devices = None if expired else _Devices(plan, resources)
                    reason = _sample_slots(plan, devices, sender.send, stop, window=window)
                else:
                    reason = field_aria.sample_slots(plan, sender.send, stop)
        sender.send(("end", reason))
    except InterruptedError:
        sender.send(("end", "participant stopped"))
    except _DeviceUnavailable as exc:
        if plan.recover and not stop.is_set():
            sender.send(("end", str(exc), "device unavailable"))
        else:
            sender.send(("end", f"Device session failed: {exc}"))
    except Exception as exc:  # noqa: BLE001
        sender.send(("end", f"Device session failed: {exc}"))
    finally:
        sender.close()


def _retract(report, saved_slots=()):
    report["reason"] = "bystander veto"
    report["completed"] = len(saved_slots)
    for index, slot in enumerate(report.get("slots", ())):
        slot.pop("reason", None)
        if index not in saved_slots:
            for key in (
                "rgb_offset_ns",
                "audio_last_offset_ns",
                "aria_clip_start_us",
                "aria_clip_end_us",
            ):
                slot.pop(key, None)
            if slot["status"] in {"started", "encoding", "completed", "incomplete"}:
                slot["status"] = "retracted"


def _capture_report(offsets):
    return {
        "reason": "worker exited",
        "clock_resolution_s": time.get_clock_info("perf_counter").resolution,
        "slots": [{"offset_s": offset, "status": "unattempted"} for offset in offsets],
    }


def _join_aria(process, receiver, report, timeout):
    """Keep observing shutdown status while rejecting all late drafts."""
    deadline = time.perf_counter() + timeout
    try:
        while time.perf_counter() < deadline:
            if receiver.poll(min(0.05, max(0.0, deadline - time.perf_counter()))):
                event = receiver.recv()
                if event[0] == "aria_status":
                    report["aria_source_status"] = event[1]
            elif not process.is_alive():
                break
    except (EOFError, OSError):
        pass
    process.join(max(0.0, deadline - time.perf_counter()))


def _collect_attempt(
    plan,
    worker,
    progress,
    vetoed,
    window=None,
    *,
    stopped=None,
    capture_active=None,
    reaction_windows=None,
    on_draft=None,
):
    offsets = plan.offsets()
    report = _capture_report(offsets)
    drafts = []
    if vetoed is not None and vetoed():
        _retract(report)
        return drafts, report, None
    if stopped is not None and stopped():
        report["reason"] = "participant stopped"
        return drafts, report, None
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    stop = context.Event()
    args = (plan, sender, stop) if window is None else (plan, sender, stop, window)
    process = context.Process(target=worker, args=args, daemon=True)
    try:
        process.start()
    except BaseException:
        receiver.close()
        sender.close()
        raise
    sender.close()
    deadline = time.perf_counter() + 15  # Upper bound on device initialization.
    if window is not None:
        deadline = min(deadline, window.start + plan.duration + 0.25)
    sample_deadline = None
    failure = None
    try:
        while True:
            if vetoed is not None and vetoed():
                break
            if stopped is not None and stopped():
                report["reason"] = "participant stopped"
                break
            try:
                event = receiver.recv() if receiver.poll(0.05) else None
            except (EOFError, OSError):
                failure = "worker exited"
                break
            if event is not None:
                kind = event[0]
                if kind == "aria_status":
                    report["aria_source_status"] = event[1]
                if stopped is not None and stopped():
                    report["reason"] = "participant stopped"
                    break
                if kind == "ready":
                    deadline = event[1] + plan.duration + 0.25
                    report["ready"] = True
                    if capture_active is not None:
                        capture_active(True)
                    if progress:
                        progress("Sampling started. Ctrl+C stops capture.")
                elif kind == "end":
                    report["reason"] = event[1]
                    failure = event[2] if len(event) > 2 else None
                    break
                elif kind != "aria_status":
                    _, index, timing, *payload = event
                    reaction_window = timing.pop("_reaction_window", None)
                    if reaction_windows is not None and kind == "draft" and reaction_window:
                        reaction_windows[index] = reaction_window
                    report["slots"][index].update(timing)
                    drafts.extend(payload)
                    status = timing["status"]
                    if on_draft is not None and kind == "draft" and status == "completed":
                        on_draft(payload[0])
                    if window is not None:
                        if timing.get("device_lost"):
                            failure = "device unavailable"
                            report["reason"] = timing["reason"]
                            break
                        sample_deadline = None
                        if status == "started":
                            slot_end = min(offsets[index] + plan.interval, plan.duration)
                            sample_deadline = window.start + slot_end + 0.25
                    if progress and status not in {"started", "encoding"}:
                        progress(f"Slot {index + 1}/{len(offsets)} {timing['status']}.")
            now = time.perf_counter()
            if now >= deadline:
                report["reason"] = (
                    "session deadline" if report.get("ready") else "startup timeout"
                )
                if not report.get("ready"):
                    failure = "startup timeout"
                break
            if sample_deadline is not None and now >= sample_deadline:
                failure = report["reason"] = "sensor read stalled"
                break
    except KeyboardInterrupt:
        report["reason"] = "participant stopped"
    finally:
        stop.set()
        try:
            if capture_active is not None:
                capture_active(False)
        finally:
            if plan.aria is None:
                process.join(0.25)
            else:
                _join_aria(process, receiver, report, 2.0 if plan.aria.serial else 0.5)
            if process.is_alive():
                process.terminate()
                process.join(1.0)
            if process.is_alive():
                process.kill()
                process.join()
            report["worker_exit_code"] = process.exitcode
            process.close()
            receiver.close()
    unconfirmed = report.get("aria_source_status") in {
        "live_starting",
        "live_started",
        "live_stop_unconfirmed",
    }
    if unconfirmed:
        report["aria_source_status"] = "live_stop_unconfirmed"
    # Include vetoes during driver teardown or while its final message was in flight.
    if vetoed is not None and vetoed():
        drafts.clear()
        _retract(report)
        return drafts, report, None
    if unconfirmed:
        drafts.clear()
        _retract(report)
        report["reason"] = "Aria device stop could not be confirmed"
    for slot in report["slots"]:
        if slot["status"] in {"started", "encoding"}:
            slot["status"] = "incomplete"
    report["completed"] = len(drafts)
    return drafts, report, failure


def collect(
    plan,
    *,
    worker=_worker,
    progress=None,
    vetoed=None,
    reconnect=None,
    stopped=None,
    capture_active=None,
    reaction_windows=None,
    on_draft=None,
):
    """Collect drafts in memory, with owner-confirmed recovery on the original clock."""
    monitor = dict(
        stopped=stopped,
        capture_active=capture_active,
        reaction_windows=reaction_windows,
        on_draft=on_draft,
    )
    if not plan.recover:
        drafts, report, _ = _collect_attempt(plan, worker, progress, vetoed, **monitor)
        return drafts, report
    if reconnect is None:
        raise ValueError("Device recovery requires a reconnection prompt.")

    offsets = plan.offsets()
    report = _capture_report(offsets)
    attempts = report["attempts"] = []
    drafts = []
    origin = datetime.now(UTC)
    start = time.perf_counter()
    first_slot = 0
    while first_slot < len(offsets):
        window = CaptureWindow(start, origin, first_slot)
        pending, result, failure = _collect_attempt(
            plan, worker, progress, vetoed, window, **monitor
        )
        drafts.extend(pending)
        for index, slot in enumerate(result["slots"]):
            if slot["status"] != "unattempted":
                report["slots"][index] = slot
        for key in ("reason", "worker_exit_code", "ready"):
            if key in result:
                report[key] = result[key]
        attempts.append(
            {
                "first_slot": first_slot,
                "reason": result["reason"],
                "worker_exit_code": result.get("worker_exit_code"),
            }
        )
        if result["reason"] == "bystander veto" or not failure:
            break
        if stopped is not None and stopped():
            report["reason"] = "participant stopped"
            break
        if start + offsets[-1] <= time.perf_counter():
            break
        try:
            if vetoed is not None and vetoed():
                break
            if not reconnect(failure):
                report["reason"] = (
                    "participant stopped"
                    if stopped is not None and stopped()
                    else "reconnection declined"
                )
                break
        except (EOFError, KeyboardInterrupt):
            report["reason"] = "participant stopped"
            break
        if vetoed is not None and vetoed():
            break
        now = time.perf_counter()
        for index in range(first_slot, len(offsets)):
            slot = report["slots"][index]
            if slot["status"] != "unattempted":
                continue
            if start + offsets[index] > now:
                first_slot = index
                break
            slot.update(status="missed", reason="Elapsed while devices were stopped")
        else:
            report["reason"] = "schedule ended during reconnection"
            break

    if report["reason"] == "bystander veto" or (vetoed is not None and vetoed()):
        drafts.clear()
        _retract(report)
        for attempt in attempts:
            attempt.pop("reason", None)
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
        "--recover-devices",
        action="store_true",
        help="offer owner-confirmed device reopening after capture failure",
    )
    parser.add_argument(
        "--bystander-control",
        action="store_true",
        help="open a local stop-and-discard control for people nearby",
    )
    parser.add_argument("--vision-model", type=Path)
    parser.add_argument("--speech-model", type=Path)
    parser.add_argument(
        "--audio-memory",
        action="store_true",
        help="propose broad sound-band energy for audio clips",
    )
    parser.add_argument(
        "--visual-memory",
        action="store_true",
        help="encode image color and structure for personal synthesis",
    )
    parser.add_argument(
        "--check-reminders",
        action="store_true",
        help="check selected sensory summaries against local reminders during this session",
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
    field_aria.add_arguments(parser)


def session_plan(args):
    """Validate a session specification shared by the desktop and command line."""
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
        recover=getattr(args, "recover_devices", False),
        audio_memory=args.audio_memory,
        aria=field_aria.source_from_args(args),
    )
    plan.offsets()
    if getattr(args, "check_reminders", False) and not (
        plan.visual_memory
        or (plan.audio_memory and plan.clip >= 0.1)
        or (plan.aria and plan.aria.gaze_memory)
    ):
        raise ValueError(
            "Choose --visual-memory, --audio-memory with clips of at least 0.1 s, "
            "or --aria-gaze-memory for --check-reminders."
        )
    return plan


def replay_plan(plan, replay_identity, blocks):
    """Attach the source stamp and authorized replay policy to the capture worker's plan."""
    _, stamp = replay_identity
    return replace(plan, aria=replace(plan.aria, replay_stamp=stamp, replay_blocks=blocks))


def public_sensor_mode(plan):
    if plan.aria is None:
        return plan.mode
    mode = "aria_replay" if plan.aria.replay is not None else "aria"
    return mode + "_gaze" if plan.aria.gaze_memory else mode


def review_session(args, vault):
    plan = session_plan(args)
    count = len(plan.offsets())
    if getattr(args, "bystander_control", False):
        from .field_control import BystanderControl, FieldVeto

        with BystanderControl(mode=public_sensor_mode(plan)) as control:
            try:
                control.set_phase("ready")
                return _run_session(args, vault, plan, count, control)
            except FieldVeto:
                # A veto before START has no capture report or accepted observations.
                return {"reason": "bystander veto", "saved_ids": []}
    return _run_session(args, vault, plan, count)


def _run_session(args, vault, plan, count, control=None):
    from .field_control import FieldVeto

    check_reminders = getattr(args, "check_reminders", False)
    print(f"{plan.mode} session: up to {count} drafts over {plan.duration:g} seconds.")
    if plan.aria is not None:
        if plan.aria.replay is not None:
            print(
                "Replay the selected local recording through the Aria RGB and microphone callbacks."
            )
        else:
            print(
                f"The selected glasses will activate streaming profile {plan.aria.profile!r} over USB."
            )
            print(
                "HumanAI receives RGB and microphone callbacks. Confirm consent for the sensors in this profile."
            )
        if plan.aria.gaze_memory:
            print(
                "The session also uses eye gaze estimates to propose appearance near where the wearer looked."
            )
    elif plan.mode != "audio":
        print(f"Camera {plan.camera} will be active during the session.")
    if plan.aria is None and plan.mode != "image":
        device = "system default" if plan.microphone is None else str(plan.microphone)
        print(f"Microphone ({device}) will acquire {plan.clip:g}-second clips.")
    print("Ctrl+C stops capture. You can review or discard completed drafts after capture ends.")
    if check_reminders:
        print("Check drafts against local reminders using the selected sensory summaries.")
        print(
            "A notice can reveal when a reminder matches. You choose whether to reveal text after capture."
        )
        if plan.aria:
            print("Aria reminder checks wait for device shutdown and source verification.")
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
    reminders = None
    if check_reminders:
        from .field_intentions import FieldReminders

        reminders = FieldReminders(vault, control)
    replay_identity = field_aria.prepare_replay(plan.aria, vault) if plan.aria else None
    if replay_identity is not None:
        identity, _ = replay_identity
        plan = replay_plan(plan, replay_identity, vault.replay_block_ranges(identity.hex()))
    options = {}
    if plan.recover:
        options["reconnect"] = lambda failure: _confirm_reconnection(plan, failure, control)
    if control is not None:
        control.set_phase("capturing")
        options["vetoed"] = control.vetoed
    if reminders and plan.aria is None:
        drafts, report = reminders.collect_local(collect, plan, **options)
    else:
        drafts, report = collect(plan, progress=print, **options)
    aria_status = report.get("aria_source_status")
    if aria_status in {"live_starting", "live_started", "live_stop_unconfirmed"}:
        print("Host capture ended. Check the glasses and stop any active stream.")
        return {**report, "saved_ids": [], "slot_ids": {}, "quit": True}
    elif aria_status == "live_stopped":
        print("The glasses confirmed that streaming stopped. Device worker closed.")
    else:
        print("Capture stopped. Device worker closed.")
    options = {}
    if plan.aria:
        field_aria.require_replay_source(plan.aria)
        options = field_aria.review_options(
            plan.aria, vault, report, replay_identity, grouped=args.episodes
        )
    if replay_identity is not None:
        report["replay_blocked"] = sum(
            slot["status"] == "replay_blocked" for slot in report["slots"]
        )
    completed = (i for i, slot in enumerate(report["slots"]) if slot["status"] == "completed")

    def print_report():
        def display():
            print(json.dumps(report, indent=2), flush=True)

        if "disclose" in options:
            options["disclose"](display)
        else:
            display()

    guard = None
    if control is not None:

        def guard(action):
            try:
                return control.commit(action)
            except FieldVeto as exc:
                raise ReviewStopped from exc

        try:
            control.set_phase("review")
            control.commit(print_report)
        except FieldVeto:
            drafts.clear()
            _retract(report)
            return {**report, "saved_ids": [], "slot_ids": {}, "quit": True}
    else:
        print_report()
    if reminders:
        try:
            reminders.offer(drafts, plan.aria)
            if plan.aria:
                field_aria.require_replay_source(plan.aria)
        except FieldVeto:
            drafts.clear()
            _retract(report)
            return {**report, "saved_ids": [], "slot_ids": {}, "quit": True}
        except (EOFError, KeyboardInterrupt):
            drafts.clear()
            if control is not None and control.vetoed():
                _retract(report)
            return {**report, "saved_ids": [], "slot_ids": {}, "quit": True}
    result = review(
        drafts,
        vault,
        slots=completed,
        grouped=args.episodes,
        default_uses=args.use,
        max_gap_seconds=max(30.0, 1.5 * plan.interval),
        semantic_model=args.episode_text_model,
        guard=guard,
        **options,
    )
    for index, uid in result["slot_ids"].items():
        report["slots"][index]["saved_id"] = uid
    if control is not None and control.vetoed():
        drafts.clear()
        _retract(report, result["slot_ids"])
        result["quit"] = True
    return {**report, **result}


def _confirm_reconnection(plan, failure, control):
    if control is not None:
        from .field_control import FieldVeto

        try:
            control.set_phase("reconnecting")
        except FieldVeto:
            return False
    print(f"Devices stopped after a capture failure ({failure}).")
    if plan.mode != "audio":
        print(f"Selected camera index {plan.camera}.")
    if plan.mode != "image":
        device = "system default" if plan.microphone is None else str(plan.microphone)
        print(f"Selected microphone ({device}).")
    print("Check that the selected inputs still identify the devices you intend to use.")
    answer = input("Type RECONNECT to reopen them or Enter to review: ").strip()
    if answer != "RECONNECT":
        return False
    if control is not None:
        try:
            control.set_phase("capturing")
        except FieldVeto:
            return False
    return True
