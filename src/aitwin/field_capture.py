"""Run a field capture without a display or vault in the supervisor thread."""

from collections import deque
from contextlib import nullcontext
from threading import Event, Lock, Thread
from time import perf_counter

from . import field, field_aria
from .field_control import BystanderControl, FieldVeto
from .field_reactions import FieldReactions


class _Closed(Exception):
    pass


class FieldCapture:
    """Deliver events to the owner thread and keep the public veto live through review."""

    def __init__(self, plan, *, bystander):
        self._plan = plan
        self._bystander = bystander
        self._control = None
        self._monitoring = False
        self._messages = deque()
        self._message_lock = Lock()
        self._done = Event()
        self._stop = Event()
        self._begin = Event()
        self._authorized = Event()
        self._reconnection = Event()
        self._blocks = ()
        self._reactions = FieldReactions()
        self._reaction_lock = Lock()
        self._reaction_available = False
        self.shutdown_unconfirmed = False
        self._thread = Thread(target=self._run, name="field-capture")
        self._thread.start()

    @property
    def finished(self):
        return not self._thread.is_alive()

    def events(self):
        with self._message_lock:
            messages = tuple(self._messages)
            self._messages.clear()
            return messages

    def authorize_replay(self, ranges):
        self._blocks = ranges
        self._authorized.set()

    def begin(self):
        self._begin.set()

    def stop(self):
        """End acquisition and retain drafts already accepted by the collector."""
        self._stop.set()
        self._set_reaction_available(False)

    def reconnect(self):
        self._reconnection.set()

    def close(self):
        """Reject and release any queued results, then let the worker stop cooperatively."""
        with self._message_lock:
            self._done.set()
            self._messages.clear()
        self._clear_reactions()

    def mark_reaction(self, value):
        """Keep an owner mark in memory while the live worker accepts field input."""
        pressed = perf_counter()

        def admit():
            with self._reaction_lock:
                if self._done.is_set() or self._stop.is_set() or not self._reaction_available:
                    return False
                return self._reactions.add(value, pressed)

        if not self._monitoring or self._done.is_set():
            return False
        return self.guard(admit)

    def _set_reaction_available(self, available):
        with self._reaction_lock:
            available = available and not self._stop.is_set() and not self._done.is_set()
            if available == self._reaction_available:
                return
            self._reaction_available = available
        self._emit("reaction_available", available)

    def _clear_reactions(self):
        with self._reaction_lock:
            self._reaction_available = False
            self._reactions.clear()

    def _attach_reactions(self, drafts, report, windows):
        completed = []
        for index, slot in enumerate(report["slots"]):
            timing = slot.copy()
            if index in windows:
                timing["reaction_open_host_s"], timing["reaction_close_host_s"] = windows[index]
            completed.append(timing)
        with self._reaction_lock:
            marks = self._reactions.finish(completed)
            unmatched = self._reactions.unmatched
            self._reactions.clear()
        if not marks and not unmatched:
            return
        slots = (index for index, row in enumerate(completed) if row["status"] == "completed")
        for index, draft in zip(slots, drafts, strict=True):
            if mark := marks.get(index):
                draft["reaction"] = mark["value"]
                draft["features"]["field_reaction"] = mark
        report["reaction_marks"] = {"matched": len(marks), "unmatched": unmatched}

    def _emit(self, kind, data=None):
        with self._message_lock:
            if not self._done.is_set():
                self._messages.append((kind, data))

    def _vetoed(self):
        return self._done.is_set() or self.vetoed()

    def vetoed(self):
        return self._monitoring and self._control is not None and self._control.vetoed()

    def _check(self):
        if self._done.is_set():
            raise _Closed
        if self._control is not None:
            self._control.check()

    def guard(self, action):
        """Admit one private disclosure or save while the public control is available."""
        if not self._monitoring or self._done.is_set():
            raise FieldVeto("The field session has ended.")
        self._check()
        return action() if self._control is None else self._control.commit(action)

    def _wait(self, event):
        while not event.wait(0.05):
            self._check()
        self._check()

    def _phase(self, phase):
        self._check()
        if self._control is not None:
            self._control.set_phase(phase)

    def _offer_reconnection(self, reason):
        self._phase("reconnecting")
        self._reconnection.clear()
        self._emit("reconnect", reason)
        while not self._stop.is_set() and not self._reconnection.wait(0.05):
            self._check()
        if self._stop.is_set():
            return False
        self._phase("capturing")
        self._emit("capturing")
        return True

    def _progress(self, message):
        if message.startswith("Sampling started."):
            message = "Sampling started."
        self._emit("progress", message)

    def _capture(self):
        plan = self._plan
        replay = field_aria.identify_replay(plan.aria, check=self._check)
        if replay is not None:
            self._emit("authorize_replay", replay[0].hex())
            self._wait(self._authorized)
            plan = field.replay_plan(plan, replay, self._blocks)
        self._emit("ready")
        self._wait(self._begin)
        self._phase("capturing")
        self._emit("capturing")
        windows = {}
        reactions = (
            dict(capture_active=self._set_reaction_available, reaction_windows=windows)
            if replay is None
            else {}
        )
        drafts, report = field.collect(
            plan,
            progress=self._progress,
            vetoed=self._vetoed,
            stopped=self._stop.is_set,
            reconnect=self._offer_reconnection if plan.recover else None,
            **reactions,
        )
        self.shutdown_unconfirmed = report.get("aria_source_status") == "live_stop_unconfirmed"
        self._check()
        if self.shutdown_unconfirmed:
            raise RuntimeError("Check the glasses and stop any active stream.")
        if plan.aria is not None:
            field_aria.require_replay_source(plan.aria)
        if replay is None:
            self._attach_reactions(drafts, report, windows)
        self._phase("review")
        self._emit("review", (plan, replay, drafts, report))
        # Only the owner review owns this data after publication.
        del drafts, report
        while not self._done.wait(0.05):
            self._check()

    def _run(self):
        control = (
            BystanderControl(field.public_sensor_mode(self._plan))
            if self._bystander
            else nullcontext()
        )
        try:
            with control as active:
                self._control = active
                self._monitoring = True
                try:
                    self._capture()
                finally:
                    self._monitoring = False
                    self._clear_reactions()
        except _Closed:
            pass
        except FieldVeto:
            with self._message_lock:
                self._messages.clear()
                if not self._done.is_set():
                    self._messages.append(("veto", None))
        except Exception as exc:  # noqa: BLE001
            # Driver, model, and source errors belong in the owner's workspace.
            self._emit("error", str(exc) or type(exc).__name__)
