"""Choose a bounded field session and display its capture progress."""

import argparse
import time
import tkinter as tk
from tkinter import filedialog, ttk

from . import field

LOCAL = "Local sensors"
REPLAY = "Aria recording"
GLASSES = "Aria glasses"
_MODES = {"Camera": "image", "Microphone": "audio", "Camera and microphone": "paired"}
_PHASES = {
    "idle": "",
    "preparing": "Preparing the session…",
    "ready": "Check the selected sensors before starting.",
    "capturing": "Starting capture…",
    "reconnect": "Choose whether to reopen the selected devices.",
    "stopping": "Waiting for capture to stop…",
    "review": "Review the completed drafts before saving.",
}
_TIMED = {"capturing", "reconnect", "stopping"}
_PATH_OPTIONS = {"aria-replay", "aria-clock-alignment"}
_REACTION_KEYS = (("1", "positive"), ("2", "neutral"), ("3", "negative"))


class _FieldParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


class FieldSetupPanel(ttk.Frame):
    """Hand explicit capture and stop requests to the owner session controller."""

    def __init__(
        self,
        parent,
        on_start,
        on_stop,
        on_discard,
        *,
        on_begin,
        on_reconnect=None,
        on_reaction=None,
    ):
        super().__init__(parent, padding=10)
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_discard = on_discard
        self._on_reaction = on_reaction
        self._reaction_available = False
        self._phase = "idle"
        self._started_at = None
        self._timer = None
        self._fields = []
        self._defaults = []
        self._mode_disabled = {"image": [], "audio": []}
        self._parser = _FieldParser(add_help=False, allow_abbrev=False)
        field.add_arguments(self._parser)
        self.columnconfigure(0, weight=1)

        self.source = self._choice(self, 0, "Capture source", (LOCAL, REPLAY, GLASSES))
        timing = ttk.Frame(self)
        timing.grid(row=3, sticky="ew", pady=(8, 0))
        self.duration = self._entry(timing, 0, 0, "Session length (seconds)", "60")
        self.interval = self._entry(timing, 0, 1, "Sample interval (seconds)", "10")
        self.clip = self._entry(
            timing, 0, 2, "Microphone clip (seconds)", "2", disable_in="image"
        )

        self._sources = {name: ttk.Frame(self) for name in (LOCAL, REPLAY, GLASSES)}
        local = self._sources[LOCAL]
        self.mode = self._choice(local, 0, "Sensors", tuple(_MODES))
        self.camera = self._entry(local, 0, 1, "Camera index", "0", disable_in="audio")
        self.microphone = self._entry(
            local, 0, 2, "Microphone index (optional)", disable_in="image"
        )
        local_options = ttk.Frame(local)
        local_options.grid(row=2, column=0, columnspan=3, sticky="w")
        self.recover, _ = self._check(local_options, "Offer to reconnect if a device fails")
        replay = self._sources[REPLAY]
        self.recording = self._file(replay, 0, "Recording file", "VRS recording", "*.vrs")
        self.replay_origin = self._entry(replay, 2, 0, "First RGB time (UTC offset)", width=28)
        self.alignment = self._file(
            replay,
            4,
            "Clock alignment file (alternative to first RGB time)",
            "Alignment JSON",
            "*.json",
        )
        self.replay_channel = self._entry(replay, 2, 1, "Microphone channel", "0")
        self.replay_rate = self._entry(replay, 2, 2, "Sample rate (Hz)")
        glasses = self._sources[GLASSES]
        self.serial = self._entry(glasses, 0, 0, "Paired device serial")
        self.profile = self._entry(glasses, 0, 1, "Streaming profile")
        self.certificate = self._entry(glasses, 0, 2, "Certificate name")
        self.glasses_channel = self._entry(glasses, 2, 0, "Microphone channel", "0")
        self.glasses_rate = self._entry(glasses, 2, 1, "Sample rate (Hz)")
        self.live_origin = self._entry(glasses, 4, 0, "Live anchor time (optional)", width=28)
        self.live_counter = self._entry(glasses, 4, 1, "Anchor device time (ns)")
        self.hint = tk.StringVar(self)
        ttk.Label(self, textvariable=self.hint, wraplength=585).grid(
            row=4, sticky="w", pady=(5, 0)
        )

        options = ttk.Frame(self)
        options.grid(row=5, sticky="w", pady=(8, 0))
        sampling = ttk.Frame(options)
        sampling.grid(row=0, sticky="w")
        privacy = ttk.Frame(options)
        privacy.grid(row=1, sticky="w")
        self.episodes, _ = self._check(sampling, "Group related samples")
        self.visual_memory, visual_button = self._check(sampling, "Visual memory")
        self.audio_memory, audio_button = self._check(sampling, "Sound summary")
        self._mode_disabled["audio"].append(visual_button)
        self._mode_disabled["image"].append(audio_button)
        self.bystander, _ = self._check(privacy, "Public stop control", default=True)
        self.gaze_memory, self.gaze_memory_button = self._check(privacy, "Gaze appearance")

        buttons = ttk.Frame(self)
        buttons.grid(row=6, sticky="w", pady=(8, 0))
        self.prepare_button = ttk.Button(buttons, text="Prepare session", command=self.prepare)
        self.start_button = ttk.Button(buttons, text="Start sampling", command=on_begin)
        self.stop_button = ttk.Button(buttons, text="Stop and review", command=on_stop)
        self.discard_button = ttk.Button(buttons, text="Discard session", command=on_discard)
        self.reconnect_button = ttk.Button(
            buttons, text="Reconnect devices", command=on_reconnect
        )
        session_buttons = (
            self.prepare_button,
            self.start_button,
            self.stop_button,
            self.discard_button,
            self.reconnect_button,
        )
        for button in session_buttons:
            button.pack(side="left", padx=(0, 5))

        self.message = tk.StringVar(self)
        ttk.Label(self, textvariable=self.message, wraplength=585, justify="left").grid(
            row=7, sticky="w", pady=(6, 0)
        )
        progress_area = ttk.Frame(self)
        progress_area.grid(row=8, sticky="ew", pady=(4, 0))
        progress_area.columnconfigure(0, weight=1)
        self.progress = ttk.Progressbar(progress_area, maximum=100, mode="determinate")
        self.progress.grid(row=0, column=0, sticky="ew")
        self.elapsed = tk.StringVar(self)
        ttk.Label(progress_area, textvariable=self.elapsed, width=16, anchor="e").grid(
            row=0, column=1, sticky="e"
        )
        self._reaction_controls = ttk.Frame(self)
        self._reaction_controls.grid(row=9, sticky="ew", pady=(6, 0))
        ttk.Label(self._reaction_controls, text="Reaction for review").pack(
            side="left", padx=(0, 6)
        )
        self.reaction_feedback = tk.StringVar(self)
        self.reaction_buttons = {}
        for key, reaction in _REACTION_KEYS:
            button = ttk.Button(
                self._reaction_controls,
                text=f"{reaction.title()} ({key})",
                command=lambda value=reaction: self._mark_reaction(value),
            )
            button.pack(side="left", padx=(0, 5))
            self.reaction_buttons[reaction] = button
        ttk.Label(self._reaction_controls, textvariable=self.reaction_feedback).pack(side="left")
        if on_reaction is not None:
            for widget in (
                self,
                *self._fields,
                *session_buttons,
                *self.reaction_buttons.values(),
            ):
                for key, reaction in _REACTION_KEYS:
                    widget.bind(
                        f"<KeyPress-{key}>",
                        lambda _event, value=reaction: self._mark_reaction(value),
                        add="+",
                    )
        self.bind("<Unmap>", lambda _event: self.reaction_feedback.set(""), add="+")
        self._trace_ids = [
            (variable, variable.trace_add("write", self._configure_source))
            for variable in (self.source, self.mode)
        ]
        self.bind("<Destroy>", self._destroyed)
        self.set_state("idle")

    def _variable(self, default):
        variable = tk.StringVar(self, value=default)
        self._defaults.append((variable, default))
        return variable

    def _choice(self, parent, row, label, choices):
        variable = self._variable(choices[0])
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
        dropdown = ttk.Combobox(
            parent, textvariable=variable, values=choices, state="readonly", width=23
        )
        dropdown.grid(row=row + 1, column=0, padx=(0, 8), sticky="w")
        self._fields.append(dropdown)
        return variable

    def _entry(self, parent, row, column, label, default="", *, width=15, disable_in=None):
        variable = self._variable(default)
        ttk.Label(parent, text=label).grid(row=row, column=column, sticky="w", padx=(0, 8))
        entry = ttk.Entry(parent, textvariable=variable, exportselection=False, width=width)
        entry.grid(row=row + 1, column=column, padx=(0, 8), sticky="ew")
        self._fields.append(entry)
        if disable_in is not None:
            self._mode_disabled[disable_in].append(entry)
        return variable

    def _file(self, parent, row, label, kind, pattern):
        label_widget = ttk.Label(parent, text=label)
        label_widget.grid(row=row, column=0, columnspan=3, sticky="w")
        value = self._variable("")
        entry = ttk.Entry(parent, textvariable=value, exportselection=False)
        entry.grid(row=row + 1, column=0, columnspan=2, padx=(0, 8), sticky="ew")
        button = ttk.Button(
            parent,
            text=f"Choose {kind}…",
            command=lambda: self._choose_file(value, kind, pattern),
        )
        button.grid(row=row + 1, column=2, sticky="w")
        self._fields.extend((entry, button))
        return value

    def _choose_file(self, target, kind, pattern):
        path = filedialog.askopenfilename(
            parent=self, title=f"Choose {kind}", filetypes=((kind, pattern), ("All files", "*"))
        )
        if path and self.winfo_exists() and self._phase == "idle":
            target.set(path)

    def _check(self, parent, label, *, default=False):
        variable = tk.BooleanVar(self, value=default)
        self._defaults.append((variable, default))
        button = ttk.Checkbutton(parent, text=label, variable=variable)
        button.pack(side="left", padx=(0, 8))
        self._fields.append(button)
        return variable, button

    def _mode(self):
        return _MODES[self.mode.get()] if self.source.get() == LOCAL else "paired"

    def _configure_source(self, *changed):
        source = self.source.get()
        if source not in self._sources:
            return
        for name, pane in self._sources.items():
            if name == source:
                pane.grid(row=2, sticky="ew", pady=(8, 0))
            else:
                pane.grid_remove()
        mode = self._mode()
        if changed and changed[0] == str(self.source):
            self.gaze_memory.set(False)
        if source == LOCAL:
            self.gaze_memory_button.pack_forget()
        else:
            self.gaze_memory_button.pack(side="left", padx=(0, 8))
        hint = {
            LOCAL: (
                "Only the selected camera will activate."
                if mode == "image"
                else "Leave the microphone index empty to use the system input."
            ),
            REPLAY: "Enter a time such as 2026-01-07T12:00:00Z or choose the measured alignment file.",
            GLASSES: "The streaming profile controls which sensors activate. Check consent for the full profile.",
        }
        self.hint.set(hint[source])
        enabled = self._phase == "idle"
        if changed and enabled:
            self.message.set("")
        for widget in self._fields:
            widget.state(["!disabled" if enabled else "disabled"])
        if enabled:
            for widget in self._mode_disabled.get(mode, ()):
                widget.state(["disabled"])
        self._update_reaction_controls()

    def _can_mark_reaction(self):
        return (
            self._on_reaction is not None
            and self._reaction_available
            and self._phase == "capturing"
            and self.source.get() in {LOCAL, GLASSES}
        )

    def _update_reaction_controls(self):
        if self._can_mark_reaction():
            self._reaction_controls.grid()
            state = "!disabled"
        else:
            self._reaction_controls.grid_remove()
            self.reaction_feedback.set("")
            state = "disabled"
        for button in self.reaction_buttons.values():
            button.state([state])

    def set_reaction_available(self, available):
        """Enable owner marks while the live worker can receive one."""
        self._reaction_available = bool(available) and self._phase == "capturing"
        self._update_reaction_controls()

    def _mark_reaction(self, reaction):
        if not self._can_mark_reaction() or not self._reaction_controls.winfo_viewable():
            return None
        accepted = self._on_reaction(reaction)
        if self.winfo_exists() and self._can_mark_reaction():
            self.reaction_feedback.set(
                f"{reaction.title()} marked." if accepted else "Reaction mark unavailable."
            )
        return "break"

    def _arguments(self):
        mode = self._mode()
        values = {
            "mode": mode,
            "duration-seconds": self.duration.get(),
            "interval-seconds": self.interval.get(),
            "clip-seconds": self.clip.get() if mode != "image" else "2",
        }
        source = self.source.get()
        if source == LOCAL:
            if mode != "audio":
                values["camera-index"] = self.camera.get()
            if mode != "image" and self.microphone.get().strip():
                values["microphone-index"] = self.microphone.get()
        elif source == REPLAY:
            values.update(
                {
                    "aria-replay": self.recording.get(),
                    "aria-rate": self.replay_rate.get(),
                    "aria-channel": self.replay_channel.get(),
                }
            )
            self._optional(values, "aria-first-frame-at", self.replay_origin)
            self._optional(values, "aria-clock-alignment", self.alignment)
        else:
            values.update(
                {
                    "aria-serial": self.serial.get(),
                    "aria-profile": self.profile.get(),
                    "aria-cert-name": self.certificate.get(),
                    "aria-rate": self.glasses_rate.get(),
                    "aria-channel": self.glasses_channel.get(),
                }
            )
            self._optional(values, "aria-first-frame-at", self.live_origin)
            self._optional(values, "aria-anchor-device-ns", self.live_counter)
        missing = {
            "aria-replay": "Choose a local VRS recording.",
            "aria-rate": "Enter the microphone sample rate for the Aria profile or recording.",
            "aria-channel": "Enter the Aria microphone channel.",
        }
        for key, message in missing.items():
            if key in values and not values[key].strip():
                raise ValueError(message)
        arguments = [
            f"--{key}={value if key in _PATH_OPTIONS else value.strip()}"
            for key, value in values.items()
        ]
        if self.episodes.get():
            arguments.append("--episodes")
        if self.bystander.get():
            arguments.append("--bystander-control")
        if source == LOCAL and self.recover.get():
            arguments.append("--recover-devices")
        if self.audio_memory.get() and mode != "image":
            arguments.append("--audio-memory")
        if self.visual_memory.get() and mode != "audio":
            arguments.append("--visual-memory")
        if source != LOCAL and self.gaze_memory.get():
            arguments.append("--aria-gaze-memory")
        return self._parser.parse_args(arguments)

    @staticmethod
    def _optional(values, key, variable):
        text = variable.get()
        if text.strip():
            values[key] = text

    def prepare(self):
        if self._phase != "idle":
            return
        try:
            arguments = self._arguments()
            self._on_start(arguments)
        except (ValueError, OSError, RuntimeError) as exc:
            self.message.set(str(exc))

    def set_state(self, phase, message=""):
        """Set available actions for the current owner session phase."""
        if phase == "ready" and self.bystander.get() and not message:
            message = "Place the public stop control where people nearby can see and reach it."
        self.message.set(message or _PHASES[phase])
        if phase == "capturing" and self._started_at is None:
            self._started_at = time.monotonic()
            self.progress.configure(maximum=100, value=0)
            self._tick()
        elif phase not in _TIMED:
            self._cancel_timer()
            self._started_at = None
            self.elapsed.set("")
            if phase == "idle":
                self.progress.configure(maximum=100, value=0)
        self._phase = phase
        if phase != "capturing":
            self._reaction_available = False
        self._configure_source()
        self.prepare_button.state(["!disabled" if phase == "idle" else "disabled"])
        self.start_button.state(["!disabled" if phase == "ready" else "disabled"])
        self.stop_button.state(
            ["!disabled" if phase in {"capturing", "reconnect"} else "disabled"]
        )
        self.discard_button.state(["disabled" if phase == "idle" else "!disabled"])
        if phase == "reconnect":
            self.reconnect_button.pack(side="left", padx=(0, 5))
            self.reconnect_button.state(["!disabled"])
        else:
            self.reconnect_button.state(["disabled"])
            self.reconnect_button.pack_forget()

    def show_progress(self, message, *, completed=None, total=None):
        """Show the latest slot status while capture or shutdown is active."""
        if self._phase in {"capturing", "stopping"}:
            self.message.set(message)
            if completed is not None and total:
                self.progress.configure(maximum=total, value=completed)

    def _tick(self):
        seconds = int(time.monotonic() - self._started_at)
        minutes, seconds = divmod(seconds, 60)
        self.elapsed.set(f"Elapsed {minutes}:{seconds:02d}")
        self._timer = self.after(1000, self._tick)

    def _cancel_timer(self):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None

    def clear(self):
        """Clear all field inputs and progress when the owner session ends."""
        self.set_state("idle")
        for variable, default in self._defaults:
            variable.set(default)

    def _destroyed(self, event):
        if event.widget is self:
            self._cancel_timer()
            for variable, token in self._trace_ids:
                variable.trace_remove("write", token)
