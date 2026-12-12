"""Review one in-memory field observation in the authenticated desktop."""

import json
import tkinter as tk
from collections.abc import Mapping
from copy import deepcopy
from tkinter import ttk

from . import audio_memory, capture
from .desktop import _display, _exists, _text
from .episodes import ReviewStopped, describe_gaze_memory, remove_audio_memory, remove_gaze_memory
from .visual_memory import GAZE_VISUAL_MEMORY


class FieldReviewPanel(ttk.Frame):
    """Collect owner decisions. The session controller admits disclosure and persistence."""

    def __init__(self, parent, on_decision, status):
        super().__init__(parent, padding=10)
        self.on_decision = on_decision
        self.status = status
        self._draft = None
        self._disclose = None
        self._split_options = {}
        self._source_descriptions = {}
        self._source_notice = ""
        self.details = tk.StringVar(self)
        self.notice = tk.StringVar(self)
        self.reaction = tk.StringVar(self)
        self.permissions = {name: tk.BooleanVar(self) for name in capture.USES}
        self.split_sample = tk.StringVar(self)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        ttk.Label(self, textvariable=self.details, wraplength=620).grid(row=0, sticky="w")
        ttk.Label(self, textvariable=self.notice, wraplength=620).grid(row=1, sticky="w")
        ttk.Label(self, text="Description").grid(row=2, sticky="w", pady=(5, 0))
        self.description = _text(self, height=3)
        self.description.grid(row=3, sticky="nsew")
        ttk.Label(self, text="Tags (one per line)").grid(row=4, sticky="w", pady=(5, 0))
        self.tags = _text(self, height=2)
        self.tags.grid(row=5, sticky="ew")

        choices = ttk.Frame(self)
        choices.grid(row=6, sticky="w", pady=5)
        ttk.Label(choices, text="Your reaction").pack(side="left")
        self.reaction_input = ttk.Combobox(
            choices, textvariable=self.reaction, values=capture.REACTIONS, width=12
        )
        self.reaction_input.pack(side="left", padx=(4, 14))
        self.permission_inputs = []
        for name, label in (("recall", "Use for recall"), ("create", "Use for creation")):
            check = ttk.Checkbutton(choices, text=label, variable=self.permissions[name])
            check.pack(side="left")
            self.permission_inputs.append(check)

        feature_bar = ttk.Frame(self)
        feature_bar.grid(row=7, sticky="ew")
        ttk.Label(feature_bar, text="Encoded features").pack(side="left")
        self.clear_features_button = ttk.Button(
            feature_bar, text="Clear descriptive features", command=self.clear_features
        )
        self.clear_features_button.pack(side="right")
        self.remove_sound_button = ttk.Button(
            feature_bar, text="Remove sound summary", command=self.remove_sound
        )
        self.remove_sound_button.pack(side="right", padx=(0, 6))
        self.remove_gaze_button = ttk.Button(
            feature_bar, text="Remove gaze region", command=self.remove_gaze
        )
        self.remove_gaze_button.pack(side="right", padx=(0, 6))
        feature_details = ttk.Frame(self)
        feature_details.grid(row=8, sticky="ew")
        feature_details.columnconfigure(0, weight=1)
        self.features = _text(feature_details, height=2, readonly=True)
        self.features.grid(row=0, column=0, sticky="ew")
        scroll = ttk.Scrollbar(feature_details, orient="vertical", command=self.features.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.features.configure(yscrollcommand=scroll.set)
        self.sound = ttk.Label(self, wraplength=620, justify="left")
        self.sound.grid(row=9, sticky="w")

        self.split_controls = ttk.Frame(self)
        self.split_controls.grid(row=10, sticky="ew", pady=(5, 0))
        ttk.Label(self.split_controls, text="Split before").pack(side="left")
        self.split_input = ttk.Combobox(
            self.split_controls, state="readonly", textvariable=self.split_sample, width=14
        )
        self.split_input.pack(side="left", padx=4)
        self.split_input.bind("<<ComboboxSelected>>", self._select_source)
        self.split_button = ttk.Button(
            self.split_controls, text="Split draft", command=self.split
        )
        self.split_button.pack(side="left")
        ttk.Label(self.split_controls, text="Descriptions, tags and reactions reset.").pack(
            side="left", padx=(8, 0)
        )
        self.source = _text(self, height=1, readonly=True)
        self.source.grid(row=11, sticky="ew")

        actions = ttk.Frame(self)
        actions.grid(row=12, sticky="w", pady=(7, 0))
        self.save_button = ttk.Button(actions, text="Save observation", command=self.save)
        self.save_button.pack(side="left")
        self.discard_button = ttk.Button(
            actions, text="Discard observation", command=lambda: self._decide("discard")
        )
        self.discard_button.pack(side="left", padx=5)
        self.finish_button = ttk.Button(
            actions, text="Discard remaining", command=lambda: self._decide("discard_remaining")
        )
        self.finish_button.pack(side="left")
        self._reaction_trace = self.reaction.trace_add("write", self._show_notice)
        self.clear()

    def _set_editable(self, enabled):
        state = "normal" if enabled else "disabled"
        for entry in (self.description, self.tags):
            entry.configure(state=state)
        for widget in (
            *self.permission_inputs,
            self.save_button,
            self.discard_button,
            self.finish_button,
        ):
            widget.configure(state=state)
        self.reaction_input.configure(state="readonly" if enabled else "disabled")

    def present(self, draft, *, slots=(), notice=None, disclose=None):
        """Show an authorized draft. Recheck authority on later source selection."""
        self.clear()
        self._draft = deepcopy(draft)
        self._disclose = disclose
        self._set_editable(True)
        indices = tuple(slots)
        sequence = ""
        if len(indices) == 1:
            sequence = f"Sample {indices[0] + 1}"
        elif indices:
            sequence = f"Samples {indices[0] + 1} to {indices[-1] + 1}"
        self.details.set(
            "  ·  ".join(
                part for part in (sequence, draft["modality"], draft["occurred_at"]) if part
            )
        )
        self._source_notice = notice or ""
        self.description.insert("1.0", draft["description"])
        self.tags.insert("1.0", "\n".join(draft["tags"]))
        self.reaction.set(draft["reaction"])
        for name, flag in self.permissions.items():
            flag.set(name in draft["uses"])
        self._show_features()
        if len(indices) > 1:
            self._split_options = {f"Sample {index + 1}": index for index in indices[1:]}
            self.split_input.configure(state="readonly", values=tuple(self._split_options))
            self.split_button.state(["!disabled"])
            self.split_sample.set(next(iter(self._split_options)))
            self.split_controls.grid()
            if isinstance(slots, Mapping):
                self._source_descriptions = {
                    index: slots[index]["description"] for index in indices
                }
                self.source.grid()
                self._show_source()

    def clear(self):
        """Erase the draft and all private display state on stop, lock or progression."""
        self._draft = None
        self._disclose = None
        self._split_options.clear()
        self._source_descriptions.clear()
        self._source_notice = ""
        for label in (self.details, self.notice, self.reaction, self.split_sample):
            label.set("")
        for flag in self.permissions.values():
            flag.set(False)
        for entry in (self.description, self.tags):
            entry.configure(state="normal")
            entry.delete("1.0", "end")
        self._set_editable(False)
        self.split_input.configure(state="disabled", values=())
        self.split_button.state(["disabled"])
        self.split_controls.grid_remove()
        _display(self.source, "")
        self.source.grid_remove()
        self._show_features()

    def destroy(self):
        if _exists(self):
            self.clear()
            self.reaction.trace_remove("write", self._reaction_trace)
        super().destroy()

    def _show_notice(self, *_args):
        lines = [self._source_notice] if self._source_notice else []
        if self._draft is not None:
            mark = capture.field_reaction(self._draft["features"], self._draft["reaction"])
            if mark is not None:
                if self.reaction.get() == mark["value"]:
                    seconds = mark["offset_ms"] / 1000
                    lines.append(
                        f"Marked during capture for sample {mark['slot'] + 1}, "
                        f"{seconds:.3f} s after its host window opened."
                    )
                else:
                    lines.append("Saving the changed reaction clears its capture timing.")
        self.notice.set("\n".join(lines))

    def _show_features(self):
        values = self._draft["features"] if self._draft is not None else {}
        encoded = remove_gaze_memory(values)
        _display(
            self.features, json.dumps(encoded, ensure_ascii=False, indent=2) if encoded else ""
        )
        sound = audio_memory.descriptor_from(self._draft) if self._draft is not None else None
        summaries = [audio_memory.describe_audio(sound)] if sound is not None else []
        if self._draft is not None and (gaze := describe_gaze_memory(self._draft)):
            summaries.append(gaze)
        self.sound.configure(text="\n".join(summaries))
        if summaries:
            self.sound.grid()
        else:
            self.sound.grid_remove()
        descriptive = values.keys() - capture.capture_timing(values).keys()
        self.clear_features_button.configure(state="normal" if descriptive else "disabled")
        self.remove_sound_button.configure(
            state="normal" if "audio_memory" in values else "disabled"
        )
        if GAZE_VISUAL_MEMORY in values:
            self.remove_gaze_button.state(["!disabled"])
            self.remove_gaze_button.pack(side="right", padx=(0, 6))
        else:
            self.remove_gaze_button.state(["disabled"])
            self.remove_gaze_button.pack_forget()

    def _show_source(self):
        index = self._split_options.get(self.split_sample.get())
        _display(self.source, self._source_descriptions.get(index, ""))

    def _select_source(self, _event=None):
        if not self._source_descriptions:
            return
        _display(self.source, "")
        if self._disclose is None:
            self._show_source()
            return
        try:
            allowed = self._disclose(self._show_source)
        except ReviewStopped:
            allowed = False
            self.status.set("Review stopped. Pending observations were discarded.")
        if allowed is False and _exists(self):
            self.clear()

    def clear_features(self):
        if self._draft is not None:
            self._draft["features"] = capture.capture_timing(self._draft["features"])
            self._show_features()
            self._show_notice()

    def remove_sound(self):
        if self._draft is not None:
            self._draft["features"] = remove_audio_memory(self._draft["features"])
            self._show_features()

    def remove_gaze(self):
        if self._draft is None:
            return

        def remove():
            self._draft["features"] = remove_gaze_memory(self._draft["features"])
            self._show_features()

        if self._disclose is None:
            remove()
        elif self._disclose(remove) is False and _exists(self):
            self.clear()

    def _decide(self, action, value=None):
        draft = self._draft
        if draft is not None:
            outcome = self.on_decision(action, value)
            if self._draft is draft and outcome is not False and _exists(self):
                self.clear()

    def _uses(self):
        return [name for name, flag in self.permissions.items() if flag.get()]

    def save(self):
        if self._draft is None:
            return
        draft = deepcopy(self._draft)
        try:
            edited = capture.observation(
                self.description.get("1.0", "end-1c"),
                occurred_at=draft["occurred_at"],
                modality=draft["modality"],
                reaction=self.reaction.get(),
                tags=[
                    tag.strip()
                    for tag in self.tags.get("1.0", "end-1c").splitlines()
                    if tag.strip()
                ],
                uses=self._uses(),
                features=draft["features"],
            )
        except ValueError as exc:
            self.status.set(str(exc))
            return
        episode = draft["features"].get("episode")
        if episode is not None and edited["description"] != draft["description"]:
            episode["description_line_slots"] = []
        for field in ("description", "reaction", "tags", "uses", "features"):
            draft[field] = edited[field]
        self._decide("save", draft)

    def split(self):
        index = self._split_options.get(self.split_sample.get())
        if index is not None and self._draft is not None:
            draft = deepcopy(self._draft)
            draft["uses"] = self._uses()
            self._decide("split", (index, draft))
