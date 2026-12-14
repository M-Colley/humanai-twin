"""Private, owner-initiated reminder review and local file matching."""

import tkinter as tk
from contextlib import contextmanager
from tkinter import messagebox, ttk

from . import intentions
from .desktop import _action, _display, _exists, _text
from .sensory_cue_ui import MediaCuePicker
from .vault import VaultError

_MODES = {"image": "Image", "audio": "Sound", "paired": "Both together"}


def _table(parent, row, columns, height):
    tree = ttk.Treeview(
        parent,
        columns=[key for key, *_ in columns],
        show="headings",
        selectmode="browse",
        height=height,
    )
    for key, name, width in columns:
        tree.heading(key, text=name)
        tree.column(key, width=width, stretch=key == "description")
    tree.grid(row=row, column=0, sticky="nsew")
    bar = ttk.Scrollbar(parent, command=tree.yview)
    bar.grid(row=row, column=1, sticky="ns")
    tree.configure(yscrollcommand=bar.set)
    return tree


def _readout(parent, row):
    text = _text(parent, height=3, readonly=True)
    text.grid(row=row, column=0, sticky="nsew", pady=(5, 0))
    bar = ttk.Scrollbar(parent, command=text.yview)
    bar.grid(row=row, column=1, sticky="ns", pady=(5, 0))
    text.configure(yscrollcommand=bar.set)
    return text


def _button(parent, text, function):
    button = ttk.Button(parent, text=text, command=_action(parent, function))
    button.pack(side="left", padx=(0, 4))
    return button


def _terms(record):
    lines = [
        record["text"],
        f"{_MODES[record['mode']]}   |   Expires {record['expires_at'] or 'never'}",
    ]
    if "source_id" in record:
        lines.append(f"Matched source {record['source_id']}   |   Score {record['score']:.3f}")
    return lines


class ReminderPanel(ttk.Frame):
    """Compose across library pages. Load reminder text only on explicit request."""

    def __init__(self, parent, workspace):
        super().__init__(parent, padding=6)
        self.workspace = workspace
        self.vault = workspace.vault
        self.edit_id = None
        self.revision = None
        self._rows = {}
        self.preview_data = None
        self.message = tk.StringVar(self)
        self.mode = tk.StringVar(self, value="image")
        self.expiry = tk.StringVar(self)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        nav = ttk.Frame(self)
        nav.grid(row=0, sticky="ew", pady=(0, 6))
        _button(nav, "Compose", self.compose)
        self.show_button = _button(nav, "Show saved", self.show_saved)
        self.heading = ttk.Label(nav, font="TkHeadingFont")
        self.heading.pack(side="left", padx=6)
        self.form = ttk.Frame(self)
        self.results = ttk.Frame(self)
        for page in (self.form, self.results):
            page.columnconfigure(0, weight=1)
            page.grid(row=1, sticky="nsew")
        self._build_form()
        self._build_results()
        self.compose()
        self._traces = [
            (var, var.trace_add("write", self._edited))
            for var in (self.message, self.mode, self.expiry)
        ]

    def _build_form(self):
        pane = self.form
        pane.rowconfigure(2, weight=1)
        pane.rowconfigure(5, weight=1)
        ttk.Label(
            pane,
            text="Select a source in Experiences, then add it here. Each source needs recall permission.",
            wraplength=570,
        ).grid(row=0, sticky="w")
        bar = ttk.Frame(pane)
        bar.grid(row=1, sticky="ew", pady=(3, 5))
        self.target_button = _button(bar, "Use as trigger", lambda: self.add_source(False))
        self.avoid_button = _button(bar, "Use as exception", lambda: self.add_source(True))
        self.remove_button = _button(bar, "Remove selected", self.remove_source)
        self.examples = _table(
            pane,
            2,
            (
                ("role", "Role", 86),
                ("time", "Recorded (UTC)", 135),
                ("description", "Example", 250),
            ),
            height=2,
        )
        note = ttk.Frame(pane)
        note.grid(row=3, sticky="ew", pady=(6, 3))
        note.columnconfigure(1, weight=1)
        ttk.Label(note, text="Remind me to").grid(row=0, column=0, padx=(0, 6))
        self.entry = ttk.Entry(note, textvariable=self.message, exportselection=False)
        self.entry.grid(row=0, column=1, sticky="ew")
        self.entry.bind("<Return>", lambda _: _action(self, self.preview)())
        options = ttk.Frame(pane)
        options.grid(row=4, sticky="ew")
        for mode, label in _MODES.items():
            ttk.Radiobutton(options, text=label, variable=self.mode, value=mode).pack(
                side="left", padx=(0, 4)
            )
        ttk.Label(options, text="Optional expiry (ISO 8601)").pack(side="left", padx=(4, 4))
        ttk.Entry(options, textvariable=self.expiry, width=23, exportselection=False).pack(
            side="left", fill="x", expand=True
        )
        self.review = _readout(pane, 5)
        actions = ttk.Frame(pane)
        actions.grid(row=6, sticky="w", pady=(6, 0))
        self.preview_button = _button(actions, "Preview", self.preview)
        self.save_button = _button(actions, "Save reminder", self.save)
        self.save_button.state(["disabled"])
        self.cancel_button = _button(actions, "Clear draft", self._clear_form)

    def _build_results(self):
        pane = self.results
        pane.rowconfigure(2, weight=1)
        pane.rowconfigure(3, weight=1)
        ttk.Label(
            pane,
            text="Check an image, a WAV recording or both on this device. The cue stays in memory until cleared.",
            wraplength=570,
        ).grid(row=0, sticky="w")
        bar = ttk.Frame(pane)
        bar.grid(row=1, sticky="ew", pady=(6, 6))
        self.cue_picker = MediaCuePicker(bar, self._clear_results)
        self.cue_picker.pack(side="left", padx=(0, 4))
        self.check_button = _button(bar, "Check cue", self.check)
        self.check_button.state(["disabled"])
        _button(bar, "Clear cue", self.cue_picker.clear)
        self.saved = _table(
            pane,
            2,
            (("status", "Status", 85), ("mode", "Cue", 115), ("description", "Reminder", 280)),
            height=4,
        )
        self.details = _readout(pane, 3)
        self.saved.bind("<<TreeviewSelect>>", lambda _: _action(self, self._detail)())
        bottom = ttk.Frame(pane)
        bottom.grid(row=4, sticky="ew", pady=(6, 0))
        self.edit_button = _button(bottom, "Edit selected", self.edit)
        self.finish_button = _button(bottom, "Done or cancel…", self.finish)
        ttk.Label(bottom, text="Removing a reminder keeps its sources.").pack(side="left", padx=4)

    def _edited(self, *_):
        self.preview_data = None
        self.save_button.state(["disabled"])
        _display(self.review, "")
        self._clear_results()

    def _clear_form(self):
        self.edit_id = None
        self.message.set("")
        self.expiry.set("")
        self.mode.set("image")
        self.examples.delete(*self.examples.get_children())
        self._update_labels()

    def _clear_results(self):
        self._rows.clear()
        self.revision = None
        self.saved.delete(*self.saved.get_children())
        _display(self.details, "")
        self.edit_button.state(["disabled"])
        self.finish_button.state(["disabled"])
        self.check_button.state(["!disabled" if self.cue_picker.cue else "disabled"])

    def invalidate(self):
        self._clear_form()
        self.compose()

    def close(self):
        self.invalidate()
        for var, trace in self._traces:
            var.trace_remove("write", trace)

    @contextmanager
    def _current(self):
        # The workspace revision pins every selected source across page changes.
        current = self.workspace.library_revision
        try:
            if self.vault.revision() != current:
                raise VaultError("The library changed. Review the current examples.")
            yield current
        except (KeyError, ValueError) as exc:
            # A concurrent change can interrupt validation inside plan, save or check.
            if not isinstance(exc, (VaultError, KeyError)) and self.vault.revision() == current:
                raise
            self.invalidate()
            self.workspace.refresh()
            raise VaultError("The library changed. Review the current examples.") from None

    def compose(self):
        self.results.grid_remove()
        self.form.grid()
        self.cue_picker.clear(notify=False)
        self._clear_results()
        self._update_labels()

    def _update_labels(self):
        self.heading.configure(text="Edit reminder" if self.edit_id else "Create a reminder")
        self.save_button.configure(text="Save changes" if self.edit_id else "Save reminder")
        self.cancel_button.configure(text="Cancel edit" if self.edit_id else "Clear draft")

    def _insert_example(self, row, avoid):
        self.examples.insert(
            "",
            "end",
            iid=row["id"],
            values=(
                "Exception" if avoid else "Trigger",
                row["occurred_at"][:16].replace("T", " "),
                " ".join(row["description"].split()),
            ),
        )

    def add_source(self, avoid):
        uid = self.workspace._selected()
        with self._current() as revision:
            row = self.vault.get(uid)
            if "recall" not in row.get("uses", ()):
                raise ValueError("Choose an experience with recall permission.")
            with self.vault.guard_revision(revision):
                if self.examples.exists(uid):
                    raise ValueError(
                        "This experience is already included. Remove it to change its role."
                    )
                self._edited()
                self._insert_example(row, avoid)
                self.examples.selection_set(uid)
                self.examples.see(uid)

    def remove_source(self):
        if selected := self.examples.selection():
            self.examples.delete(*selected)
            self._edited()

    def _arguments(self):
        groups = {"Trigger": [], "Exception": []}
        for uid in self.examples.get_children():
            groups[self.examples.set(uid, "role")].append(uid)
        return dict(
            text=self.message.get(),
            mode=self.mode.get(),
            expires_at=self.expiry.get().strip() or None,
            targets=groups["Trigger"],
            avoid=groups["Exception"],
            replace_id=self.edit_id,
        )

    def preview(self):
        self._edited()
        with self._current() as revision:
            plan = intentions.plan(self.vault, **self._arguments())
            if plan["revision"] != revision:
                raise VaultError("Review the current sources.")
            lines = _terms(plan)
            blocked = plan["suppressed_targets"]
            if len(blocked) == len(plan["targets"]):
                lines.insert(
                    0, "Every exact trigger was blocked by an exception. Review your examples."
                )
            elif blocked:
                lines.insert(
                    0,
                    f"Exceptions blocked {len(blocked)} of {len(plan['targets'])} exact trigger examples.",
                )
            if plan["mode"] == "paired":
                lines.append("Both the image and sound must match the same example.")
            lines.append("Changing or forgetting a source removes this reminder.")
            for uid in self.examples.get_children():
                role = "Blocked trigger" if uid in blocked else self.examples.set(uid, "role")
                lines.append(f"{role}   {self.examples.set(uid, 'description')}   [{uid}]")
            with self.vault.guard_revision(revision):
                _display(self.review, "\n".join(lines))
                self.preview_data = plan
                self.save_button.state(["!disabled"])

    def save(self):
        if not self.preview_data:
            raise ValueError("Preview the reminder first.")
        with self._current():
            uid = intentions.save(
                self.vault, confirm=self.preview_data["preview_id"], **self._arguments()
            )
        self.workspace.refresh()
        self.show_saved(uid)
        self.workspace.status.set("Reminder saved in this vault.")

    def show_saved(self, selected=None, *, expected_revision=None):
        self._clear_results()
        self.cue_picker.clear()
        with self._current() as revision:
            if expected_revision is not None and revision != expected_revision:
                raise VaultError("The selected reminder changed.")
            result = intentions.inventory(self.vault)
            self._show(result["reminders"], result["revision"], selected, checking=False)

    def check(self):
        self._clear_results()
        cue = self.cue_picker.cue
        if cue is None:
            raise ValueError("Choose a local media cue first.")
        with self._current():
            result = intentions.check(self.vault, cue)
            self._show(result["matches"], result["revision"], None, checking=True)
        self.workspace.status.set("Cue checked locally. The vault is unchanged.")

    def _show(self, rows, revision, selected, *, checking):
        if revision != self.workspace.library_revision:
            raise VaultError("The vault changed.")
        with self.vault.guard_revision(revision):
            self.form.grid_remove()
            self.results.grid()
            self.revision = revision
            self.heading.configure(text="Cue matches" if checking else "Saved reminders")
            for row in rows:
                uid = row["id"]
                self._rows[uid] = row
                self.saved.insert(
                    "",
                    "end",
                    iid=uid,
                    values=(
                        "Match" if checking else row["status"].capitalize(),
                        _MODES[row["mode"]],
                        row["text"],
                    ),
                )
            if selected and not self.saved.exists(selected):
                raise VaultError("The reminder changed.")
            if rows:
                uid = selected or rows[0]["id"]
                self.saved.selection_set(uid)
                self.saved.focus(uid)
                self.saved.see(uid)
            else:
                _display(
                    self.details,
                    "No reminders matched this cue." if checking else "No saved reminders.",
                )
        if rows:
            self._detail()

    def _detail(self):
        selected = self.saved.selection()
        if not selected:
            self.edit_button.state(["disabled"])
            self.finish_button.state(["disabled"])
            if self._rows:
                _display(self.details, "")
            return
        uid = selected[0]
        with self._current() as revision:
            if revision != self.revision:
                raise VaultError("Review the current reminders.")
            row = self._rows[uid]
            lines = _terms(row)
            if "source_id" in row:
                lines.insert(2, self.vault.get(row["source_id"])["description"])
            if row.get("counterexample_score") is not None:
                lines.append(f"Closest exception scored {row['counterexample_score']:.3f}.")
            for key, label in (("targets", "Trigger"), ("avoid", "Exception")):
                for source in row.get(key, ()):
                    lines.append(
                        f"{label}   {self.vault.get(source)['description']}   [{source}]"
                    )
            with self.vault.guard_revision(revision):
                _display(self.details, "\n".join(lines))
                self.edit_button.state(["!disabled"])
                self.finish_button.state(["!disabled"])

    def edit(self):
        selected, revision = self.saved.selection(), self.revision
        if not selected or not revision:
            return
        if self.message.get() or self.expiry.get() or self.examples.get_children():
            if not messagebox.askyesno(
                "Edit reminder",
                "Discard your current draft to edit the selected reminder?",
                parent=self,
            ):
                return
        if not _exists(self) or revision != self.revision or selected != self.saved.selection():
            return
        with self._current():
            # A match contains only the winning source. Reopen all approved examples.
            row = self.vault.get(selected[0])
            sources = [self.vault.get(ref["id"]) for ref in row["references"]]
            with self.vault.guard_revision(revision):
                self._clear_form()
                self.edit_id = selected[0]
                self.message.set(row["text"])
                self.mode.set(row["mode"])
                self.expiry.set(row["expires_at"] or "")
                for index, source in enumerate(sources):
                    self._insert_example(source, index >= row["target_count"])
                self.compose()
                self.entry.focus_set()
                self.workspace.status.set("Preview your edits, then save changes or cancel.")

    def finish(self):
        selected = self.saved.selection()
        if not selected or not self.revision:
            return
        revision = self.revision
        if not messagebox.askyesno(
            "Done or cancel",
            "Delete the selected reminder? Its source experiences stay in the vault.",
            parent=self,
        ):
            return
        if not _exists(self) or revision != self.revision or self.saved.selection() != selected:
            return
        with self._current():
            intentions.finish(self.vault, selected[0], revision=revision)
        self.workspace.refresh()
        self.show_saved()
        self.workspace.status.set("Reminder removed.")
