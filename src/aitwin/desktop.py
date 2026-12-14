"""Participant-facing desktop application. Importing this module opens no devices."""

from __future__ import annotations

import io
import json
import os
import tkinter as tk
from copy import deepcopy
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from . import audio_memory, capture
from .history import _instant, is_preference_event, is_preference_reset
from .images import save_generated_png
from .model import PersonalModel, generate_scene
from .vault import Vault, VaultError, _same_snapshot

LIBRARY_PAGE_SIZE = 100
_FIELD_RETIRING = "Stopping the field session and releasing its devices."


def _text(parent, *, height, readonly=False):
    widget = tk.Text(
        parent,
        height=height,
        width=32,
        wrap="word",
        undo=False,
        exportselection=False,
        font="TkTextFont",
        padx=6,
        pady=4,
    )
    # Tab moves between fields throughout the participant interface.
    widget.bind("<Tab>", lambda event: _focus(event.widget.tk_focusNext()))
    widget.bind("<Shift-Tab>", lambda event: _focus(event.widget.tk_focusPrev()))
    if readonly:
        widget.configure(state="disabled")
    return widget


def _focus(widget):
    widget.focus_set()
    return "break"


def _display(widget, value):
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", value)
    widget.configure(state="disabled")


def _exists(widget):
    try:
        return bool(widget.winfo_exists())
    except tk.TclError:
        return False


def _prompt_known_before(parent, current):
    entered = simpledialog.askstring(
        "Knowledge cutoff",
        "Use retained record versions saved before this time.\n"
        "Use an ISO 8601 time with a UTC offset. Leave blank for current evidence.",
        initialvalue=current or "",
        parent=parent,
    )
    if entered is None or not _exists(parent):
        return current
    value = entered.strip()
    return _instant(value).isoformat() if value else None


def _action(parent, fn):
    def run():
        if not _exists(parent):
            return None
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            # Present backend and device driver errors at the participant action boundary.
            if _exists(parent):
                messagebox.showerror("AI Twin", str(exc) or type(exc).__name__, parent=parent)

    return run


class Desktop:
    def __init__(self, root, path):
        self.root = root
        self.path = tk.StringVar(root, value=str(Path(path).expanduser()))
        self.password = tk.StringVar(root)
        self.field_alert = tk.StringVar(root)
        self._retired_field_job = None
        self.session = None
        self.gate = None
        root.title("AI Twin")
        root.geometry("900x690")
        root.minsize(700, 550)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Control-l>", lambda _: self.lock())
        self._show_gate()

    def _show_gate(self):
        self.gate = ttk.Frame(self.root, padding=24)
        self.gate.grid(sticky="nsew")
        panel = ttk.Frame(self.gate)
        panel.pack(anchor="center", expand=True, fill="x", padx=32)
        panel.columnconfigure(0, weight=1)
        ttk.Label(panel, text="Your experience vault", font="TkHeadingFont").grid(
            row=0, column=0, sticky="w", pady=(0, 12)
        )
        ttk.Label(panel, text="Vault file").grid(row=1, column=0, sticky="w")
        ttk.Entry(panel, textvariable=self.path).grid(row=2, column=0, sticky="ew")
        paths = ttk.Frame(panel)
        paths.grid(row=2, column=1, padx=(6, 0))
        for text, create in (("Open file…", False), ("New file…", True)):
            ttk.Button(paths, text=text, command=lambda c=create: self._browse(c)).pack(
                side="left"
            )
        ttk.Label(panel, text="Passphrase").grid(row=3, column=0, sticky="w", pady=(12, 0))
        entry = ttk.Entry(panel, textvariable=self.password, show="●", exportselection=False)
        entry.grid(row=4, column=0, sticky="ew")
        buttons = ttk.Frame(panel)
        buttons.grid(row=5, column=0, sticky="w", pady=12)
        for text, create in (("Unlock vault", False), ("Create vault", True)):
            ttk.Button(
                buttons, text=text, command=_action(panel, lambda c=create: self.unlock(c))
            ).pack(side="left", padx=(0, 6))
        ttk.Label(panel, textvariable=self.field_alert, wraplength=530).grid(
            row=6, column=0, columnspan=2, sticky="w"
        )
        entry.bind("<Return>", lambda _: _action(panel, lambda: self.unlock(False))())
        entry.focus_set()

    def _browse(self, create):
        if create:
            chosen = filedialog.asksaveasfilename(
                parent=self.root,
                title="New vault file",
                defaultextension=".db",
                confirmoverwrite=False,
            )
        else:
            chosen = filedialog.askopenfilename(parent=self.root, title="Open vault file")
        if chosen:
            self.path.set(chosen)

    def unlock(self, create):
        password = self.password.get()
        self.password.set("")
        path = Path(self.path.get()).expanduser()
        if create:
            repeated = simpledialog.askstring(
                "Create vault", "Repeat your new passphrase", show="●", parent=self.root
            )
            if repeated is None:
                return
            if repeated != password:
                raise ValueError("The passphrases must match.")
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        vault = (Vault.create if create else Vault.open)(path, password)
        try:
            self.session = Workspace(
                self.root, vault, path, self.lock, self._reserve_field, self._retire_field
            )
        except BaseException:
            vault.close()
            raise
        self.gate.destroy()
        self.gate = None
        self.session.grid(sticky="nsew")
        self.session.status.set(self.field_alert.get())

    def _reserve_field(self):
        if self._retired_field_job is not None:
            raise ValueError("Wait for the previous field session to release its devices.")
        self.field_alert.set("")

    def _retire_field(self, job):
        self._retired_field_job = job
        self.field_alert.set(_FIELD_RETIRING)
        self.root.after(60, self._check_retired_field)

    def _check_retired_field(self):
        job = self._retired_field_job
        if not job.finished:
            self.root.after(60, self._check_retired_field)
            return
        self._retired_field_job = None
        message = (
            "Check the glasses and stop any active stream." if job.shutdown_unconfirmed else ""
        )
        self.field_alert.set(message)
        if self.session is not None and (message or self.session.status.get() == _FIELD_RETIRING):
            self.session.status.set(message)

    def lock(self):
        if self.session is not None:
            self.session.end()
            self.session = None
            self._show_gate()
        self.password.set("")

    def close(self):
        if self.session is not None:
            self.session.end()
            self.session = None
        self.password.set("")
        self.root.destroy()


class Workspace(ttk.Frame):
    def __init__(self, root, vault, path, lock, reserve_field, retire_field):
        super().__init__(root, padding=10)
        self.vault = vault
        self._lock_vault = lock
        self.preference_detail = None
        self.edit_id = None
        self.base = {}
        self.brief_query = None
        self.known_before = None
        self.library_revision = None
        self.library_offset = 0
        self.library_page_count = 0
        self.models = {"image": "", "audio": ""}
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        bar = ttk.Frame(self)
        bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(bar, text=path.name, font="TkHeadingFont").pack(side="left")
        ttk.Button(bar, text="Lock vault  (Ctrl+L)", command=lock).pack(side="right")
        self.copy_button = ttk.Button(
            bar, text="Copy with a new passphrase…", command=_action(self, self.copy_vault)
        )
        self.copy_button.pack(side="right", padx=6)
        self.tabs = ttk.Notebook(self)
        self.tabs.grid(row=1, column=0, sticky="nsew")
        self.tabs.enable_traversal()
        self.editor, self.library, self.search = (
            ttk.Frame(self.tabs, padding=10) for _ in range(3)
        )
        for pane, label in (
            (self.editor, "Capture and review"),
            (self.library, "Library"),
            (self.search, "Recall and create"),
        ):
            self.tabs.add(pane, text=label, underline=0)
        self.status = tk.StringVar(self)
        ttk.Label(self, textvariable=self.status, anchor="w").grid(
            row=2, sticky="ew", pady=(7, 0)
        )
        self._build_editor()
        self._build_library_views()
        self._build_library()
        self._build_search()
        from .activity_ui import ActivityPanel
        from .field_session_ui import FieldSessionPane

        self.activity = ActivityPanel(
            self.tabs,
            vault,
            self.status,
            self.refresh,
            choose_cutoff=self.choose_knowledge_cutoff,
        )
        self.tabs.add(self.activity, text="Personal activity")
        self.field_session = FieldSessionPane(
            self.tabs,
            vault,
            self.status,
            self.refresh,
            reserve=reserve_field,
            retire=retire_field,
            models=lambda: self.models,
        )
        self.tabs.add(self.field_session, text="Field session")
        self.load_draft({})
        self.refresh()
        self.poll = self.after(1500, self._check_library)

    def _button(self, parent, label, fn):
        button = ttk.Button(parent, text=label, command=_action(self, fn))
        button.pack(side="left", padx=(0, 4))
        return button

    def copy_vault(self):
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Choose a new vault file",
            defaultextension=".db",
            confirmoverwrite=False,
        )
        if not path:
            return
        if os.path.lexists(path):
            raise FileExistsError("Choose an unused filename for the vault copy.")
        title = "Copy with a new passphrase"
        password = simpledialog.askstring(title, "Passphrase for the copy", show="*", parent=self)
        if password is None:
            return
        if not password:
            raise ValueError("Enter a nonempty passphrase for the vault copy.")
        repeated = simpledialog.askstring(title, "Repeat the passphrase", show="*", parent=self)
        if repeated is None:
            return
        if password != repeated:
            raise ValueError("The passphrases must match.")
        self.vault.rekey(path, password)
        self.status.set(f"Copied vault to {path}.")

    def _build_editor(self):
        pane = self.editor
        pane.columnconfigure(0, weight=1)
        pane.rowconfigure(4, weight=1)
        inputs = ttk.Frame(pane)
        inputs.grid(row=0, sticky="w")
        for label, source in (
            ("New note", "note"),
            ("Open image…", "image"),
            ("Open WAV…", "audio"),
            ("Camera frame", "camera"),
            ("Record 5 seconds", "microphone"),
        ):
            self._button(inputs, label, lambda src=source: self.preview(src))
        options = ttk.Menubutton(inputs, text="Local models ▾")
        menu = tk.Menu(options, tearoff=False)
        self.visual_capture = tk.BooleanVar(self, value=False)
        self.audio_capture = tk.BooleanVar(self, value=False)
        menu.add_checkbutton(
            label="Encode spatial patterns for personal images", variable=self.visual_capture
        )
        menu.add_checkbutton(label="Encode broad sound bands", variable=self.audio_capture)
        for modality, label in (
            ("image", "Visual classifier or caption model…"),
            ("audio", "Vosk folder…"),
        ):
            menu.add_command(label=label, command=lambda m=modality: self.choose_model(m))
        menu.add_command(label="Clear model folders", command=self.clear_models)
        options.configure(menu=menu)
        options.pack(side="left")
        self.heading = tk.StringVar(pane)
        ttk.Label(pane, textvariable=self.heading, font="TkHeadingFont", wraplength=660).grid(
            row=1, sticky="w", pady=(12, 2)
        )
        self.details = tk.StringVar(pane)
        ttk.Label(pane, textvariable=self.details, wraplength=660).grid(row=2, sticky="w")
        ttk.Label(pane, text="Description").grid(row=3, sticky="w", pady=(8, 0))
        self.description = _text(pane, height=4)
        self.description.grid(row=4, sticky="nsew")
        ttk.Label(pane, text="Tags (one per line)").grid(row=5, sticky="w", pady=(6, 0))
        self.tag_text = _text(pane, height=2)
        self.tag_text.grid(row=6, sticky="ew")
        choices = ttk.Frame(pane)
        choices.grid(row=7, sticky="w", pady=6)
        self.reaction = tk.StringVar(pane)
        ttk.Label(choices, text="Your reaction").pack(side="left")
        ttk.Combobox(
            choices,
            textvariable=self.reaction,
            values=capture.REACTIONS,
            state="readonly",
            width=12,
        ).pack(side="left", padx=(4, 16))
        self.permissions = {p: tk.BooleanVar(pane) for p in capture.USES}
        for name, label in (("recall", "Use for recall"), ("create", "Use for creation")):
            ttk.Checkbutton(choices, text=label, variable=self.permissions[name]).pack(
                side="left"
            )
        feature_bar = ttk.Frame(pane)
        feature_bar.grid(row=8, sticky="ew")
        ttk.Label(feature_bar, text="Encoded features").pack(side="left")
        ttk.Button(feature_bar, text="Clear features", command=self.clear_features).pack(
            side="right"
        )
        self.remove_audio_button = ttk.Button(
            feature_bar, text="Remove sound summary", command=self.remove_audio_memory
        )
        self.remove_audio_button.pack(side="right", padx=(0, 6))
        self.remove_gaze_button = ttk.Button(
            feature_bar, text="Remove gaze region", command=self.remove_gaze_memory
        )
        self.features = _text(pane, height=2, readonly=True)
        self.features.grid(row=9, sticky="ew")
        self.audio_details = ttk.Label(pane, wraplength=660, justify="left")
        self.audio_details.grid(row=10, sticky="w")
        actions = ttk.Frame(pane)
        actions.grid(row=11, sticky="w", pady=(8, 0))
        self.save_button = self._button(actions, "Save experience", self.save)
        self._button(actions, "Discard draft", self.discard)

    def _build_library_views(self):
        from .intention_ui import ReminderPanel
        from .replay_blocks_ui import ReplayBlocksPanel
        from .withdraw_ui import WithdrawalPanel

        self.library.columnconfigure(0, weight=1)
        self.library.rowconfigure(0, weight=1)
        self.library_views = ttk.Notebook(self.library)
        self.library_views.grid(sticky="nsew")
        self.experiences = ttk.Frame(self.library_views, padding=6)
        self.withdrawal = WithdrawalPanel(
            self.library_views, self.vault, self.status, self.refresh
        )
        self.replay_blocks = ReplayBlocksPanel(
            self.library_views, self.vault, self.status, self.refresh
        )
        self.reminders = ReminderPanel(self.library_views, self)
        for pane, label in (
            (self.experiences, "Experiences"),
            (self.withdrawal, "Withdraw interval"),
            (self.replay_blocks, "Replay protections"),
            (self.reminders, "Reminders"),
        ):
            self.library_views.add(pane, text=label)

    def _build_library(self):
        pane = self.experiences
        pane.rowconfigure(0, weight=1)
        pane.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            pane,
            columns=("time", "kind", "description", "uses"),
            show="headings",
            selectmode="browse",
            height=7,
        )
        for key, name, width in (
            ("time", "Recorded (UTC)", 142),
            ("kind", "Type", 76),
            ("description", "Description", 300),
            ("uses", "Allowed uses", 110),
        ):
            self.tree.heading(key, text=name)
            self.tree.column(key, width=width, minwidth=45, stretch=key == "description")
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(pane, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        bar = ttk.Frame(pane)
        bar.grid(row=1, column=0, sticky="w", pady=(8, 0))
        self._button(bar, "Review selected", self.review)
        self.review_id_button = self._button(bar, "Review by ID…", self.review_by_id)
        self._button(bar, "Forget selected…", self.forget)
        self.forget_and_block_button = self._button(
            bar, "Forget and block…", self.forget_and_block
        )
        self._button(bar, "Refresh library", self.refresh)
        pager = ttk.Frame(pane)
        pager.grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.newer_page_button = self._button(
            pager, "Newer", lambda: self._move_library(-LIBRARY_PAGE_SIZE)
        )
        self.older_page_button = self._button(
            pager, "Older", lambda: self._move_library(LIBRARY_PAGE_SIZE)
        )
        self.jump_page_button = self._button(pager, "Go to page…", self._jump_library)
        self.page_summary = tk.StringVar(self)
        ttk.Label(pager, textvariable=self.page_summary).pack(side="left", padx=(6, 0))
        for event in ("<Double-1>", "<Return>"):
            self.tree.bind(event, lambda _: _action(self, self.review)())

    def _move_library(self, delta):
        self.refresh(max(0, self.library_offset + delta))

    def _jump_library(self):
        page = simpledialog.askinteger(
            "Go to library page",
            f"Enter a page number from 1 to {self.library_page_count:,}.",
            initialvalue=self.library_offset // LIBRARY_PAGE_SIZE + 1,
            minvalue=1,
            maxvalue=self.library_page_count,
            parent=self,
        )
        if page is not None:
            self.refresh((page - 1) * LIBRARY_PAGE_SIZE)

    def _build_search(self):
        from .sensory_cue_ui import MediaCuePicker

        pane = self.search
        pane.columnconfigure(0, weight=1)
        pane.rowconfigure(4, weight=1)
        ttk.Label(pane, text="What would you like to recall or create?").grid(row=0, sticky="w")
        self.query = tk.StringVar(pane)
        entry = ttk.Entry(pane, textvariable=self.query, exportselection=False)
        entry.grid(row=1, sticky="ew", pady=(4, 8))
        entry.bind("<Return>", lambda _: _action(self, lambda: self.run_query(False))())
        actions = ttk.Frame(pane)
        actions.grid(row=2, sticky="w", pady=(0, 8))
        self._button(actions, "Recall experiences", lambda: self.run_query(False))
        self._button(actions, "Create brief", lambda: self.run_query(True))
        self.export_button = self._button(actions, "Save scene PNG…", self.export)
        self._button(actions, "Knowledge cutoff…", self.choose_knowledge_cutoff)
        self.cue_picker = MediaCuePicker(actions, self.clear_results)
        self.cue_picker.pack(side="left")
        self.cutoff_label = ttk.Label(pane)
        self.cutoff_label.grid(row=3, sticky="w", pady=(0, 6))
        self.cutoff_label.grid_remove()
        self.results = _text(pane, height=8, readonly=True)
        self.results.grid(row=4, sticky="nsew")
        self.trace = self.query.trace_add("write", lambda *_: self.clear_results())
        self.clear_results()

    def choose_knowledge_cutoff(self):
        cutoff = _prompt_known_before(self, self.known_before)
        if cutoff == self.known_before or not _exists(self):
            return
        self.known_before = cutoff
        self.clear_results()
        self.activity.set_knowledge_cutoff(cutoff)
        if cutoff is None:
            self.cutoff_label.configure(text="")
            self.cutoff_label.grid_remove()
        else:
            self.cutoff_label.configure(text=f"Retained record versions saved before {cutoff}.")
            self.cutoff_label.grid()

    def clear_results(self):
        self.brief_query = None
        self.displayed_brief = None
        self.export_button.state(["disabled"])
        _display(self.results, "")

    def _form(self):
        return (
            self.description.get("1.0", "end-1c"),
            self.tag_text.get("1.0", "end-1c"),
            self.reaction.get(),
            tuple(p for p, flag in self.permissions.items() if flag.get()),
            json.dumps(self.base.get("features", {}), ensure_ascii=False),
        )

    def _can_discard(self):
        if self._form() == self.baseline and (self.edit_id or not self._form()[0].strip()):
            return True
        return messagebox.askyesno(
            "Discard draft", "Discard the unsaved experience draft?", parent=self
        )

    def load_draft(self, draft):
        self.base = dict(draft)
        self.edit_id = self.base.pop("id", None)
        self.original = deepcopy(draft) if self.edit_id else None
        self.description.delete("1.0", "end")
        self.description.insert("1.0", draft.get("description", ""))
        self.tag_text.delete("1.0", "end")
        self.tag_text.insert("1.0", "\n".join(draft.get("tags", [])))
        self.reaction.set(draft.get("reaction", "unspecified"))
        # A participant grants each downstream use when saving a new experience.
        for name, flag in self.permissions.items():
            flag.set(self.edit_id is not None and name in draft.get("uses", ()))
        self.heading.set(
            f"Review experience {self.edit_id}" if self.edit_id else "Unsaved experience"
        )
        details = [
            draft.get("modality", "note"),
            draft.get("encoder", "owner"),
            draft.get("occurred_at"),
        ]
        self.details.set("  ·  ".join(part for part in details if part))
        self.save_button.configure(text="Save changes" if self.edit_id else "Save experience")
        self._show_features()
        self.baseline = self._form()

    def _show_features(self):
        from .episodes import describe_gaze_memory, remove_gaze_memory
        from .visual_memory import GAZE_VISUAL_MEMORY

        values = self.base.get("features", {})
        _display(self.features, json.dumps(remove_gaze_memory(values), ensure_ascii=False))
        self.remove_audio_button.state(["!disabled" if "audio_memory" in values else "disabled"])
        if GAZE_VISUAL_MEMORY in values:
            self.remove_gaze_button.state(["!disabled"])
            self.remove_gaze_button.pack(side="right", padx=(0, 6))
        else:
            self.remove_gaze_button.state(["disabled"])
            self.remove_gaze_button.pack_forget()
        sound = audio_memory.descriptor_from(self.base)
        summaries = (
            [f"Sound energy  ·  {audio_memory.describe_audio(sound)}"]
            if sound is not None
            else []
        )
        if gaze := describe_gaze_memory(self.base):
            summaries.append(gaze)
        self.audio_details.configure(text="\n".join(summaries))
        if summaries:
            self.audio_details.grid()
        else:
            self.audio_details.grid_remove()

    def clear_features(self):
        self.base["features"] = capture.capture_timing(self.base.get("features", {}))
        self._show_features()
        self.status.set("Descriptive features cleared from draft. Save to apply.")

    def remove_audio_memory(self):
        from .episodes import remove_audio_memory

        self.base["features"] = remove_audio_memory(self.base.get("features", {}))
        self._show_features()
        self.status.set("Sound summary removed from draft. Save to apply.")

    def remove_gaze_memory(self):
        from .episodes import remove_gaze_memory

        self.base["features"] = remove_gaze_memory(self.base.get("features", {}))
        self._show_features()
        self.status.set("Gaze region summary removed from draft. Save to apply.")

    def choose_model(self, modality):
        path = filedialog.askdirectory(parent=self, title=f"Local {modality} model folder")
        if path:
            self.models[modality] = path
            self.status.set(f"Using {Path(path).name} for the next {modality} preview.")

    def clear_models(self):
        self.models = {"image": "", "audio": ""}
        self.status.set("Model folders cleared.")

    def preview(self, source):
        if not self._can_discard():
            return
        if source == "note":
            self.load_draft({})
        else:
            visual = source in ("image", "camera")
            if source in ("image", "audio"):
                path = filedialog.askopenfilename(
                    parent=self, title=f"Choose {source} to preview"
                )
                if not path:
                    return
            self.status.set(
                {
                    "camera": "Capturing one camera frame…",
                    "microphone": "Recording five seconds…",
                    "image": "Encoding image…",
                    "audio": "Encoding audio…",
                }[source]
            )
            self.update_idletasks()
            try:
                encoder = capture.encode_image if visual else capture.encode_audio
                model = self.models["image" if visual else "audio"] or None
                if visual:
                    options = {"visual_memory": True} if self.visual_capture.get() else {}
                else:
                    options = {"audio_memory": True} if self.audio_capture.get() else {}
                if source in ("image", "audio"):
                    draft = encoder(Path(path), model, **options)
                else:
                    data = capture.camera_frame() if visual else capture.microphone_clip(5)
                    with io.BytesIO(data) as stream:
                        draft = encoder(stream, model, **options)
            finally:
                self.status.set("")
            self.load_draft(draft)
        self.tabs.select(self.editor)
        self.description.focus_set()
        self.status.set("Review the description, features and allowed uses before saving.")

    def discard(self):
        if self._can_discard():
            self.load_draft({})
            self.status.set("Draft discarded.")

    def save(self):
        description, tags, reaction, uses, _ = self._form()
        record = capture.observation(
            description,
            tags=tags.splitlines(),
            reaction=reaction,
            uses=uses,
            modality=self.base.get("modality", "note"),
            occurred_at=self.base.get("occurred_at"),
            features=self.base.get("features", {}),
            encoder=self.base.get("encoder", "owner"),
        )
        if self.edit_id:
            uid = self.edit_id
            self.vault.replace(uid, record, expected=self.original)
        else:
            uid = self.vault.add(record)
        self.load_draft({**record, "id": uid})
        self.refresh()
        self.status.set(f"Saved. Allowed uses: {', '.join(uses) or 'none'}.")

    def refresh(self, offset=None):
        revision, total, start, rows, edit_exists = self.vault.records_page(
            self.library_offset if offset is None else offset,
            limit=LIBRARY_PAGE_SIZE,
            include_id=self.edit_id,
        )
        revision_changed = revision != self.library_revision
        if revision_changed:
            self._close_preference_detail()
            self.reminders.invalidate()
            self.field_session.revalidate()
        if offset is None or revision_changed:
            self.clear_results()
            self.activity.reset()
        if revision_changed:
            self.withdrawal.invalidate_if_stale(revision)
            self.replay_blocks.refresh()
        self.library_revision = revision
        self.library_offset = start
        if (
            self.activity.live.snapshot is not None
            and self.activity.live.token != self.library_revision
        ):
            self.activity.live.clear()
        selected = self.tree.selection()
        children = self.tree.get_children()
        if children:
            self.tree.delete(*children)
        for record in rows:
            kind = record["modality"]
            if is_preference_reset(record):
                kind = "Reset"
                description = f"Reset choices for {record['context']} ({record['purpose']})"
            elif is_preference_event(record) and record.get("event") == "intention":
                kind = "Reminder"
                description = "Review privately in Reminders"
            elif is_preference_event(record):
                description = f"Choice for {record['context']} ({record['purpose']})"
            else:
                description = " ".join(record["description"].split())[:100]
            self.tree.insert(
                "",
                "end",
                iid=record["id"],
                values=(
                    record["occurred_at"][:16].replace("T", " "),
                    kind,
                    description,
                    ", ".join(record["uses"]) or "none",
                ),
            )
        if selected and self.tree.exists(selected[0]):
            self.tree.selection_set(selected[0])
            self.tree.focus(selected[0])
            self.tree.see(selected[0])
        else:
            self.tree.yview_moveto(0)
        self.library_page_count = (total + LIBRARY_PAGE_SIZE - 1) // LIBRARY_PAGE_SIZE
        self.newer_page_button.state(["!disabled" if start > 0 else "disabled"])
        self.older_page_button.state(["!disabled" if start + len(rows) < total else "disabled"])
        self.jump_page_button.state(["!disabled" if self.library_page_count > 1 else "disabled"])
        page_number = start // LIBRARY_PAGE_SIZE + 1
        self.page_summary.set(
            f"Page {page_number:,} of {self.library_page_count:,}  |  "
            f"Records {start + 1:,} to {start + len(rows):,} of {total:,}"
            if total
            else "No saved experiences"
        )
        if self.edit_id is not None and not edit_exists:
            self.load_draft({})
        elif revision_changed and self.edit_id is not None and self._form() == self.baseline:
            try:
                current = self.vault.get(self.edit_id)
                if not _same_snapshot(current, self.original):
                    with self.vault.guard_revision(revision):
                        self.load_draft(current)
            except (KeyError, VaultError):
                self.load_draft({})

    def _check_library(self):
        try:
            if self.library_revision != self.vault.revision():
                self.refresh()
                self.status.set("The vault changed. Review the current sources.")
        finally:
            self.poll = self.after(1500, self._check_library)

    def _selected(self):
        selected = self.tree.selection()
        if not selected:
            raise ValueError("Select an experience in the library.")
        return selected[0]

    def review(self):
        self._review_record(self._selected())

    def review_by_id(self):
        identifier = simpledialog.askstring(
            "Review by record ID", "Enter a saved record ID.", parent=self
        )
        if identifier and identifier.strip():
            self._review_record(identifier.strip())

    def _close_preference_detail(self):
        dialog = self.preference_detail
        if dialog is not None:
            self.preference_detail = None
            dialog.destroy()

    def _show_preference_detail(self, selected):
        self._close_preference_detail()
        dialog = tk.Toplevel(self)
        self.preference_detail = dialog
        dialog.title("Preference reset" if is_preference_reset(selected) else "Activity choice")
        dialog.transient(self.winfo_toplevel())
        dialog.columnconfigure(0, weight=1)
        dialog.rowconfigure(0, weight=1)
        body = _text(dialog, height=14, readonly=True)
        body.configure(width=66)
        body.grid(row=0, column=0, sticky="nsew", padx=(10, 0), pady=(10, 6))
        scroll = ttk.Scrollbar(dialog, orient="vertical", command=body.yview)
        scroll.grid(row=0, column=1, sticky="ns", padx=(0, 10), pady=(10, 6))
        body.configure(yscrollcommand=scroll.set)
        _display(body, json.dumps(selected, indent=2, ensure_ascii=False))
        ttk.Button(dialog, text="Close", command=self._close_preference_detail).grid(
            row=1, column=0, columnspan=2, sticky="e", padx=10, pady=(0, 10)
        )

        def clear_on_destroy(event):
            if event.widget is dialog and self.preference_detail is dialog:
                self.preference_detail = None

        dialog.bind("<Destroy>", clear_on_destroy)
        dialog.bind("<Escape>", lambda _: self._close_preference_detail())
        dialog.bind("<Control-l>", lambda _: self._lock_vault())
        dialog.protocol("WM_DELETE_WINDOW", self._close_preference_detail)
        body.focus_set()

    def _review_record(self, identifier):
        revision = self.vault.revision()
        selected = self.vault.get(identifier)
        try:
            if is_preference_event(selected) and selected.get("event") == "intention":
                self.reminders.show_saved(identifier, expected_revision=revision)
                self.tabs.select(self.library)
                self.library_views.select(self.reminders)
                return
            if is_preference_event(selected):
                with self.vault.guard_revision(revision):
                    self._show_preference_detail(selected)
                return
            if not self._can_discard() or not _exists(self):
                return
            # The discard dialog runs a nested event loop. Its selected record can change.
            revision = self.vault.revision()
            current = self.vault.get(identifier)
            if not _same_snapshot(current, selected):
                raise VaultError("The selected record changed.")
            with self.vault.guard_revision(revision):
                self.load_draft(current)
                self.tabs.select(self.editor)
                self.description.focus_set()
        except (KeyError, VaultError):
            self.refresh()
            self.status.set("The selected record changed. Review the current Library.")

    def forget(self):
        uid = self._selected()
        revision = self.library_revision
        reset = self.tree.set(uid, "kind") == "Reset"
        reminder = self.tree.set(uid, "kind") == "Reminder"
        if reset:
            title = "Forget preference reset"
            scope = self.tree.set(uid, "description")
            question = f"{scope}\n\nDelete {uid}? Earlier choices may apply again."
        elif reminder:
            title = "Forget reminder"
            question = f"Delete reminder {uid}? Its source experiences stay in this vault."
        else:
            title = "Forget experience"
            question = f"Delete {uid} and any linked choices and reminders from this vault?"
        if messagebox.askyesno(title, question, parent=self) and _exists(self):
            try:
                self.vault.forget(uid, expected_revision=revision)
            except VaultError:
                self.refresh()
                raise
            self.refresh()
            kind = "Preference reset" if reset else "Reminder" if reminder else "Experience"
            self.status.set(f"{kind} removed from this vault.")

    def forget_and_block(self):
        uid = self._selected()
        try:
            revision, span = self.vault.replay_span_with_revision(uid)
        except KeyError as exc:
            self.refresh()
            raise VaultError("The selected experience is no longer available.") from exc
        if revision != self.library_revision:
            self.refresh()
            raise VaultError("The library changed. Review the current experience first.")
        if span is None:
            raise ValueError(
                "This experience has no saved replay range. Use Forget selected to remove it."
            )
        confirmed = messagebox.askyesno(
            "Forget and block replay",
            "Delete the selected experience and any linked choices and reminders? "
            "Matching recording material will be blocked in this vault.",
            parent=self,
        )
        if not confirmed or not _exists(self):
            return
        try:
            self.vault.withdraw([uid], revision=revision, block_replay=True)
        except VaultError:
            self.refresh()
            raise
        self.refresh()
        self.status.set("Experience removed. Its recorded range is protected from replay.")

    def _evidence(self):
        if self.known_before is None:
            return self.vault.records_with_revision()
        return self.vault.records_with_revision(known_before=self.known_before)

    def run_query(self, create):
        self.clear_results()
        query = self.query.get()
        cue = self.cue_picker.cue
        revision, rows = self._evidence()
        model = PersonalModel(rows)
        exportable = False
        if create:
            brief = model.brief(query, cue=cue) if cue is not None else model.brief(query)
            lines = [brief["text"]]
            for control, uid in brief["scene"]["sources"].items():
                lines.append(f"{control} = {brief['scene']['controls'][control]} [{uid}]")
            for excluded in brief["exclusions"]:
                lines.append(f"Excluded [{excluded['id']}] {excluded['reason']}")
            has_subjects = bool(brief["evidence_ids"] and brief["scene"]["subjects"])
            exportable = has_subjects and bool(brief["scene"]["controls"])
            if has_subjects and not exportable:
                lines.append("Add a scene tag or a captured palette to personalize a PNG.")
            elif cue is not None and brief["evidence_ids"] and not has_subjects:
                lines.append("Enter a scene cue about a forest or stream to export a PNG.")
        else:
            hits = model.recall(query, cue=cue) if cue is not None else model.recall(query)
            lines = []
            for hit in hits:
                lines.append(f"[{hit['id']}] {hit['description']}")
                if similarity := hit.get("cue_similarity"):
                    labels = {"image": "Image", "audio": "Sound"}
                    lines[-1] += "\n" + "  ·  ".join(
                        f"{labels[channel]} similarity {score:.2f}"
                        for channel, score in similarity.items()
                    )
            if not lines:
                lines = ["No eligible personal evidence matched."]
        with self.vault.guard_revision(revision):
            _display(self.results, "\n\n".join(lines))
            if exportable:
                self.brief_query = query
                self.displayed_brief = brief
                self.export_button.state(["!disabled"])

    def export(self):
        query, cutoff, reviewed = self.brief_query, self.known_before, self.displayed_brief
        cue = self.cue_picker.cue
        if query is None or query != self.query.get():
            raise ValueError("Create a brief for the current query first.")
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save a new scene image",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
            confirmoverwrite=False,
        )
        if not path or not _exists(self):
            return
        if (
            query != self.query.get()
            or cutoff != self.known_before
            or cue is not self.cue_picker.cue
        ):
            self.status.set("The cue or knowledge cutoff changed. Review a new brief.")
            return
        if self.displayed_brief is not reviewed:
            self.status.set("The previous brief was cleared. Review a new brief.")
            return
        token, rows = self._evidence()
        model = PersonalModel(rows)
        brief = model.brief(query, cue=cue) if cue is not None else model.brief(query)
        if brief != reviewed:
            self.run_query(True)
            self.status.set("The sources changed. Review the updated brief before saving.")
            return
        image = generate_scene(brief)
        with self.vault.guard_revision(token):
            save_generated_png(image, path)
        self.status.set(f"Saved {Path(path).name}.")

    def end(self):
        self.after_cancel(self.poll)
        self.field_session.close()
        self._close_preference_detail()
        self.activity.close()
        self.withdrawal.invalidate()
        self.reminders.close()
        self.replay_blocks.close()
        self.vault.close()
        self.query.trace_remove("write", self.trace)
        self.query.set("")
        self.cue_picker.clear(notify=False)
        self.known_before = None
        self.cutoff_label.configure(text="")
        self.clear_results()
        self.load_draft({})
        self.models.clear()
        self.status.set("")
        self.destroy()


def launch(path: Path) -> None:
    """Open the local participant interface for the selected or a new vault."""
    root = tk.Tk()
    Desktop(root, path)
    root.mainloop()
