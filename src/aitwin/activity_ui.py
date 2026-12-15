"""Desktop controls for evidence review, activity-specific choices and image export."""

import ctypes
import json
import multiprocessing as mp
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from . import preference_review
from .desktop import _action, _display, _exists, _prompt_known_before, _text
from .images import save_generated_png
from .journey import export, image_prompt
from .preference_review_ui import ChoiceReview
from .preferences import comparison, context_name, reset_preferences
from .sensory_cue_ui import MediaCuePicker
from .visual_memory import appearance_from, creation_sources, render_visual
from .workflow import LiveTwin

_SIZE = 512
_PURPOSE_LABELS = {"recall": "recall", "create": "image creation"}


def _generation_input(twin, brief):
    if (
        brief.get("purpose") != "create"
        or not brief.get("revision")
        or twin.revision != brief["revision"]
    ):
        raise ValueError("The vault or activity changed. Review a new creation brief.")
    ids = brief["evidence_ids"]
    selected = (twin.records[uid] for uid in ids if uid in twin.records)
    selection = creation_sources(selected, ids, brief["weights"])
    records = []
    for record, _ in selection:
        descriptor, feature = appearance_from(record)
        features = {}
        if descriptor is not None:
            features[feature] = {
                key: descriptor[key] for key in ("version", "colors", "spectrum", "trend")
            }
        records.append(
            {
                "id": record["id"],
                "description": record["description"],
                "reaction": record.get("reaction", "unspecified"),
                "uses": ["create"],
                "features": features,
            }
        )
    brief_input = {
        k: brief[k] for k in ("purpose", "query", "evidence_ids", "evidence", "weights")
    }
    brief_input["query"] = image_prompt(brief)
    if [r["id"] for r in records] != brief_input["evidence_ids"]:
        raise ValueError("Review a new creation brief using currently permitted evidence.")
    return json.dumps((brief_input, records), allow_nan=False).encode()


def _generate_worker(snapshot, folder, device, pixels, sender):
    # A spawned process receives only selected evidence. The vault and output path stay in Tk.
    with sender:
        try:
            from .neural import generate_neural

            brief, records = json.loads(bytes(snapshot))
            image, _ = generate_neural(
                brief,
                records,
                folder,
                weights=brief["weights"],
                seed=0,
                size=_SIZE,
                device=device,
            )
            if image.size != (_SIZE, _SIZE):
                raise ValueError("The local image model returned unexpected dimensions.")
            memoryview(pixels).cast("B")[:] = image.convert("RGB").tobytes()
            sender.send(None)
        except Exception as exc:
            sender.send((str(exc) or type(exc).__name__)[:1800])


def _reap(process, payload, pixels):
    process.join(0.5)
    if process.is_alive():
        process.kill()
        process.join()
    process.close()
    for shared in (payload, pixels):
        ctypes.memset(ctypes.addressof(shared), 0, len(shared))


@dataclass
class _ExportJob:
    process: object
    receiver: object
    payload: object
    pixels: object
    destination: Path
    revision: str

    @classmethod
    def start(cls, snapshot, folder, device, destination, revision):
        context = mp.get_context("spawn")
        # Passing a handle keeps long captions out of the process-start control pipe.
        payload = context.RawArray("B", len(snapshot))
        memoryview(payload).cast("B")[:] = snapshot
        pixels = context.RawArray("B", _SIZE * _SIZE * 3)
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(
            target=_generate_worker, args=(payload, folder, device, pixels, sender), daemon=True
        )
        try:
            process.start()
        except BaseException:
            receiver.close()
            process.close()
            raise
        finally:
            sender.close()
        return cls(process, receiver, payload, pixels, destination, revision)

    def release(self):
        self.receiver.close()
        if self.process.is_alive():
            self.process.terminate()
            Thread(
                target=_reap, args=(self.process, self.payload, self.pixels), daemon=True
            ).start()
        else:
            _reap(self.process, self.payload, self.pixels)


class ActivityPanel(ttk.Frame):
    def __init__(self, parent, vault, status, on_choice=None, *, choose_cutoff=None):
        super().__init__(parent, padding=10)
        self.live = LiveTwin(vault)
        self.status = status
        self.on_choice = on_choice
        self.query = tk.StringVar(self)
        self.context = tk.StringVar(self)
        self.purpose = tk.StringVar(self, value="recall")
        self.neighbors = tk.BooleanVar(self)
        self.group_repeats = tk.BooleanVar(self)
        self.neural_model = None
        self.device = tk.StringVar(self, value="cpu")
        self.brief = None
        self.job = None
        self.poll = None
        self.bind("<Destroy>", self._destroyed)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(6, weight=1)
        for row, (label, variable) in enumerate(
            (("Activity", self.context), ("Cue text", self.query))
        ):
            ttk.Label(self, text=label).grid(row=2 * row, sticky="w")
            entry_row = ttk.Frame(self)
            entry_row.grid(row=2 * row + 1, sticky="ew", pady=(2, 6))
            entry = ttk.Entry(entry_row, textvariable=variable, exportselection=False)
            entry.pack(side="left", fill="x", expand=True)
            if variable is self.context:
                self.review_choices_button = ttk.Button(
                    entry_row, text="Review choices", command=_action(self, self.review_choices)
                )
                self.review_choices_button.pack(side="left", padx=(6, 0))
            else:
                self.media_cue = MediaCuePicker(entry_row, self.reset)
                self.media_cue.pack(side="left", padx=(6, 0))
            entry.bind("<Return>", lambda _: _action(self, self.run)())
        controls = ttk.Frame(self)
        controls.grid(row=4, sticky="w")
        for value, title in (("recall", "Recall experiences"), ("create", "Create an image")):
            ttk.Radiobutton(controls, text=title, value=value, variable=self.purpose).pack(
                side="left"
            )
        ttk.Button(controls, text="Find evidence", command=_action(self, self.run)).pack(
            side="left", padx=8
        )
        self.reset_choices_button = ttk.Button(
            controls,
            text="Reset learned choices…",
            command=_action(self, self.request_preference_reset),
        )
        self.reset_choices_button.pack(side="left", padx=(0, 8))
        options = ttk.Menubutton(controls, text="Options ▾")
        menu = tk.Menu(options, tearoff=False)
        menu.add_checkbutton(label="Nearby recalls within 10 minutes", variable=self.neighbors)
        menu.add_checkbutton(
            label="Group nearby repeats within 5 minutes", variable=self.group_repeats
        )
        menu.add_command(
            label="Knowledge cutoff…",
            command=_action(self, choose_cutoff or self.choose_knowledge_cutoff),
        )
        menu.add_command(
            label="Select MiniLM retrieval model…",
            command=_action(self, lambda: self.select_model("semantic")),
        )
        menu.add_command(
            label="Select Klein image model…",
            command=_action(self, lambda: self.select_model("neural")),
        )
        for device in ("cpu", "cuda", "mps"):
            menu.add_radiobutton(
                label=f"Image inference on {device.upper()}", value=device, variable=self.device
            )
        menu.add_command(label="Use base models", command=_action(self, self.base_models))
        options.configure(menu=menu)
        options.pack(side="left")
        self.cutoff_label = ttk.Label(self)
        self.cutoff_label.grid(row=5, sticky="w", pady=(5, 0))
        self.cutoff_label.grid_remove()
        self.output = _text(self, height=5, readonly=True)
        self.output.grid(row=6, sticky="nsew", pady=6)
        self.pairs = pairs = ttk.Frame(self)
        pairs.grid(row=7, sticky="ew")
        pairs.columnconfigure((0, 1), weight=1, uniform="sources")
        self.cards, self.buttons, self.images = [], [], []
        for i in range(2):
            card = ttk.Frame(pairs)
            card.grid(row=0, column=i, sticky="nsew", padx=4)
            description = ttk.Label(card, wraplength=295, compound="left", justify="left")
            description.pack(anchor="w")
            action = ttk.Button(
                card,
                text=f"Prefer source {i + 1} for this activity",
                command=_action(self, lambda index=i: self.choose(index)),
            )
            action.pack(anchor="w", pady=4)
            self.cards.append(description)
            self.buttons.append(action)
        self.save = ttk.Button(
            self, text="Save generated image…", command=_action(self, self.save_image)
        )
        self.save.grid(row=8, sticky="w", pady=4)
        self.cancel = ttk.Button(self, text="Cancel generation", command=self.cancel_export)
        self.cancel.grid(row=8, sticky="e", pady=4)
        self.review = ChoiceReview(self, self.keep_choices, self.restart_recent)
        self.review.grid(row=6, rowspan=3, sticky="nsew", pady=6)
        self.traces = [
            (v, v.trace_add("write", lambda *_: self.reset()))
            for v in (self.query, self.context, self.purpose, self.neighbors, self.group_repeats)
        ]
        self.reset()

    @property
    def known_before(self):
        stamp = self.live.known_before
        return stamp.isoformat() if stamp is not None else None

    def choose_knowledge_cutoff(self):
        cutoff = _prompt_known_before(self, self.known_before)
        if _exists(self):
            self.set_knowledge_cutoff(cutoff)

    def set_knowledge_cutoff(self, cutoff):
        if cutoff == self.known_before:
            return
        live = LiveTwin(self.live.vault, known_before=cutoff, **self.live.options)
        self.live.clear()
        self.live = live
        self.reset()

    def select_model(self, kind):
        folder = filedialog.askdirectory(parent=self, title="Choose a local checkpoint folder")
        if folder and _exists(self):
            if kind == "semantic":
                live = LiveTwin(
                    self.live.vault, semantic_model=folder, known_before=self.known_before
                )
                self.live.clear()
                self.live = live
            else:
                self.neural_model = Path(folder)
            self.reset()
            self.status.set(f"Using {Path(folder).name} for this session.")

    def base_models(self):
        self.live.clear()
        self.live = LiveTwin(self.live.vault, known_before=self.known_before)
        self.neural_model = None
        self.reset()

    def reset(self):
        if self.job is not None:
            self._stop_export()
            self.status.set("Generation cancelled.")
        self.cancel.grid_remove()
        self.brief = None
        self.review.clear()
        for widget in (self.output, self.pairs, self.save):
            widget.grid()
        for button in (self.reset_choices_button, self.review_choices_button):
            button.state(["disabled" if self.known_before else "!disabled"])
        if self.known_before is None:
            self.cutoff_label.configure(text="")
            self.cutoff_label.grid_remove()
        else:
            self.cutoff_label.configure(
                text=f"Retained record versions saved before {self.known_before}."
            )
            self.cutoff_label.grid()
        self.save.state(["disabled"])
        _display(self.output, "")
        for label, button in zip(self.cards, self.buttons, strict=True):
            label.configure(text="", image="")
            button.state(["disabled"])
        self.images.clear()

    def _matching_options(self):
        create = self.purpose.get() == "create"
        options = {
            "visual": create and not self.neural_model,
            "require_guide": create and bool(self.neural_model),
            "repeat_within_seconds": 300 if not create and self.group_repeats.get() else None,
        }
        if self.media_cue.cue is not None:
            options["cue"] = self.media_cue.cue
        return options

    def run(self):
        self.reset()
        twin = self.live.current()
        create = self.purpose.get() == "create"
        result = twin.assist(
            self.query.get(),
            self.context.get(),
            purpose=self.purpose.get(),
            around_seconds=600 if not create and self.neighbors.get() else None,
            **self._matching_options(),
        )
        lines = [result["text"]]
        if preference_reset := result.get("preference_reset"):
            start = preference_reset.get("retain_from", preference_reset["occurred_at"])
            lines.append(
                f"Learned choices for this activity and purpose restart at "
                f"{start} [{preference_reset['id']}]."
            )
        repeats = result.get("nearby_repeats")
        if repeats and repeats["suppressed_before_cutoff"]:
            count = repeats["suppressed_before_cutoff"]
            lines.append(f"Grouped {count} nearby repeat matches while ranking.")
        for event in result.get("temporal_context", []):
            if event.get("timing_unavailable"):
                lines.append(f"No verified time span for nearby recall [{event['anchor_id']}].")
            for direction in ("before", "after"):
                for neighbor in event[direction]:
                    if "gap_seconds" in neighbor:
                        gap = f"{neighbor['gap_seconds']:g}"
                    else:
                        gap = f"{neighbor['minimum_gap_seconds']:g} to {neighbor['maximum_gap_seconds']:g}"
                    lines.append(
                        f"{gap} s {direction} {event['anchor_id']}: "
                        f"{neighbor['description']} [{neighbor['id']}]"
                    )
        for evidence in result["evidence"]:
            if scope := evidence.get("appearance_scope"):
                lines.append(f"{scope.capitalize()} [{evidence['id']}]")
        for hit in result["ranking"]:
            scores = hit.get("cue_similarity", {})
            if scores:
                matches = [
                    f"{name} match {scores[channel]:.2f}"
                    for channel, name in (("image", "Image"), ("audio", "Sound"))
                    if channel in scores
                ]
                lines.append(f"{', '.join(matches)} [{hit['id']}]")
            if hit.get("sound"):
                lines.append(f"{hit['sound']} [{hit['id']}]")
            for decision in hit["feedback"]:
                lines.append(
                    f"Source {hit['id']} used activity choice {decision['comparison_id']}."
                )
        cards = []
        for item in result["alternatives"]:
            uid = item["source"]["id"]
            label = f"{item['description'][:170]}\n{item['occurred_at']}\n{uid}"
            if item.get("sound"):
                label = f"{label}\n{item['sound']}"
            if item.get("appearance_scope"):
                label = f"{label}\n{item['appearance']}"
            image = None
            if create and item["visual"]:
                image, _ = render_visual([twin.records[uid]], [uid], size=84)
                label = "Generated pattern\n" + label
            cards.append((label, image))
        with self.live.vault.guard_revision(result["revision"]):
            self.brief = result
            _display(self.output, "\n\n".join(lines))
            if create and result["evidence_ids"]:
                self.save.state(["!disabled"])
            for i, (label, image) in enumerate(cards):
                if image is not None:
                    preview = ImageTk.PhotoImage(image, master=self)
                    self.images.append(preview)
                    self.cards[i].configure(image=preview)
                self.cards[i].configure(text=label)
                self.buttons[i].state(["disabled" if self.known_before else "!disabled"])

    def review_choices(self):
        if self.known_before is not None:
            raise ValueError("Use current evidence to review learned choices.")
        self.reset()
        context = context_name(self.context.get())
        purpose = self.purpose.get()
        self.review.show(
            self.live,
            context,
            purpose,
            _PURPOSE_LABELS[purpose],
            self.query.get(),
            self._matching_options(),
        )
        for widget in (self.output, self.pairs, self.save):
            widget.grid_remove()

    def keep_choices(self):
        self.reset()
        self.review_choices_button.focus_set()
        self.status.set("Kept the current choice history.")

    def restart_recent(self):
        review = self.review.current
        if review is None or not review["confirmation"] or self.known_before:
            raise ValueError("Review the recent choices before restarting.")
        context, purpose = review["context"], review["purpose"]
        confirmed = messagebox.askyesno(
            "Use recent choices",
            f"Start with these three choices for “{context}” during {_PURPOSE_LABELS[purpose]}?\n\n"
            f"The model will use choices from {review['retain_from']} onward. "
            "The vault keeps your earlier choices, observations, reactions and permissions. "
            "Forget the reset in the Library to restore the previous choice history.",
            default=messagebox.NO,
            parent=self,
        )
        if not confirmed or not _exists(self):
            return
        try:
            if review is not self.review.current:
                raise ValueError("The activity or vault changed. Review the choices again.")
            preference_review.apply(self.live.vault, context, purpose, review["confirmation"])
        except ValueError:
            self.reset()
            self.live.clear()
            raise
        self._after_reset("Using the three recent choices. Find evidence to see the effect.")
        self.review_choices_button.focus_set()

    def request_preference_reset(self):
        if self.known_before is not None:
            raise ValueError("Use current evidence to reset learned choices.")
        context = context_name(self.context.get())
        purpose = self.purpose.get()
        vault = self.live.vault
        revision = vault.revision()
        confirmed = messagebox.askyesno(
            "Reset learned choices",
            f"Start new choices for “{context}” during {_PURPOSE_LABELS[purpose]}?\n\n"
            "The vault keeps your observations, reactions, permissions and earlier choices. "
            "This activity will use choices saved after the reset for the selected purpose. "
            "Forget the reset in the Library to restore the previous choice history.",
            parent=self,
        )
        if not confirmed or not _exists(self):
            return
        try:
            if (
                self.known_before is not None
                or context != context_name(self.context.get())
                or purpose != self.purpose.get()
            ):
                raise ValueError("The activity or purpose changed. Review a new reset.")
            reset_preferences(vault, context, purpose, expected_revision=revision)
        except ValueError:
            self.reset()
            self.live.clear()
            raise
        self._after_reset("Saved activity reset. Find evidence to teach a new choice.")

    def _after_reset(self, message):
        self.reset()
        self.live.clear()
        if self.on_choice:
            self.on_choice()
        self.status.set(message)

    def choose(self, index):
        if self.known_before is not None:
            raise ValueError("Use current evidence to record a choice.")
        if self.brief is None or len(self.brief["alternatives"]) != 2:
            raise ValueError("Find two sources for this activity first.")
        try:
            winner = self.brief["alternatives"][index]["source"]["id"]
            decision = comparison(self.live.vault, self.brief, winner)
        except (KeyError, ValueError):
            self.reset()
            raise
        if self.on_choice:
            self.on_choice()
        self.run()
        self.status.set(f"Saved activity choice {decision}.")

    def save_image(self):
        if self.job is not None:
            return
        if self.brief is None:
            raise ValueError("Review the evidence before exporting.")
        reviewed = self.brief
        live = self.live
        cutoff = self.known_before
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save generated image",
            defaultextension=".png",
            confirmoverwrite=False,
            filetypes=[("PNG image", "*.png")],
        )
        if not path or not _exists(self):
            return
        if reviewed is not self.brief or live is not self.live or cutoff != self.known_before:
            self.status.set("The activity or its evidence changed. Review a new brief.")
            return
        destination = Path(path)
        if self.neural_model is None:
            export(self.live, self.brief, destination)
            self.status.set(f"Saved {destination.name}.")
            return
        if destination.exists():
            raise FileExistsError(destination)
        revision = self.brief["revision"]
        with self.live.vault.guard_revision(revision):
            snapshot = _generation_input(self.live.snapshot, self.brief)
        self.job = _ExportJob.start(
            snapshot, self.neural_model, self.device.get(), destination, revision
        )
        self.save.state(["disabled"])
        self.cancel.grid()
        self.status.set("Generating the image locally…")
        self.poll = self.after(50, self._check_export)

    def _check_export(self):
        self.poll = None
        job = self.job
        if job is None:
            return
        try:
            if not job.receiver.poll():
                if not job.process.is_alive():
                    raise ValueError("Local generation stopped before returning an image.")
                self.poll = self.after(50, self._check_export)
                return
            try:
                error = job.receiver.recv()
            except EOFError as exc:
                raise ValueError("Local generation stopped before returning an image.") from exc
            if error is not None:
                # Model diagnostics can quote input. A stale result must also hide its diagnostic.
                with self.live.vault.guard_revision(job.revision):
                    self.reset()
                    self.status.set(f"Image export stopped. {error}")
                return
            image = Image.frombytes("RGB", (_SIZE, _SIZE), bytes(job.pixels))
            with self.live.vault.guard_revision(job.revision):
                save_generated_png(image, job.destination)
        except Exception as exc:
            self.reset()
            self.status.set(f"Image export stopped. {exc}")
            return
        self._stop_export()
        self.cancel.grid_remove()
        self.save.state(["!disabled"])
        self.status.set(f"Saved {job.destination.name}.")

    def _stop_export(self):
        if self.poll is not None:
            self.after_cancel(self.poll)
            self.poll = None
        if self.job is not None:
            job, self.job = self.job, None
            job.release()

    def cancel_export(self):
        self._stop_export()
        self.cancel.grid_remove()
        if (
            self.brief is not None
            and self.brief["purpose"] == "create"
            and self.brief["evidence_ids"]
        ):
            self.save.state(["!disabled"])
        self.status.set("Generation cancelled.")

    def _destroyed(self, event):
        if event.widget is self:
            self._stop_export()

    def close(self):
        for variable, trace in self.traces:
            variable.trace_remove("write", trace)
        self.traces.clear()
        for variable in (self.context, self.query, self.purpose):
            variable.set("")
        self.media_cue.clear(notify=False)
        self.neural_model = None
        self.live.clear()
        self.live = LiveTwin(self.live.vault)
        self.reset()
