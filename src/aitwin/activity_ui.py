"""Desktop controls for evidence review, activity-specific choices and image export."""

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from PIL import ImageTk

from .desktop import _action, _display, _text
from .journey import export
from .preferences import comparison
from .visual_memory import render_visual
from .workflow import LiveTwin


class ActivityPanel(ttk.Frame):
    def __init__(self, parent, vault, status, on_choice=None):
        super().__init__(parent, padding=10)
        self.live = LiveTwin(vault)
        self.status = status
        self.on_choice = on_choice
        self.query = tk.StringVar(self)
        self.context = tk.StringVar(self)
        self.purpose = tk.StringVar(self, value="recall")
        self.neighbors = tk.BooleanVar(self)
        self.neural_model = None
        self.device = tk.StringVar(self, value="cpu")
        self.brief = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(5, weight=1)
        for row, (label, variable) in enumerate(
            (("Activity", self.context), ("Cue", self.query))
        ):
            ttk.Label(self, text=label).grid(row=2 * row, sticky="w")
            entry = ttk.Entry(self, textvariable=variable, exportselection=False)
            entry.grid(row=2 * row + 1, sticky="ew", pady=(2, 6))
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
        options = ttk.Menubutton(controls, text="Options ▾")
        menu = tk.Menu(options, tearoff=False)
        menu.add_checkbutton(label="Nearby recalls within 10 minutes", variable=self.neighbors)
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
        self.output = _text(self, height=5, readonly=True)
        self.output.grid(row=5, sticky="nsew", pady=6)
        pairs = ttk.Frame(self)
        pairs.grid(row=6, sticky="ew")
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
        self.save.grid(row=7, sticky="w", pady=4)
        self.traces = [
            (v, v.trace_add("write", lambda *_: self.reset()))
            for v in (self.query, self.context, self.purpose, self.neighbors)
        ]
        self.reset()

    def select_model(self, kind):
        folder = filedialog.askdirectory(parent=self, title="Choose a local checkpoint folder")
        if folder:
            if kind == "semantic":
                live = LiveTwin(self.live.vault, semantic_model=folder)
                self.live.clear()
                self.live = live
            else:
                self.neural_model = Path(folder)
            self.reset()
            self.status.set(f"Using {Path(folder).name} for this session.")

    def base_models(self):
        self.live.clear()
        self.live = LiveTwin(self.live.vault)
        self.neural_model = None
        self.reset()

    def reset(self):
        self.brief = None
        self.save.state(["disabled"])
        _display(self.output, "")
        for label, button in zip(self.cards, self.buttons, strict=True):
            label.configure(text="", image="")
            button.state(["disabled"])
        self.images.clear()

    def run(self):
        self.reset()
        twin = self.live.current()
        create = self.purpose.get() == "create"
        result = twin.assist(
            self.query.get(),
            self.context.get(),
            purpose=self.purpose.get(),
            visual=create and not self.neural_model,
            require_guide=create and bool(self.neural_model),
            around_seconds=600 if not create and self.neighbors.get() else None,
        )
        self.brief = result
        lines = [result["text"]]
        for event in result.get("temporal_context", []):
            for direction in ("before", "after"):
                for neighbor in event[direction]:
                    lines.append(
                        f"{neighbor['gap_seconds']:g} s {direction} {event['anchor_id']}: "
                        f"{neighbor['description']} [{neighbor['id']}]"
                    )
        for hit in result["ranking"]:
            for decision in hit["feedback"]:
                lines.append(
                    f"Source {hit['id']} used activity choice {decision['comparison_id']}."
                )
        _display(self.output, "\n\n".join(lines))
        if create and result["evidence_ids"]:
            self.save.state(["!disabled"])
        for i, item in enumerate(result["alternatives"]):
            uid = item["source"]["id"]
            label = f"{item['description'][:170]}\n{item['occurred_at']}\n{uid}"
            self.cards[i].configure(text=label)
            if create and item["visual"]:
                image, _ = render_visual(twin.records.values(), [uid], size=84)
                preview = ImageTk.PhotoImage(image, master=self)
                self.images.append(preview)
                self.cards[i].configure(image=preview, text="Generated pattern\n" + label)
            self.buttons[i].state(["!disabled"])

    def choose(self, index):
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
        if self.brief is None:
            raise ValueError("Review the evidence before exporting.")
        path = filedialog.asksaveasfilename(
            parent=self,
            title="Save generated image",
            defaultextension=".png",
            confirmoverwrite=False,
            filetypes=[("PNG image", "*.png")],
        )
        if path:
            export(
                self.live,
                self.brief,
                Path(path),
                neural_model=self.neural_model,
                device=self.device.get(),
            )
            self.status.set(f"Saved {Path(path).name}.")

    def close(self):
        for variable, trace in self.traces:
            variable.trace_remove("write", trace)
        for variable in (self.context, self.query, self.purpose):
            variable.set("")
        self.neural_model = None
        self.live.clear()
        self.reset()
