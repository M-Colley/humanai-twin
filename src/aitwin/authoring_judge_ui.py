"""Present validated authoring artifacts for independent, blinded ratings."""

import io
import json
import os
import tkinter as tk
from secrets import SystemRandom
from tkinter import ttk

from PIL import Image, ImageTk

from .authoring_packet import match_ratings, read_packet
from .images import write_new


class JudgeView:
    def __init__(self, root, packet, destination):
        self.root, self.packet, self.destination = root, packet, destination
        self.order = list(packet)
        SystemRandom().shuffle(self.order)
        self.index = 0
        self.scores = {}
        self.saved = False
        self.photo = None
        self.progress = tk.StringVar(root)
        self.notice = tk.StringVar(root)
        self.score = tk.IntVar(root)
        width = min(880, root.winfo_screenwidth() - 40)
        height = min(640, root.winfo_screenheight() - 80)
        self.preview_size = max(120, min(420, width // 2, height - 150))
        root.title("Creativity ratings")
        root.geometry(f"{width}x{height}")
        root.protocol("WM_DELETE_WINDOW", root.destroy)

        frame = ttk.Frame(root, padding=16)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, textvariable=self.progress, font="TkHeadingFont").pack(anchor="w")
        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True, pady=(8, 0))
        controls = ttk.Frame(body)
        controls.pack(side="left", anchor="n", fill="x", expand=True, padx=(0, 12))
        image_frame = ttk.Frame(body, width=self.preview_size, height=self.preview_size)
        image_frame.pack(side="right", anchor="n")
        image_frame.pack_propagate(False)
        self.preview = ttk.Label(image_frame, anchor="center")
        self.preview.pack(fill="both", expand=True)

        ttk.Label(
            controls,
            text="Judge each image independently. Use your own judgment of its overall creativity.",
            wraplength=min(365, width // 2 - 36),
        ).pack(anchor="w", pady=(0, 12))
        ttk.Label(controls, text="Design brief").pack(anchor="w")
        brief_frame = ttk.Frame(controls)
        brief_frame.pack(fill="x", pady=(4, 12))
        self.brief = tk.Text(brief_frame, width=32, height=7, wrap="word", state="disabled")
        scroll = ttk.Scrollbar(brief_frame, orient="vertical", command=self.brief.yview)
        self.brief.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.brief.pack(side="left", fill="both", expand=True)
        ttk.Label(controls, text="Overall creativity").pack(anchor="w")
        scale = ttk.Frame(controls)
        scale.pack(anchor="w", pady=(4, 0))
        for value in range(1, 8):
            ttk.Radiobutton(scale, text=str(value), value=value, variable=self.score).pack(
                side="left"
            )
        ttk.Label(controls, text="1 Very low   ·   7 Very high").pack(anchor="w")

        ttk.Label(frame, textvariable=self.notice, wraplength=450).pack(anchor="w", pady=6)
        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        self.back = ttk.Button(actions, text="Previous image", command=self.previous)
        self.back.pack(side="left")
        self.forward = ttk.Button(actions, command=self.next)
        self.forward.pack(side="left", padx=6)
        ttk.Button(actions, text="Close", command=root.destroy).pack(side="right")
        self.show()

    def show(self):
        artifact = self.order[self.index]
        item = self.packet[artifact]
        self.progress.set(f"Image {self.index + 1} of {len(self.order)}")
        self.notice.set("")
        self.score.set(self.scores.get(artifact, 0))
        self.brief.configure(state="normal")
        self.brief.delete("1.0", "end")
        self.brief.insert("1.0", item["brief"])
        self.brief.configure(state="disabled")
        with Image.open(io.BytesIO(item["png"]), formats=("PNG",)) as image:
            image.thumbnail((self.preview_size, self.preview_size), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image, master=self.root)
        self.preview.configure(image=self.photo)
        self.back.state(["!disabled"] if self.index else ["disabled"])
        self.forward.configure(
            text="Save ratings" if self.index + 1 == len(self.order) else "Next image"
        )

    def previous(self):
        if self.index:
            if self.score.get() in range(1, 8):
                self.scores[self.order[self.index]] = self.score.get()
            self.index -= 1
            self.show()

    def next(self):
        score = self.score.get()
        if score not in range(1, 8):
            self.notice.set("Select a creativity rating from 1 to 7.")
            return
        self.scores[self.order[self.index]] = score
        if self.index + 1 < len(self.order):
            self.index += 1
            self.show()
            return
        rows = [
            {"artifact": artifact, "sha256": self.packet[artifact]["sha256"], "creativity": value}
            for artifact, value in sorted(self.scores.items())
        ]
        match_ratings(self.packet, rows)
        try:
            write_new(self.destination, (json.dumps(rows, indent=2) + "\n").encode("utf-8"))
        except OSError:
            self.notice.set(
                "Could not save the ratings. Ask the facilitator for a new output file."
            )
            return
        self.saved = True
        self.root.destroy()


def run_judging(packet_path, ratings_path):
    """Return whether a complete rating set was saved to a new file."""
    if os.path.lexists(ratings_path):
        raise FileExistsError("Choose a new creativity ratings file.")
    packet = read_packet(packet_path)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError("Creativity ratings need Tk and a graphical display.") from exc
    judge = JudgeView(root, packet, ratings_path)
    root.mainloop()
    return judge.saved
