"""Participant controls shared by both conditions of the matched authoring study."""

import io
import tkinter as tk
from math import ceil
from time import time
from tkinter import messagebox, ttk

from PIL import Image, ImageTk


def _text(widget):
    return widget.get("1.0", "end-1c").strip()


class AuthoringView:
    def __init__(self, root, session, *, apparatus, renderer, semantic_model=None):
        self.root = root
        self.session = session
        self.render_options = {
            "apparatus": apparatus,
            "renderer": renderer,
            "semantic_model": semantic_model,
        }
        self.state = {}
        self.photo = None
        self.timer = None
        self.source_poll = None
        self.busy = False
        self.notice = tk.StringVar(root)
        self.heading = tk.StringVar(root)
        self.budget = tk.StringVar(root)
        self.selection = tk.IntVar(root)
        self.preview_size = max(120, min(340, root.winfo_screenwidth() // 3))
        width = min(850, root.winfo_screenwidth() - 40)
        height = min(680, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}")
        root.title("Image authoring study")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.frame = ttk.Frame(root, padding=16)
        self.frame.pack(fill="both", expand=True)
        ttk.Label(self.frame, textvariable=self.heading, font="TkHeadingFont").pack(anchor="w")
        self.content = ttk.Frame(self.frame)
        self.content.pack(fill="both", expand=True, pady=(8, 0))
        ttk.Label(self.frame, textvariable=self.notice, wraplength=550).pack(anchor="w", pady=8)
        ttk.Button(self.frame, text="Close session", command=self.close).pack(anchor="e")
        self.refresh()
        self.source_poll = self.root.after(500, self.check_source)

    def close(self):
        if not self.busy:
            self.stop_timer()
            if self.source_poll is not None:
                self.root.after_cancel(self.source_poll)
                self.source_poll = None
            self.photo = None
            self.root.destroy()

    def stop_timer(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def check_source(self):
        if self.source_poll is not None:
            self.root.after_cancel(self.source_poll)
            self.source_poll = None
        try:
            current = self.session.source_is_current()
        except ValueError:
            current = False
        if not current:
            self.refresh()
        if self.state:
            self.source_poll = self.root.after(500, self.check_source)

    def refresh(self, notice="", *, selected=None):
        self.stop_timer()
        previous = self.state
        try:
            self.state = self.session.status()
        except Exception:
            self.state = {}
            notice = "The session is unavailable. Close this window and ask the facilitator."
        current = self.state
        same_block = current.get("stage") == previous.get("stage") == "authoring" and (
            current["period"] == previous["period"]
        )
        draft = _text(self.prompt) if same_block else ""
        intention = _text(self.intention) if same_block else ""
        active_preview = self.selection.get() if same_block else 0
        for widget in self.content.winfo_children():
            widget.destroy()
        self.photo = None
        self.selection.set(0)
        self.notice.set(notice)
        if not current:
            self.heading.set("Image authoring study")
        elif current["stage"] == "complete":
            self.heading.set("Review image sharing")
            self.build_consent()
        else:
            self.heading.set(f"Block {current['period']} of 2")
            if current["stage"] == "ready":
                self.build_ready()
            else:
                self.build_brief()
                if current["stage"] == "authoring":
                    self.build_authoring(draft, intention, selected or active_preview)
                elif current["stage"] == "survey":
                    self.build_survey()

    def build_brief(self):
        ttk.Label(self.content, text="Design brief").pack(anchor="w")
        frame = ttk.Frame(self.content)
        frame.pack(fill="x", pady=(4, 8))
        body = tk.Text(frame, width=64, height=4, wrap="word")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=body.yview)
        body.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        body.pack(side="left", expand=True, fill="x")
        body.insert("1.0", self.state["brief"])
        body.configure(state="disabled")

    def build_ready(self):
        ttk.Label(
            self.content,
            text=f"You can request up to {self.state['attempt_limit']} images during this block. "
            "Choose one completed image or skip the block. Beginning reveals the brief and starts the clock.",
            wraplength=480,
        ).pack(anchor="w", pady=(0, 8))
        ttk.Button(
            self.content,
            text="Begin block",
            command=lambda: self.advance(self.session.start, "Could not begin this block."),
        ).pack(anchor="w")

    def build_authoring(self, draft, intention, selected):
        body = ttk.Frame(self.content)
        body.pack(fill="both", expand=True)
        controls = ttk.Frame(body)
        controls.pack(side="left", anchor="n", fill="x", expand=True, padx=(0, 12))
        pictures = ttk.Frame(body, width=self.preview_size, height=self.preview_size)
        pictures.pack(side="right", anchor="n")
        pictures.pack_propagate(False)
        self.preview = ttk.Label(pictures, text="No image selected", anchor="center")
        self.preview.pack(fill="both", expand=True)

        ttk.Label(controls, textvariable=self.budget).pack(anchor="w", pady=(0, 6))
        ttk.Label(controls, text="Describe the image you want to make").pack(anchor="w")
        self.prompt = tk.Text(controls, width=36, height=4, wrap="word")
        self.prompt.pack(fill="x", pady=(4, 6))
        self.prompt.insert("1.0", draft)
        pending = self.state["pending_attempt"]
        actions = ttk.Frame(controls)
        actions.pack(fill="x", pady=(0, 6))
        self.generate = ttk.Button(
            actions,
            text="Retry image" if pending else "Generate image",
            command=self.render,
        )
        self.generate.pack(side="left")
        if pending:
            self.prompt.configure(state="disabled")
            ttk.Button(
                actions,
                text="Discard attempt",
                command=lambda: self.advance(
                    self.session.abandon_pending, "Could not discard this attempt."
                ),
            ).pack(side="left", padx=6)

        images = self.state["completed_images"]
        if images:
            ttk.Label(controls, text="Preview a completed image").pack(anchor="w")
            choices = ttk.Frame(controls)
            choices.pack(anchor="w", pady=(2, 6))
            for position, attempt in enumerate(images):
                ttk.Radiobutton(
                    choices,
                    text=f"Image {attempt}",
                    variable=self.selection,
                    value=attempt,
                    command=self.show_attempt,
                ).grid(row=position // 3, column=position % 3, sticky="w")
            if selected in images:
                self.selection.set(selected)
                self.show_attempt()
        ttk.Label(controls, text="What do you want your final image to convey?").pack(anchor="w")
        self.intention = tk.Text(controls, width=36, height=3, wrap="word")
        self.intention.pack(fill="x", pady=(4, 8))
        self.intention.insert("1.0", intention)
        final = ttk.Frame(controls)
        final.pack(fill="x")
        choose = ttk.Button(final, text="Confirm final image", command=self.finish)
        choose.pack(side="left")
        if not images:
            choose.state(["disabled"])
        ttk.Button(final, text="Skip this block", command=self.skip).pack(side="left", padx=6)
        self.tick()

    def tick(self):
        self.timer = None
        remaining = max(0, ceil(self.state["deadline"] - time()))
        used, limit = self.state["attempts_used"], self.state["attempt_limit"]
        clock = f"{remaining // 60}:{remaining % 60:02d} remaining" if remaining else "Time ended"
        self.budget.set(f"{clock}   ·   {used} of {limit} attempts used")
        allowed = self.state["pending_attempt"] or (remaining > 0 and used < limit)
        self.generate.state(["!disabled"] if allowed else ["disabled"])
        if remaining:
            self.timer = self.root.after(250, self.tick)

    def render(self):
        if self.busy:
            return
        prompt = None if self.state["pending_attempt"] else _text(self.prompt)
        if prompt is not None and not 1 <= len(prompt) <= 1600:
            self.notice.set("Enter an image description between 1 and 1,600 characters.")
            return
        self.busy = True
        self.generate.state(["disabled"])
        self.notice.set("Generating your image…")
        self.root.update_idletasks()
        try:
            attempt, _ = self.session.render(prompt, **self.render_options)
        except Exception:
            attempt, notice = None, "Could not generate the image. Check the available actions."
        else:
            notice = "Image ready. You can revise your description or choose a final image."
        finally:
            self.busy = False
        self.refresh(notice, selected=attempt)

    def show_attempt(self):
        self.show_image(self.preview, lambda: self.session.image(self.selection.get()))

    def show_image(self, label, read):
        try:
            with Image.open(io.BytesIO(read()), formats=("PNG",)) as image:
                image.thumbnail((self.preview_size, self.preview_size), Image.Resampling.LANCZOS)
                self.photo = ImageTk.PhotoImage(image, master=self.root)
        except Exception:
            self.photo = None
            label.configure(image="", text="Image unavailable")
            self.notice.set("Could not display this image.")
            return
        label.configure(image=self.photo, text="")

    def finish(self):
        selection = self.selection.get()
        if selection not in self.state["completed_images"]:
            self.notice.set("Choose a completed image to confirm.")
            return
        intention = _text(self.intention)
        if not 1 <= len(intention) <= 1200:
            self.notice.set("Describe your intention in 1 to 1,200 characters.")
            return
        if messagebox.askyesno(
            "Confirm final image",
            f"Use image {selection} as your final choice?",
            parent=self.root,
        ):
            self.advance(
                lambda: self.session.finish(selection, intention=intention),
                "Could not save your final image.",
            )

    def skip(self):
        if messagebox.askyesno(
            "Skip this block", "Continue without a final image for this block?", parent=self.root
        ):
            self.advance(self.session.finish, "Could not skip this block.")

    def build_survey(self):
        period = self.state["period"]
        fit = tk.IntVar(self.root)
        if period in self.state["finals"]:
            preview = ttk.Label(self.content)
            preview.pack(anchor="w")
            self.show_image(preview, lambda: self.session.final_image(period))
            ttk.Label(self.content, text="How well did this image convey your intention?").pack(
                anchor="w", pady=(6, 4)
            )
            ratings = ttk.Frame(self.content)
            ratings.pack(anchor="w")
            for value in range(1, 8):
                ttk.Radiobutton(ratings, text=str(value), value=value, variable=fit).pack(
                    side="left"
                )
            ttk.Label(
                self.content, text="1 Very low   ·   7 Very high   ·   Rating optional"
            ).pack(anchor="w")
        else:
            ttk.Label(self.content, text="This block ended without a final image.").pack(
                anchor="w"
            )
        ttk.Button(
            self.content,
            text="Continue",
            command=lambda: self.advance(
                lambda: self.session.survey(intention_fit=fit.get() or None),
                "Could not save this response.",
            ),
        ).pack(anchor="w", pady=(6, 0))

    def build_consent(self):
        ttk.Label(
            self.content,
            text="For each block you share, judges receive the final image and design brief. "
            "The study facilitator also receives the study slot, block order, tool condition, "
            "attempt count, and your intention-fit and creativity-support scores if provided.",
            wraplength=480,
        ).pack(anchor="w")
        if not self.state["finals"]:
            ttk.Label(self.content, text="This session has no final images to share.").pack(
                anchor="w", pady=(6, 0)
            )
            return
        choices = {}
        revision = self.state["sharing_revision"]
        preview = ttk.Label(self.content)
        for period in self.state["finals"]:
            row = ttk.Frame(self.content)
            row.pack(anchor="w", pady=(6, 0))
            checked = choices[period] = tk.BooleanVar(self.root, period in self.state["approved"])
            ttk.Checkbutton(
                row, text=f"Share final image from block {period}", variable=checked
            ).pack(side="left")
            ttk.Button(
                row,
                text="Review image",
                command=lambda number=period: self.show_image(
                    preview, lambda: self.session.final_image(number)
                ),
            ).pack(side="left", padx=6)
        preview.pack(anchor="w")
        ttk.Button(
            self.content,
            text="Save sharing choices",
            command=lambda: self.advance(
                lambda: self.session.consent(
                    [period for period, flag in choices.items() if flag.get()],
                    expected_revision=revision,
                ),
                "Could not save your sharing choices. Review the current choices and try again.",
                "Sharing choices saved.",
            ),
        ).pack(anchor="w", pady=(6, 0))

    def advance(self, operation, failure, success=""):
        try:
            operation()
        except Exception:
            self.refresh(failure)
        else:
            self.refresh(success)


def run_authoring(session, *, apparatus, renderer, semantic_model=None):
    """Open the local participant display on the journal's owning thread."""
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError("Authoring needs Tk and a graphical display.") from exc
    AuthoringView(
        root, session, apparatus=apparatus, renderer=renderer, semantic_model=semantic_model
    )
    root.mainloop()
