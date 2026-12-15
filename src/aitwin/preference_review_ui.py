"""Inline, read-only evidence for an owner's choice review."""

from tkinter import ttk

from PIL import ImageTk

from .desktop import _action, _display, _text
from .preference_review import impact, preview
from .visual_memory import render_visual

_PATTERNS = {
    "reversal": "The earlier model favored the other option in all three choices.",
    "consistent": "The earlier model favored your selection in all three choices.",
    "mixed": "The three choices show a mix of results.",
    "uncertain": "The earlier model had no clear favorite in these three choices.",
}
_PREDICTIONS = {
    "agree": "Earlier model favored your selection.",
    "disagree": "Earlier model favored the other option.",
    "uncertain": "Earlier model had no clear favorite.",
}


def _source(item):
    details = [item["description"]]
    if item["tags"]:
        details.append(", ".join(item["tags"]))
    details.extend(item[key] for key in ("appearance", "sound") if item.get(key))
    details.append(f"{item['occurred_at']} [{item['id']}]")
    return "\n".join(details)


def _summary(review):
    if review["signal"] == "insufficient":
        count = review["eligible"]
        unit = "choice" if count == 1 else "choices"
        guidance = review["reason"] or (
            "Teach at least six choices to compare three recent choices with earlier ones."
        )
        return f"{count} eligible {unit} in this period. {guidance}"
    rows = [
        _PATTERNS[review["signal"]],
        f"The model used {review['earlier']} earlier choices to predict the latest three. "
        "Only you can decide whether your preferences changed.",
    ]
    if review["distinct_pairs"] == 1:
        rows.append("All three choices compare the same pair. They cover one example.")
    elif review["distinct_pairs"] == 2:
        rows.append("Two choices compare the same pair. They cover two examples in total.")
    if reason := review.get("reason"):
        rows.append(reason)
    return " ".join(rows)


class ChoiceReview(ttk.Frame):
    def __init__(self, parent, keep, restart):
        super().__init__(parent)
        self.current = None
        self.images = []
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.output = _text(self, height=6, readonly=True)
        self.output.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.output.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.output.configure(yscrollcommand=scroll.set, takefocus=True)
        actions = ttk.Frame(self)
        actions.grid(row=1, columnspan=2, sticky="ew", pady=(8, 0))
        self.keep_button = ttk.Button(actions, text="Keep all choices", command=keep)
        self.keep_button.pack(side="left")
        self.apply_button = ttk.Button(
            actions, text="Use recent choices…", command=_action(parent, restart)
        )
        self.apply_button.pack(side="left", padx=8)

    def clear(self):
        self.current = None
        self.apply_button.state(["disabled"])
        _display(self.output, "")
        self.images.clear()
        self.grid_remove()

    def _show_impact(self, changes, images, purpose):
        text = self.output
        text.insert("end", "\n\nWhat would change for this cue?\n", "heading")
        if not any(changes.values()):
            text.insert("end", "Neither option found matching evidence.")
            return
        if images:
            text.insert(
                "end",
                "Generated patterns with the same seed. Left to right, keep all or use recent.\n",
            )
            for image in images:
                bitmap = ImageTk.PhotoImage(image, master=self)
                self.images.append(bitmap)
                text.image_create("end", image=bitmap, padx=6, pady=4)
            text.insert("end", "\n")
        for key, title in (("current", "Keep all choices"), ("recent", "Use recent choices")):
            text.insert("end", f"\n{title}\n", "heading")
            for index, hit in enumerate(changes[key], 1):
                label = f"{index}. "
                if purpose == "create":
                    label += f"{hit['weight']:.1%} of the source weight. "
                text.insert("end", label + _source(hit) + "\n")
            if not changes[key]:
                text.insert("end", "No matching evidence.\n")

    def show(self, live, context, purpose, purpose_label, query, options):
        review = preview(live.vault, context, purpose)
        changes = None
        images = []
        if review["confirmation"] and (query.strip() or options.get("cue") is not None):
            twin = live.current()
            changes = impact(twin, review, query, **options)
            if options["visual"] and all(changes.values()):
                for rows in changes.values():
                    weights = {row["id"]: row["weight"] for row in rows}
                    image, _ = render_visual(
                        [twin.records[uid] for uid in weights],
                        list(weights),
                        weights=weights,
                        size=128,
                    )
                    images.append(image)
        with live.vault.guard_revision(review["revision"]):
            self.current = review
            text = self.output
            text.configure(state="normal")
            text.tag_configure("heading", font="TkHeadingFont", spacing3=4)
            text.insert("end", f"“{context}” for {purpose_label}\n", "heading")
            text.insert("end", _summary(review))
            if changes is not None:
                self._show_impact(changes, images, purpose)
            elif review["confirmation"]:
                text.insert("end", " Enter a cue and review again to compare both options.")
            for index, row in enumerate(review["recent"], 1):
                text.insert("end", "\n\n")
                text.insert("end", f"{index}.  {row['occurred_at']}\n", "heading")
                text.insert("end", _PREDICTIONS[row["prediction"]] + "\n\n")
                text.insert("end", "You chose\n", "heading")
                text.insert("end", _source(row["winner"]) + "\n\n")
                text.insert("end", "Other option\n", "heading")
                text.insert("end", _source(row["other"]) + "\n")
                text.insert("end", f"Choice record [{row['id']}]")
            text.configure(state="disabled")
            self.output.yview_moveto(0)
            self.apply_button.state(["!disabled" if review.get("confirmation") else "disabled"])
            self.grid()
        self.output.focus_set()
