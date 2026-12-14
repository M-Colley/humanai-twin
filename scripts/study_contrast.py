"""Collect, decode, and summarize blinded image comparisons locally."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path
from statistics import fmean
from time import monotonic
from zipfile import ZIP_STORED, BadZipFile, ZipFile

from PIL import Image

from aitwin.images import write_new

SLOTS = ("A.png", "B.png")
CHOICES = {"A": "A", "B": "B", "equal": "Equally good", "neither": "Neither"}
MAX_MEMBER = 4 * 1024 * 1024
CONDITIONS = {
    "feedback": ("baseline", "personal"),
    "gaze": ("gaze_region", "whole_frame"),
}
MANIFEST_FIELDS = ("participant", "response", "facilitator")


def _trial(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("Expected a 32-character hexadecimal trial ID.")
    return value


def read_pair(path):
    """Read two size-matched RGB PNGs without extracting participant files to disk."""
    images, hashes = {}, {}
    with Path(path).open("rb") as stream:
        if os.fstat(stream.fileno()).st_size > 2 * MAX_MEMBER + 65536:
            raise ValueError("The participant packet exceeds the size limit.")
        with ZipFile(stream) as packet:
            trial = _trial(packet.comment.decode("ascii"))
            if sorted(packet.namelist()) != list(SLOTS):
                raise ValueError("The packet must contain exactly A.png and B.png.")
            for slot in SLOTS:
                info = packet.getinfo(slot)
                if (
                    info.compress_type != ZIP_STORED
                    or info.extra
                    or info.comment
                    or info.flag_bits
                    or not 0 < info.file_size <= MAX_MEMBER
                    or info.compress_size != info.file_size
                ):
                    raise ValueError(f"Unexpected archive entry for {slot}.")
                raw = packet.read(info)
                hashes[slot] = hashlib.sha256(raw).hexdigest()
                with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
                    width, height = image.size
                    if (
                        not 32 <= width == height <= 1024
                        or image.mode != "RGB"
                        or image.n_frames != 1
                    ):
                        raise ValueError(
                            f"{slot} must be a square, static RGB PNG of 32 to 1024 pixels."
                        )
                    image.verify()
                with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
                    image.load()
                    if image.info != {"Description": "Generated scene from HumanAI Twin"}:
                        raise ValueError(f"{slot} has unexpected PNG metadata.")
                    images[slot] = image.copy()
    if images["A.png"].size != images["B.png"].size:
        raise ValueError("The two participant images must have the same dimensions.")
    return trial, hashes, images


def decode(response, key):
    """Verify the response belongs to this assignment and report the selected condition."""
    if not isinstance(response, dict) or not isinstance(key, dict):
        raise ValueError("Expected a response and a facilitator key in JSON object format.")
    factor = key.get("factor", "feedback")
    if not isinstance(factor, str) or factor not in CONDITIONS:
        raise ValueError("Choose a facilitator key for a feedback or gaze comparison.")
    trial = _trial(response.get("trial_id"))
    if trial != _trial(key.get("trial_id")):
        raise ValueError("The response and facilitator key have different trial IDs.")
    hashes, allocation = response.get("images"), key.get("images")
    if not all(isinstance(x, dict) and set(x) == set(SLOTS) for x in (hashes, allocation)):
        raise ValueError("Both files must identify A.png and B.png.")
    conditions = {}
    for slot in SLOTS:
        sha, entry = hashes[slot], allocation[slot]
        if (
            not isinstance(sha, str)
            or not re.fullmatch(r"[a-f0-9]{64}", sha)
            or not isinstance(entry, dict)
            or sha != entry.get("sha256")
        ):
            raise ValueError(f"The {slot} digest does not match the facilitator key.")
        conditions[slot] = entry.get("condition")
    expected = CONDITIONS[factor]
    if tuple(sorted(str(value) for value in conditions.values())) != expected:
        raise ValueError(
            f"Expected one {expected[0]} and one {expected[1]} image in the allocation."
        )
    choice = response.get("response")
    if not isinstance(choice, str) or choice not in CHOICES:
        raise ValueError("The response must be A, B, equal or neither.")
    if not isinstance(response.get("intention"), str) or not response["intention"].strip():
        raise ValueError("The response needs the participant's stated intention.")
    result = {
        "trial_id": trial,
        "response": choice,
        "selected_condition": conditions.get(f"{choice}.png", choice),
        "byte_identical": hashes["A.png"] == hashes["B.png"],
    }
    if factor == "gaze":
        result["factor"] = factor
    return result


def _read_comparison(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Could not read a comparison JSON file.") from exc


def analyze(manifest):
    """Report equal-weight participant choice shares from verified gaze trials."""
    manifest = Path(manifest)
    distinct = dict.fromkeys((*CONDITIONS["gaze"], "equal", "neither"), 0)
    identical = dict.fromkeys(("image_selected", "equal", "neither"), 0)
    participants = {}
    trials = set()
    try:
        with manifest.open(newline="", encoding="utf-8-sig") as stream:
            rows = csv.DictReader(stream, strict=True)
            fields = rows.fieldnames or ()
            if len(fields) != len(MANIFEST_FIELDS) or set(fields) != set(MANIFEST_FIELDS):
                raise ValueError("Expected manifest columns participant, response, facilitator.")
            for row in rows:
                if None in row or not all(value and value.strip() for value in row.values()):
                    raise ValueError(f"Supply all three values on manifest row {rows.line_num}.")
                participant, response, key = (row[name].strip() for name in MANIFEST_FIELDS)
                try:
                    result = decode(
                        _read_comparison(manifest.parent / response),
                        _read_comparison(manifest.parent / key),
                    )
                    if result.get("factor") != "gaze":
                        raise ValueError("A gaze comparison is required.")
                    trial = result["trial_id"]
                    if trial in trials:
                        raise ValueError("The trial ID already appears in the manifest.")
                except ValueError as exc:
                    raise ValueError(f"Manifest row {rows.line_num}. {exc}") from exc
                trials.add(trial)
                counts = participants.setdefault(
                    participant, dict.fromkeys(CONDITIONS["gaze"], 0)
                )
                selected = result["selected_condition"]
                if result["byte_identical"]:
                    choice = result["response"]
                    identical["image_selected" if choice in {"A", "B"} else choice] += 1
                else:
                    distinct[selected] += 1
                    if selected in counts:
                        counts[selected] += 1
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ValueError("Could not read the comparison manifest as UTF-8 CSV.") from exc
    if not trials:
        raise ValueError("The manifest needs at least one comparison.")
    shares = [
        counts["gaze_region"] / total
        for counts in participants.values()
        if (total := sum(counts.values()))
    ]
    return {
        "factor": "gaze",
        "participants": len(participants),
        "trials": len(trials),
        "byte_identical_pairs": sum(identical.values()),
        "byte_identical_responses": identical,
        "nonidentical_outcomes": distinct,
        "participants_with_decisive_nonidentical_trials": len(shares),
        "mean_participant_gaze_choice_share": fmean(shares) if shares else None,
    }


class Rating:
    def __init__(self, root, packet, destination):
        import tkinter as tk
        from tkinter import ttk

        self.root, self.destination = root, destination
        self.trial, self.hashes, self.images = packet
        self.frame = ttk.Frame(root, padding=12)
        self.frame.pack(fill="both", expand=True)
        self.intention = ""
        self.choice = tk.StringVar(root)
        self.error = tk.StringVar(root)
        self.started = None
        self.saved = False
        root.title("Image comparison")
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        root.bind("<Escape>", lambda _: root.destroy())
        ttk.Label(self.frame, text="What do you want the image to convey?").pack(anchor="w")
        self.intention_box = tk.Text(self.frame, width=48, height=3, wrap="word")
        self.intention_box.pack(fill="x", pady=6)
        ttk.Label(self.frame, textvariable=self.error).pack(anchor="w")
        actions = ttk.Frame(self.frame)
        actions.pack(fill="x")
        self.show_button = ttk.Button(actions, text="Show images", command=self.reveal)
        self.show_button.pack(side="left")
        ttk.Button(actions, text="Cancel", command=root.destroy).pack(side="right")
        self.intention_box.focus_set()

    def reveal(self):
        import tkinter as tk
        from tkinter import ttk

        from PIL import ImageTk

        self.intention = self.intention_box.get("1.0", "end-1c").strip()
        if not self.intention:
            self.error.set("Enter your intended outcome before viewing the images.")
            return
        self.error.set("")
        for widget in self.frame.winfo_children():
            widget.destroy()
        ttk.Label(self.frame, text="Your intended outcome").pack(anchor="w")
        intention_view = tk.Text(self.frame, width=40, height=2, wrap="word")
        intention_view.pack(fill="x", pady=3)
        intention_view.insert("1.0", self.intention)
        intention_view.configure(state="disabled")
        display = ttk.Frame(self.frame)
        display.pack(pady=4)
        available = max(
            32,
            min(
                600,
                (self.root.winfo_screenwidth() - 100) // 2,
                self.root.winfo_screenheight() - 345,
            ),
        )
        self.photos = {}
        for index, slot in enumerate(SLOTS):
            ttk.Label(display, text=slot[0]).grid(row=0, column=index)
            preview = self.images[slot].resize((available, available), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(preview, master=self.root)
            self.photos[slot] = photo
            ttk.Label(display, image=photo).grid(row=1, column=index, padx=3)
        ttk.Label(self.frame, text="Which image better matches your intended outcome?").pack(
            anchor="w"
        )
        choices = ttk.Frame(self.frame)
        choices.pack(anchor="w", pady=4)
        for code, label in CHOICES.items():
            ttk.Radiobutton(choices, text=label, value=code, variable=self.choice).pack(
                side="left"
            )
        ttk.Label(self.frame, text="Explanation (optional)").pack(anchor="w")
        self.explanation = tk.Text(self.frame, width=40, height=2, wrap="word")
        self.explanation.pack(fill="x")
        ttk.Label(self.frame, textvariable=self.error).pack(anchor="w")
        actions = ttk.Frame(self.frame)
        actions.pack(fill="x")
        self.save_button = ttk.Button(actions, text="Save response", command=self.submit)
        self.save_button.pack(side="left")
        ttk.Button(actions, text="Cancel", command=self.root.destroy).pack(side="right")
        self.root.update_idletasks()
        self.started = monotonic()

    def submit(self):
        choice = self.choice.get()
        if choice not in CHOICES:
            self.error.set("Select one response.")
            return
        data = {
            "trial_id": self.trial,
            "images": self.hashes,
            "response": choice,
            "intention": self.intention,
            "explanation": self.explanation.get("1.0", "end-1c").strip(),
            "viewing_seconds": round(monotonic() - self.started, 3),
        }
        try:
            write_new(
                self.destination,
                (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
            )
        except OSError as exc:
            self.error.set(f"Could not save this response. {exc}")
            return
        self.saved = True
        self.root.destroy()


def rate(packet_path, response_path):
    if os.path.lexists(response_path):
        raise FileExistsError(f"Choose a new response file. {response_path} already exists.")
    packet = read_pair(packet_path)
    try:
        import tkinter as tk
    except ImportError as exc:
        raise ValueError("Rating requires Tk and a graphical display.") from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError(f"Could not open the rating window. {exc}") from exc
    viewer = Rating(root, packet, response_path)
    root.mainloop()
    return viewer.saved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("rate", help="record an intention and blinded image choice")
    collect.add_argument("pair", type=Path)
    collect.add_argument("response", type=Path)
    code = sub.add_parser("decode", help="check the trial and decode a saved response")
    code.add_argument("response", type=Path)
    code.add_argument("facilitator", type=Path)
    summary = sub.add_parser("analyze", help="summarize participant choices across gaze trials")
    summary.add_argument(
        "manifest", type=Path, help="CSV with participant, response, facilitator"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "rate":
            rate(args.pair, args.response)
        elif args.command == "decode":
            raw = _read_comparison(args.response)
            key = _read_comparison(args.facilitator)
            print(json.dumps(decode(raw, key), indent=2))
        else:
            print(json.dumps(analyze(args.manifest), indent=2, allow_nan=False))
    except (
        OSError,
        BadZipFile,
        ValueError,
        Image.DecompressionBombError,
        RuntimeError,
        SyntaxError,
    ) as exc:
        print(f"Study comparison failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
