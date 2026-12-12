"""Connect desktop setup, supervised field capture, and private owner review."""

import re
from pathlib import Path
from tkinter import ttk

from . import field
from .episodes import ReviewSkipped, ReviewSplit
from .field_capture import FieldCapture
from .field_control import FieldVeto
from .field_drafts import FieldDrafts
from .field_review_ui import FieldReviewPanel
from .field_setup_ui import FieldSetupPanel

_PUBLIC_VETO = "Bystander stop or panel unavailable. Pending observations were discarded."
_CHECK_GLASSES = "Check the glasses and stop any active stream."


class FieldSessionPane(ttk.Frame):
    def __init__(self, parent, vault, status, on_change, *, reserve, retire, models):
        super().__init__(parent)
        self.vault = vault
        self.status = status
        self._on_change = on_change
        self._reserve = reserve
        self._retire = retire
        self._models = models
        self.job = None
        self._poll_id = None
        self._closing = None
        self._drafts = None
        self._approved = set()
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.setup = FieldSetupPanel(
            self,
            self.prepare,
            self.stop,
            self.discard,
            on_begin=self.begin,
            on_reconnect=self.reconnect,
            on_reaction=self.mark_reaction,
        )
        self.setup.grid(row=0, column=0, sticky="nsew")
        self.review = FieldReviewPanel(self, self._decide, self.status)

    def prepare(self, args):
        if self.job is not None:
            return
        self._reserve()
        models = self._models()
        if args.mode != "audio" and models["image"]:
            args.vision_model = Path(models["image"])
        if args.mode != "image" and models["audio"]:
            args.speech_model = Path(models["audio"])
        plan = field.session_plan(args)
        if (
            plan.aria is not None
            and plan.aria.replay is not None
            and self.vault.format_version < 2
        ):
            raise ValueError(
                "Aria replay needs a version 2 vault. Use migrate to make a copy first."
            )
        self._grouped = args.episodes
        self._semantic_model = args.episode_text_model
        self._slot_total = len(plan.offsets())
        self._stop_requested = False
        self._summary = None
        self._approved.clear()
        self.status.set("")
        self.job = FieldCapture(plan, bystander=args.bystander_control)
        self.setup.set_state("preparing")
        self._poll_id = self.after(60, self._poll)

    def begin(self):
        if self.job is not None and self._closing is None:
            self.setup.set_state("capturing", "Starting the selected sensors.")
            self.job.begin()

    def stop(self):
        if self.job is not None and self._closing is None:
            self._stop_requested = True
            self.setup.set_state("stopping")
            self.job.stop()

    def reconnect(self):
        if self.job is not None and self._closing is None:
            self.setup.set_state("capturing", "Reopening the selected sensors.")
            self.job.reconnect()

    def mark_reaction(self, value):
        if self.job is None or self._closing is not None or self._stop_requested:
            return False
        try:
            return self.job.mark_reaction(value)
        except FieldVeto:
            self._finish(_PUBLIC_VETO)
            return False

    def discard(self):
        self._finish("Pending observations were discarded.")

    def _poll(self):
        self._poll_id = None
        job = self.job
        finished = job.finished
        if self._closing is None:
            try:
                if job.vetoed():
                    self._finish(_PUBLIC_VETO)
                for kind, data in job.events():
                    if self._closing is not None:
                        break
                    self._receive(kind, data)
            except FieldVeto:
                self._finish(_PUBLIC_VETO)
            except (OSError, RuntimeError, ValueError) as exc:
                self._finish(str(exc) or "The field session ended.")
        if finished:
            self.job = None
            message = self._closing or "The field session ended."
            self._closing = None
            if job.shutdown_unconfirmed and _CHECK_GLASSES not in message:
                message = f"{message} {_CHECK_GLASSES}"
            self.setup.set_state("idle", message)
            self.status.set(message)
        else:
            self._poll_id = self.after(60, self._poll)

    def _receive(self, kind, data):
        if kind == "authorize_replay":
            self.job.authorize_replay(self.vault.replay_block_ranges(data))
        elif kind == "ready" or (kind == "capturing" and not self._stop_requested):
            self.setup.set_state(kind)
        elif kind == "progress":
            slot = re.match(r"Slot (\d+)/", data)
            self.setup.show_progress(
                data, completed=int(slot[1]) if slot else None, total=self._slot_total
            )
        elif kind == "reaction_available":
            self.setup.set_reaction_available(data and not self._stop_requested)
        elif kind == "reconnect" and not self._stop_requested:
            self.setup.set_state(
                "reconnect", f"{data} Check the selected devices before reconnecting."
            )
        elif kind == "review":
            self._start_review(*data)
        elif kind == "veto":
            self._finish(_PUBLIC_VETO)
        elif kind == "error":
            self._finish(data)

    def _start_review(self, plan, identity, drafts, report):
        blocked = sum(slot["status"] == "replay_blocked" for slot in report["slots"])
        summary = [f"Protected replay samples skipped {blocked}."] if blocked else []
        if marks := report.get("reaction_marks"):
            if marks["matched"]:
                summary.append(f"Samples with owner marks {marks['matched']}.")
            if marks["unmatched"]:
                summary.append(f"Unmatched marks discarded {marks['unmatched']}.")
        self._summary = " ".join(summary) or None
        if not drafts:
            outcome = self._summary or report["reason"]
            self._finish(f"No drafts to review. {outcome}")
            return
        self._drafts = FieldDrafts(
            self.vault,
            plan,
            identity,
            drafts,
            report,
            grouped=self._grouped,
            semantic_model=self._semantic_model,
        )
        self.setup.set_state("review")
        self.setup.grid_remove()
        self.review.grid(row=0, column=0, sticky="nsew")
        self.status.set(self._summary or "Review the completed observations before saving.")
        self._present()

    def _disclose(self, render):
        if self._drafts is None or self._closing is not None:
            return False
        try:
            self.job.guard(lambda: self._drafts.disclose(render))
        except FieldVeto:
            self._finish(_PUBLIC_VETO)
            return False
        except (OSError, ValueError) as exc:
            self._finish(str(exc))
            return False
        return True

    def _present(self, message=None):
        if self._closing is not None:
            return
        if not self._drafts:
            result = f"Field review finished. Approved records {len(self._approved)}."
            details = " ".join(item for item in (message, self._summary) if item)
            self._finish(f"{result} {details}".strip())
            return

        def render():
            draft, slots, notice = self._drafts.preview()
            self.review.present(draft, slots=slots, notice=notice, disclose=self._disclose)

        if self._disclose(render) and message:
            self.status.set(message)

    def _decide(self, action, value):
        if action == "discard_remaining":
            self.discard()
            return
        if not self._disclose(lambda: None):
            return
        message = None
        try:
            if action == "save":
                outcome, reused = self.job.guard(lambda: self._drafts.save(value))
                if isinstance(outcome, ReviewSplit):
                    message = (
                        f"{outcome.message} Review each piece with its original description."
                    )
                elif isinstance(outcome, ReviewSkipped):
                    message = outcome.message
                else:
                    self._approved.add(outcome)
                    self._on_change()
                    message = (
                        "Earlier approval retained with its saved description and permissions."
                        if reused
                        else "Observation approved."
                    )
            elif action == "split":
                index, edited = value
                self._drafts.split((index,), edited)
            else:
                self._drafts.discard()
        except FieldVeto:
            self._finish(_PUBLIC_VETO)
            return
        except (OSError, ValueError) as exc:
            if self._disclose(lambda: None):
                self.status.set(str(exc))
                return False
            return
        self._present(message)

    def revalidate(self):
        if self._drafts is not None:
            self._disclose(lambda: None)

    def _clear_review(self):
        self.review.clear()
        self.review.grid_remove()
        if self._drafts is not None:
            self._drafts.clear()
            self._drafts = None

    def _finish(self, message):
        if self.job is None or self._closing is not None:
            return
        self.job.close()
        self._closing = message
        self._clear_review()
        self.setup.grid()
        self.setup.set_state("stopping", message)

    def close(self):
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        self._clear_review()
        self.setup.clear()
        if self.job is not None:
            self.job.close()
            self._retire(self.job)
            self.job = None
