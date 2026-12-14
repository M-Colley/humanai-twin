"""Owner controls for reviewing and applying an interval withdrawal."""

import tkinter as tk
from tkinter import ttk

from .desktop import _action, _display, _text
from .vault import VaultError
from .withdraw import apply_withdrawal, preview_withdrawal

_ACTIONS = {
    "Revoke creation permission": "create",
    "Revoke recall permission": "recall",
    "Forget observations": None,
}
_NO_PREVIEW = "Preview an interval to review affected observations."
_APPLY_LABELS = {
    "forget": "Forget selected observations",
    "forget and block replay": "Forget and block replay",
    "revoke recall": "Revoke recall permission",
    "revoke create": "Revoke creation permission",
}


class WithdrawalPanel(ttk.Frame):
    def __init__(self, parent, vault, status, on_change):
        super().__init__(parent, padding=10)
        self.vault = vault
        self.status = status
        self.on_change = on_change
        self.since = tk.StringVar(self)
        self.before = tk.StringVar(self)
        self.action = tk.StringVar(self, value=next(iter(_ACTIONS)))
        self.block_replay = tk.BooleanVar(self)
        self.summary = tk.StringVar(self, value=_NO_PREVIEW)
        self._preview = None
        self._included = set()
        self._uncertain = set()

        self.columnconfigure(0, weight=1)
        self.rowconfigure(4, weight=1)
        times = ttk.Frame(self)
        times.grid(row=0, sticky="ew")
        times.columnconfigure((0, 1), weight=1, uniform="time")
        for column, (label, variable) in enumerate(
            (
                ("Interval start (inclusive)", self.since),
                ("Interval end (exclusive)", self.before),
            )
        ):
            ttk.Label(times, text=label).grid(row=0, column=column, sticky="w", padx=(0, 8))
            entry = ttk.Entry(times, textvariable=variable, exportselection=False, width=27)
            entry.grid(row=1, column=column, sticky="ew", padx=(0, 8))
            entry.bind("<Return>", lambda _: _action(self, self.preview)())
        ttk.Label(self, text="Use ISO 8601 times such as 2026-01-07T12:00:00Z.").grid(
            row=1, sticky="w", pady=(2, 6)
        )

        controls = ttk.Frame(self)
        controls.grid(row=2, sticky="ew")
        ttk.Label(controls, text="Withdrawal action").grid(row=0, column=0, sticky="w")
        ttk.Combobox(
            controls, values=tuple(_ACTIONS), textvariable=self.action, state="readonly", width=26
        ).grid(row=1, column=0, sticky="w")
        self.block_checkbox = ttk.Checkbutton(
            controls,
            text="Keep matching recordings out of future replays",
            variable=self.block_replay,
        )
        self.block_checkbox.grid(row=1, column=1, padx=8, sticky="w")
        self.preview_button = ttk.Button(
            controls, text="Preview withdrawal", command=_action(self, self.preview)
        )
        self.preview_button.grid(row=1, column=2, sticky="w")
        ttk.Label(self, textvariable=self.summary, wraplength=620, justify="left").grid(
            row=3, sticky="w", pady=(6, 4)
        )

        listing = ttk.Frame(self)
        listing.grid(row=4, sticky="nsew")
        listing.columnconfigure(0, weight=1)
        listing.rowconfigure(0, weight=1)
        columns = (
            ("time", "Recorded time (UTC)", 164),
            ("selection", "Withdrawal selection", 136),
            ("uses", "Allowed uses", 95),
            ("kind", "Type", 65),
            ("replay", "Replay protection", 118),
        )
        self.tree = ttk.Treeview(
            listing,
            columns=[column[0] for column in columns],
            show="headings",
            selectmode="browse",
            height=5,
        )
        for column, label, width in columns:
            self.tree.heading(column, text=label)
            self.tree.column(column, width=width, minwidth=48, stretch=column == "time")
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(listing, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self._selection_changed)
        self.tree.bind("<Return>", lambda _: _action(self, self.inspect)())

        actions = ttk.Frame(self)
        actions.grid(row=5, sticky="ew", pady=(5, 3))
        self.inspect_button = ttk.Button(
            actions, text="Inspect selected", command=_action(self, self.inspect)
        )
        self.inspect_button.pack(side="left")
        self.include_button = ttk.Button(
            actions,
            text="Include uncertain observation",
            command=_action(self, lambda: self._change_inclusion(True)),
        )
        self.include_button.pack(side="left", padx=4)
        self.leave_out_button = ttk.Button(
            actions,
            text="Leave out uncertain observation",
            command=_action(self, lambda: self._change_inclusion(False)),
        )
        self.leave_out_button.pack(side="left")
        inspection = ttk.Frame(self)
        inspection.grid(row=6, sticky="ew")
        inspection.columnconfigure(0, weight=1)
        self.details = _text(inspection, height=4, readonly=True)
        self.details.grid(row=0, column=0, sticky="ew")
        detail_scroll = ttk.Scrollbar(inspection, orient="vertical", command=self.details.yview)
        detail_scroll.grid(row=0, column=1, sticky="ns")
        self.details.configure(yscrollcommand=detail_scroll.set)
        self.apply_button = ttk.Button(
            self, text="Apply withdrawal", command=_action(self, self.apply)
        )
        self.apply_button.grid(row=7, sticky="w", pady=(6, 0))

        self.traces = [
            (variable, variable.trace_add("write", self._scope_changed))
            for variable in (self.since, self.before, self.action, self.block_replay)
        ]
        self.bind("<Destroy>", self._destroyed)
        self._scope_changed()

    def _scope_changed(self, *_):
        forget = _ACTIONS[self.action.get()] is None
        self.block_checkbox.state(["!disabled" if forget else "disabled"])
        if not forget and self.block_replay.get():
            self.block_replay.set(False)
        self.invalidate()

    def _selected(self):
        selected = self.tree.selection()
        return selected[0] if selected else None

    def _selection_changed(self, _event=None):
        _display(self.details, "")
        uid = self._selected()
        self.inspect_button.state(["!disabled" if uid else "disabled"])
        self.include_button.state(["!disabled" if uid in self._uncertain else "disabled"])
        self.leave_out_button.state(["!disabled" if uid in self._included else "disabled"])

    def invalidate(self):
        self._preview = None
        self._included.clear()
        self._uncertain.clear()
        rows = self.tree.get_children()
        if rows:
            self.tree.delete(*rows)
        self.summary.set(_NO_PREVIEW)
        self.apply_button.configure(text="Apply withdrawal")
        self.apply_button.state(["disabled"])
        self._selection_changed()

    def invalidate_if_stale(self, revision):
        if self._preview is not None and self._preview["revision"] != revision:
            self.invalidate()

    def _plan(self, included):
        return preview_withdrawal(
            self.vault,
            since=self.since.get().strip(),
            before=self.before.get().strip(),
            use=_ACTIONS[self.action.get()],
            block_replay=self.block_replay.get(),
            include=sorted(included),
        )

    def preview(self):
        self.invalidate()
        self._present(self._plan(set()), set())

    def _present(self, plan, included):
        selected = self._selected()
        targets, uncertain = plan["targets"], plan["uncertain"]
        blocks = {row["id"] for row in plan.get("planned_replay_blocks", ())}
        unprotected = set(plan.get("unprotected_replay_ids", ()))
        summary = (
            f"Selected {len(targets)}  ·  Timing uncertain {len(uncertain)}  ·  "
            f"Comparisons to remove {len(plan['dependent_comparison_ids'])}"
        )
        if "dependent_reminder_ids" in plan:
            summary += f"  ·  Reminders to remove {len(plan['dependent_reminder_ids'])}"
        if plan["action"] == "forget and block replay":
            summary += f"\nReplay blocks planned {len(blocks)}  ·  No saved source range {len(unprotected)}"
        try:
            with self.vault.guard_revision(plan["revision"]):
                rows = self.tree.get_children()
                if rows:
                    self.tree.delete(*rows)
                self._preview = plan
                self._included = included
                self._uncertain = {row["id"] for row in uncertain}
                for row in [*targets, *uncertain]:
                    uid = row["id"]
                    selection = "Selected"
                    if uid in self._uncertain:
                        selection = "Needs review"
                    elif uid in included:
                        selection = "Included after review"
                    replay = "Block planned" if uid in blocks else ""
                    if uid in unprotected:
                        replay = "No saved range"
                    self.tree.insert(
                        "",
                        "end",
                        iid=uid,
                        values=(
                            row["occurred_at"] or "Time unavailable",
                            selection,
                            ", ".join(row["uses"]) or "none",
                            row["modality"] or "",
                            replay,
                        ),
                    )
                self.summary.set(summary)
                self.apply_button.configure(text=_APPLY_LABELS[plan["action"]])
                self.apply_button.state(["!disabled" if targets else "disabled"])
                if selected and self.tree.exists(selected):
                    self.tree.selection_set(selected)
                    self.tree.focus(selected)
                    self.tree.see(selected)
                self._selection_changed()
        except VaultError:
            self.invalidate()
            raise

    def _change_inclusion(self, include):
        uid = self._selected()
        eligible = self._uncertain if include else self._included
        if self._preview is None or uid not in eligible:
            return
        desired = self._included | {uid} if include else self._included - {uid}
        try:
            plan = self._plan(desired)
            if plan["revision"] != self._preview["revision"]:
                raise VaultError("The vault changed. Preview the withdrawal again.")
            self._present(plan, desired)
        except ValueError:
            self.invalidate()
            raise

    def inspect(self):
        uid = self._selected()
        plan = self._preview
        if uid is None or plan is None:
            return
        row = next(row for row in [*plan["targets"], *plan["uncertain"]] if row["id"] == uid)
        try:
            saved = self.vault.get(uid)
            lines = [f"Record {uid}"]
            if row.get("last_sample_at"):
                lines.append(f"Saved end time {row['last_sample_at']}")
            if "reason" in row:
                lines.append(row["reason"])
            block = next(
                (item for item in plan.get("planned_replay_blocks", ()) if item["id"] == uid),
                None,
            )
            if block is not None:
                lines.append(
                    f"Replay block positions {block['start']:,} through {block['end']:,} (inclusive)"
                )
            lines.append(saved["description"])
            with self.vault.guard_revision(plan["revision"]):
                _display(self.details, "\n".join(lines))
        except KeyError as exc:
            self.invalidate()
            raise VaultError(
                "The observation is unavailable. Preview the withdrawal again."
            ) from exc
        except VaultError:
            self.invalidate()
            raise

    def apply(self):
        plan = self._preview
        if plan is None or not plan["targets"]:
            return
        try:
            receipt = apply_withdrawal(self.vault, plan)
        except VaultError:
            self.invalidate()
            raise
        self.invalidate()
        self.on_change()
        count = len(receipt["changed_ids"])
        comparisons = len(receipt["removed_comparison_ids"])
        message = (
            f"Applied withdrawal to {count} observations. Removed {comparisons} comparisons."
        )
        if "removed_reminder_ids" in receipt:
            message += f" Removed {len(receipt['removed_reminder_ids'])} reminders."
        if "blocked_replay_ids" in receipt:
            blocks = len(receipt["blocked_replay_ids"])
            message += f" Replay blocks saved {blocks}."
        self.status.set(message)

    def _destroyed(self, event):
        if event.widget is self:
            for variable, token in self.traces:
                variable.trace_remove("write", token)
            self.traces.clear()
            self._preview = None
            self._included.clear()
            self._uncertain.clear()
