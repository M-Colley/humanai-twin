"""Let an owner review and lift protections on recording ranges."""

import tkinter as tk
from tkinter import messagebox, ttk

from .replay_blocks import _summary
from .vault import VaultError


class ReplayBlocksPanel(ttk.Frame):
    def __init__(self, parent, vault, status, on_change):
        super().__init__(parent, padding=10)
        self.vault = vault
        self.status = status
        self.on_change = on_change
        self.revision = None
        self._closed = False
        self._confirming = False

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            self,
            columns=("block", "source", "start", "end"),
            show="headings",
            selectmode="browse",
        )
        for key, caption in (
            ("block", "Block ID"),
            ("source", "Source ID"),
            ("start", "First position"),
            ("end", "Last position"),
        ):
            self.tree.heading(key, text=caption)
            self.tree.column(key, width=150, minwidth=100)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.empty = ttk.Label(self)
        self.empty.grid(row=1, column=0, sticky="w", pady=(3, 0))
        bar = ttk.Frame(self)
        bar.grid(row=2, column=0, sticky="w", pady=(7, 0))
        self.lift_button = ttk.Button(bar, text="Lift selected…", command=self.lift_selected)
        self.lift_button.pack(side="left", padx=(0, 4))
        ttk.Button(bar, text="Refresh replay protections", command=self.refresh).pack(side="left")
        self.tree.bind("<<TreeviewSelect>>", self._update_lift)
        self.tree.bind("<Return>", self._lift_from_keyboard)
        self.refresh()

    def _active(self):
        try:
            return not self._closed and bool(self.winfo_exists())
        except tk.TclError:
            return False

    def _clear(self):
        self.revision = None
        rows = self.tree.get_children()
        if rows:
            self.tree.delete(*rows)
        self.empty.configure(text="")
        self._update_lift()

    def _update_lift(self, _event=None):
        if self._active():
            enabled = self.revision is not None and self.tree.selection() and not self._confirming
            self.lift_button.state(["!disabled" if enabled else "disabled"])

    def refresh(self):
        if not self._active():
            return
        try:
            revision, rows = self.vault.replay_blocks_with_revision()
        except VaultError as exc:
            self._clear()
            self.status.set(str(exc))
            return
        if revision == self.revision:
            return
        selected = self.tree.selection()
        self._clear()
        self.revision = revision
        for row in sorted(rows, key=lambda item: (item["source"], item["start"], item["end"])):
            block = _summary(row)
            self.tree.insert(
                "",
                "end",
                iid=block["id"],
                values=(
                    block["id"][:13],
                    block["source_id"],
                    f"{block['start']:,}",
                    f"{block['end']:,}",
                ),
            )
        if selected and self.tree.exists(selected[0]):
            self.tree.selection_set(selected[0])
            self.tree.focus(selected[0])
            self.tree.see(selected[0])
        self.empty.configure(text="" if rows else "No replay protections")
        self._update_lift()

    def _lift_from_keyboard(self, _event):
        self.lift_selected()
        return "break"

    def lift_selected(self):
        if not self._active() or self._confirming or self.revision is None:
            return
        selected = self.tree.selection()
        if not selected:
            return
        identifier, revision = selected[0], self.revision
        self._confirming = True
        self._update_lift()
        try:
            confirmed = messagebox.askyesno(
                "Lift replay protection",
                "Lift protection for the selected range?\n\n"
                "Future replay can present this range for review. Saving it requires a new approval.",
                parent=self,
            )
        except tk.TclError:
            if self._active():
                raise
            return
        finally:
            self._confirming = False
            self._update_lift()
        if not confirmed or not self._active():
            return
        if self.tree.selection() != selected:
            self.status.set("The selection changed. Review the protection again.")
            return
        try:
            lifted = self.vault.lift_replay_block(identifier, revision=revision)
        except VaultError as exc:
            self._clear()
            self.refresh()
            self.status.set(str(exc))
            return
        self.refresh()
        if lifted:
            self.on_change()
            if self._active():
                self.status.set("Replay protection lifted.")
        else:
            self.status.set("The selected replay protection is no longer present.")

    def close(self):
        """Clear the displayed snapshot before the owner vault locks."""
        if self._active():
            self._clear()
        self._closed = True
        self.vault = None
        self.on_change = None
