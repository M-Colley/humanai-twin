"""Local, opt-in reminder notifications during a bounded field session."""

import json
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, datetime
from queue import Empty, SimpleQueue
from threading import Event

from . import field_aria, intentions
from .field_control import FieldVeto
from .vault import VaultError


def _current(expiry):
    return expiry is None or datetime.now(UTC) < datetime.fromisoformat(expiry)


class FieldReminders:
    """Keep private evidence on the vault thread. Only the owner can request the text."""

    def __init__(self, vault, control):
        self.vault = vault
        self.control = control
        self.watcher = intentions.Watcher(vault)
        self.pending = {}

    def _publish(self, action, aria=None):
        # A stable vault revision also pins the replay blocks we read after START.
        with self.vault.guard_revision(self.watcher.revision):
            if aria is not None:
                field_aria.require_replay_source(aria)
            if self.control is not None:
                return self.control.commit(action)
            return action()

    def _disable(self):
        self.pending.clear()
        self.watcher = None
        print("Reminder checking stopped. Check the current vault before trying again.")

    def _check(self, draft, aria=None):
        if self.watcher is None or (self.control and self.control.vetoed()):
            return

        def notify():
            for row in result["matches"]:
                if row["id"] not in self.pending and _current(row["expires_at"]):
                    self.pending[row["id"]] = row["expires_at"]
                    print("Private reminder available.", flush=True)

        try:
            result = self.watcher.check_draft(draft)
        except ValueError:
            self._disable()
            return
        if any(row["id"] not in self.pending for row in result["matches"]):
            try:
                self._publish(notify, aria)
            except VaultError:
                self._disable()

    def collect_local(self, collect, plan, *, reconnect=None, vetoed=None):
        """Keep the sensor supervisor responsive during owner-side vault reads or matching."""
        # The schedule bounds the queue to 120 drafts. Each entry references the draft
        # already held for review. The worker and supervisor never receive the vault.
        events = SimpleQueue()
        stopped = Event()

        def request(reason):
            answer = Future()
            events.put(("reconnect", (reason, answer)))
            while not answer.done():
                if stopped.wait(0.05) or (vetoed and vetoed()):
                    return False
            return answer.result()

        def supervise():
            try:
                return collect(
                    plan,
                    progress=lambda line: events.put(("progress", line)),
                    on_draft=lambda draft: events.put(("draft", draft)),
                    reconnect=request if reconnect else None,
                    stopped=stopped.is_set,
                    vetoed=vetoed,
                )
            finally:
                events.put(("done", None))

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="field-supervisor") as pool:
            job = None
            try:
                job = pool.submit(supervise)
                while True:
                    try:
                        kind, data = events.get(timeout=0.05)
                    except Empty:
                        continue
                    if kind == "done" or (vetoed and vetoed()):
                        break
                    if kind == "draft":
                        self._check(data)
                    elif kind == "progress":
                        print(data, flush=True)
                    else:
                        reason, answer = data
                        answer.set_result(reconnect(reason))
            except (KeyboardInterrupt, EOFError, FieldVeto):
                # End the worker before admitting any further disclosure or review.
                if job is None:
                    raise
            finally:
                stopped.set()
            return job.result()

    def offer(self, drafts, aria):
        """Recheck authorization after the response. Never wait for input inside a gate."""
        if not drafts:
            return
        if aria is not None:
            for draft in drafts:
                self._check(draft, aria)
        if not self.pending:
            return

        def invite():
            if any(_current(expiry) for expiry in self.pending.values()):
                print(
                    "Type SHOW to display matching reminder text in terminal history "
                    "or Enter to skip: ",
                    end="",
                    flush=True,
                )
                return True
            return False

        def display():
            for row in inventory["reminders"]:
                if (
                    row["id"] in self.pending
                    and row["status"] == "active"
                    and _current(row["expires_at"])
                ):
                    print(json.dumps(row["text"], ensure_ascii=False), flush=True)

        try:
            if not self._publish(invite, aria) or input("").strip() != "SHOW":
                return
            if self.control is not None:
                self.control.check()
            inventory = intentions.inventory(self.vault)
            if inventory["revision"] != self.watcher.revision:
                self._disable()
                return
            self._publish(display, aria)
        except VaultError:
            self._disable()
