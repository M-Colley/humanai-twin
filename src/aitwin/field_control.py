"""Coordinate a visible bystander stop control with owner-approved field saves."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

_PHASES = {
    "ready": "Ready. Sampling has not started.",
    "capturing": "Preparing devices or sampling.",
    "reconnecting": "Sensors have stopped. The owner can confirm reconnection. You can still stop the session.",
    "review": "Sampling has ended. The owner is reviewing pending observations.",
}
_PHASE_TOKENS = {phase.encode("ascii"): phase for phase in _PHASES}
_DEVICES = {
    "image": "Camera",
    "audio": "Microphone",
    "paired": "Camera and microphone",
    "aria": "Aria glasses with camera and microphone",
    "aria_replay": "Local Aria recording",
    "aria_gaze": "Aria glasses with camera, microphone and eye gaze",
    "aria_replay_gaze": "Local Aria recording with eye gaze",
}
_SAMPLING = {
    "image": "The camera may stay active between scheduled images.",
    "audio": "The microphone collects bounded audio clips at scheduled times.",
    "aria": "Camera and microphone data can stream continuously during sampling. The selected profile can activate additional sensors.",
    "aria_replay": "The computer replays a selected recording for review.",
    "aria_gaze": "The selected profile can stream camera, microphone and wearer eye gaze during sampling.",
    "aria_replay_gaze": "The computer replays camera, microphone and wearer eye gaze for review.",
}
_SAMPLING["paired"] = _SAMPLING["image"] + " " + _SAMPLING["audio"]
_START_TIMEOUT = 8.0
_HEARTBEAT_TIMEOUT = 3.0


class FieldVeto(InterruptedError):
    """The local bystander control stopped the session or became unavailable."""


def _launch(mode):
    # The child receives display and interpreter settings, a private status pipe, and no vault.
    allowed = {
        "systemroot",
        "windir",
        "tmp",
        "temp",
        "tcl_library",
        "tk_library",
        "lang",
        "lc_ctype",
        "display",
        "wayland_display",
        "xdg_runtime_dir",
        "xauthority",
    }
    env = {k: v for k, v in os.environ.items() if k.lower() in allowed}
    module = Path(__file__).resolve()
    executable = sys.executable
    if os.name == "nt":
        # A venv launcher spawns a second Python process on Windows. Hold the real GUI process
        # handle so a stalled event loop can be killed and reaped even after its pipes fail.
        base = getattr(sys, "_base_executable", None)
        if base and Path(base).is_file():
            executable = base
    return subprocess.Popen(
        [executable, "-I", "-S", "-u", str(module), "--panel", mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        cwd=module.parent,
        env=env,
        bufsize=0,
        close_fds=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


class BystanderControl:
    """A session-scoped stop latch with an independent monitor and serialized save admission."""

    def __init__(self, mode="paired"):
        if not isinstance(mode, str) or mode not in _DEVICES:
            raise ValueError("Choose an available field source for the bystander panel.")
        self._mode = mode
        self._process = None
        self._reader = None
        self._used = False
        self._stop = threading.Event()
        self._display = threading.Event()
        self._phase_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._commit_lock = threading.Lock()
        self._shown = None
        self._last_seen = 0.0

    def __enter__(self):
        if self._used:
            raise ValueError("Open a new bystander control for each field session.")
        self._used = True
        try:
            self._process = _launch(self._mode)
            self._reader = threading.Thread(target=self._listen, daemon=True)
            self._reader.start()
            if not self._display.wait(_START_TIMEOUT) or self._shown != "ready":
                raise FieldVeto("The bystander panel could not open. Field sampling is stopped.")
            self.check()
            return self
        except BaseException as exc:
            self._latch()
            self.close()
            if isinstance(exc, OSError) and not isinstance(exc, FieldVeto):
                raise FieldVeto("The bystander panel could not start.") from exc
            raise

    def _latch(self):
        self._stop.set()
        self._display.set()

    def _send(self, token):
        try:
            with self._write_lock:
                self._process.stdin.write((token + "\n").encode("ascii"))
                self._process.stdin.flush()
        except (OSError, ValueError):
            self._latch()
            raise FieldVeto("Lost contact with the bystander panel.") from None

    def _listen(self):
        try:
            for line in self._process.stdout:
                token = line.rstrip(b"\r\n")
                now = time.monotonic()
                expired = self._last_seen and now - self._last_seen > _HEARTBEAT_TIMEOUT
                if token == b"stop" or expired:
                    self._latch()
                    # Acknowledgment comes after any save admitted before this request.
                    with self._commit_lock:
                        self._send("stopped")
                    return
                elif token == b"pulse":
                    self._last_seen = now
                elif token in _PHASE_TOKENS:
                    self._last_seen = now
                    self._shown = _PHASE_TOKENS[token]
                    self._display.set()
                else:
                    break
        except (OSError, ValueError):
            pass
        finally:
            self._latch()

    def vetoed(self):
        process = self._process
        if process is None:
            return True
        if process.poll() is not None or time.monotonic() - self._last_seen > _HEARTBEAT_TIMEOUT:
            self._latch()
        return self._stop.is_set()

    def check(self):
        if self.vetoed():
            raise FieldVeto("Bystander stop or panel unavailable. Discard pending observations.")

    def set_phase(self, phase):
        if phase not in _PHASES:
            raise ValueError(f"Choose a bystander panel phase from {', '.join(_PHASES)}.")
        with self._phase_lock:
            self._display.clear()
            self.check()
            self._send(phase)
            if not self._display.wait(_HEARTBEAT_TIMEOUT) or self._shown != phase:
                self._latch()
            self.check()

    def commit(self, action):
        with self._commit_lock:
            self.check()
            return action()

    def close(self):
        terminal = "close" if self._stop.is_set() else "complete"
        self._latch()
        process = self._process
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    self._send(terminal)
                except FieldVeto:
                    pass
                try:
                    process.wait(timeout=0.7)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=1.0)
        finally:
            if self._reader and self._reader.is_alive():
                self._reader.join(timeout=0.4)
            for stream in (process.stdin, process.stdout):
                with suppress(OSError):
                    stream.close()

    def __exit__(self, exc_type, _exc, _tb):
        if exc_type is not None:
            self._latch()
        self.close()


def _panel(mode):
    import tkinter as tk

    def send(token):
        print(token, flush=True)

    incoming = queue.SimpleQueue()

    def read_commands():
        # Read the operating system handle directly so a daemon thread never holds stdin's
        # buffered-reader lock when the window closes before its parent.
        pending = b""
        try:
            while data := os.read(sys.stdin.fileno(), 128):
                lines = (pending + data).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    incoming.put(line.rstrip(b"\r"))
        finally:
            incoming.put(b"disconnect")

    root = tk.Tk()
    root.title("Field session · Bystander control")
    root.attributes("-topmost", True)
    root.configure(padx=20, pady=16)
    state = tk.StringVar(root, _PHASES["ready"])
    tk.Label(root, text="Local field session", font=("TkDefaultFont", 16, "bold")).pack(
        anchor="w"
    )
    tk.Label(root, text=f"Devices requested: {_DEVICES[mode]}", anchor="w").pack(anchor="w")
    tk.Label(root, text=_SAMPLING[mode], wraplength=420, justify="left").pack(anchor="w")
    tk.Label(root, textvariable=state, wraplength=420, justify="left").pack(anchor="w", pady=10)
    stopped = False

    def request(_event=None):
        nonlocal stopped
        if not stopped:
            stopped = True
            state.set("Stop requested. Waiting for any save already in progress.")
            button.configure(state="disabled")
            send("stop")
        return "break"

    def closing():
        request()
        root.destroy()

    button = tk.Button(
        root,
        text="STOP + DISCARD PENDING",
        command=request,
        takefocus=True,
        bg="#9b2026",
        fg="white",
        font=("TkDefaultFont", 14, "bold"),
        padx=14,
        pady=10,
    )
    button.pack(fill="x")
    tk.Label(
        root,
        text="Anyone present may press this button or the Space key in this window.",
        wraplength=420,
        justify="left",
    ).pack(anchor="w", pady=(8, 0))
    root.protocol("WM_DELETE_WINDOW", closing)
    root.bind_all("<KeyPress-space>", request)
    root.bind_all("<Escape>", request)
    button.focus_set()
    threading.Thread(target=read_commands, daemon=True).start()

    def poll():
        nonlocal stopped
        if not root.winfo_viewable() or root.state() in ("iconic", "withdrawn"):
            closing()
            return
        while True:
            try:
                token = incoming.get_nowait()
            except queue.Empty:
                break
            if token in (b"close", b"disconnect"):
                root.destroy()
                return
            if token == b"complete":
                button.configure(state="disabled")
                state.set("Session complete.")
                root.after(150, root.destroy)
                return
            if token == b"stopped":
                stopped = True
                button.configure(state="disabled")
                state.set("Stop recorded. Pending saves are blocked.")
            elif token in _PHASE_TOKENS and not stopped:
                phase = _PHASE_TOKENS[token]
                state.set(_PHASES[phase])
                root.update_idletasks()
                send(phase)
            elif not stopped:
                closing()
                return
        if not stopped:
            send("pulse")
        root.after(100, poll)

    def announce():
        if not root.winfo_viewable() or root.state() in ("iconic", "withdrawn"):
            closing()
            return
        send("ready")
        poll()

    def ready(_event):
        if root.winfo_viewable():
            root.unbind("<Map>")
            root.after_idle(announce)

    root.bind("<Map>", ready)
    root.mainloop()


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--panel":
    if sys.argv[2] not in _DEVICES:
        raise SystemExit(2)
    _panel(sys.argv[2])
