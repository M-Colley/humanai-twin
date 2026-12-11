import subprocess
import sys
import threading
import time

import pytest

from aitwin import field_control as fc


def test_real_aria_panel_acknowledges_reconnection_and_review_then_closes():
    tk = pytest.importorskip("tkinter")
    try:
        display = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A graphical display is required: {exc}")
    display.withdraw()
    display.destroy()
    with fc.BystanderControl(mode="aria") as control:
        panel = control._process
        control.set_phase("capturing")
        control.set_phase("reconnecting")
        control.set_phase("capturing")
        control.set_phase("review")
        assert control.commit(lambda: "accepted") == "accepted"
    assert panel.returncode == 0 and control.vetoed()


def test_aria_panel_discloses_camera_and_microphone():
    label = fc._DEVICES["aria"].casefold()
    assert "camera" in label and "microphone" in label
    assert "additional sensors" in fc._SAMPLING["aria"]


_PANEL = """
import os, pathlib, queue, sys, threading, time
folder, mode = pathlib.Path(sys.argv[1]), sys.argv[2]
if mode == "unavailable":
    sys.exit(2)
commands = queue.Queue()
def reader():
    for line in sys.stdin.buffer:
        commands.put(line.strip().decode())
threading.Thread(target=reader,daemon=True).start()
print("ready",flush=True)
clicked=False
while True:
    if (folder/"click").exists() and not clicked:
        clicked=True
        print("stop",flush=True)
    if not clicked and mode != "silent":
        print("pulse",flush=True)
    try: command=commands.get(timeout=0.015)
    except queue.Empty: continue
    if command in ("close","complete"):
        (folder/"terminal").write_text(command)
        if mode == "stubborn": continue
        os._exit(0)
    if command == "stopped":
        (folder/"ack").touch()
    elif mode != "no_display":
        print(command,flush=True)
"""


def _fixture(monkeypatch, folder, mode="normal"):
    def start(_sensors):
        return subprocess.Popen(
            [sys.executable, "-I", "-S", "-u", "-c", _PANEL, str(folder), mode],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    monkeypatch.setattr(fc, "_launch", start)
    return fc.BystanderControl()


def _wait(predicate):
    until = time.monotonic() + 3
    while not predicate():
        if time.monotonic() > until:
            pytest.fail("Timed out waiting for the test panel.")
        time.sleep(0.01)


def test_visible_phase_ack_and_normal_cleanup(tmp_path, monkeypatch):
    with _fixture(monkeypatch, tmp_path) as ctl:
        handle = ctl._process
        ctl.set_phase("capturing")
        ctl.set_phase("review")
        assert ctl.commit(lambda: 42) == 42
        with pytest.raises(ValueError):
            ctl.set_phase("something private")
    assert ctl.vetoed() and handle.returncode == 0 and not ctl._reader.is_alive()
    assert (tmp_path / "terminal").read_text() == "complete"


def test_stop_while_reconnecting_prevents_restart_and_save(tmp_path, monkeypatch):
    with _fixture(monkeypatch, tmp_path) as ctl:
        ctl.set_phase("capturing")
        ctl.set_phase("reconnecting")
        (tmp_path / "click").touch()
        _wait((tmp_path / "ack").exists)
        with pytest.raises(fc.FieldVeto):
            ctl.set_phase("capturing")
        with pytest.raises(fc.FieldVeto):
            ctl.commit(lambda: pytest.fail("Save admitted after reconnection veto."))


def test_veto_linearizes_against_in_progress_save_while_console_blocked(tmp_path, monkeypatch):
    admitted = threading.Event()
    release = threading.Event()
    changes = []

    def save():
        admitted.set()
        assert release.wait(3)
        changes.append("already admitted")

    with _fixture(monkeypatch, tmp_path) as ctl:
        worker = threading.Thread(target=ctl.commit, args=(save,))
        worker.start()
        assert admitted.wait(2)
        try:
            (tmp_path / "click").touch()
            _wait(ctl.vetoed)
            assert not (tmp_path / "ack").exists()
        finally:
            release.set()
            worker.join(3)
        assert not worker.is_alive()
        _wait((tmp_path / "ack").exists)
        with pytest.raises(fc.FieldVeto):
            ctl.commit(lambda: changes.append("should be blocked"))
        assert changes == ["already admitted"]
    assert (tmp_path / "terminal").read_text() == "close"


def test_panel_unavailable_and_unexpected_process_death(tmp_path, monkeypatch):
    with pytest.raises(fc.FieldVeto):
        with _fixture(monkeypatch, tmp_path, "unavailable"):
            pytest.fail("Capture admitted without a visible panel.")
    with _fixture(monkeypatch, tmp_path) as ctl:
        ctl._process.kill()
        ctl._process.wait(timeout=2)
        with pytest.raises(fc.FieldVeto):
            ctl.check()
        with pytest.raises(fc.FieldVeto):
            ctl.commit(lambda: pytest.fail("Save admitted after panel death."))


def test_stale_heartbeat_and_missing_phase_ack_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(fc, "_HEARTBEAT_TIMEOUT", 0.22)
    with _fixture(monkeypatch, tmp_path, "silent") as ctl:
        _wait(ctl.vetoed)
    with _fixture(monkeypatch, tmp_path, "no_display") as ctl:
        with pytest.raises(fc.FieldVeto):
            ctl.set_phase("capturing")
        assert ctl.vetoed()


def test_unresponsive_child_is_reaped_on_close(tmp_path, monkeypatch):
    with _fixture(monkeypatch, tmp_path, "stubborn") as ctl:
        handle = ctl._process
    assert handle.returncode is not None and handle.returncode != 0
    assert not ctl._reader.is_alive()


def test_child_receives_only_declared_modality_and_runtime_settings(monkeypatch):
    calls = []
    monkeypatch.setenv("EXAMPLE_PRIVATE_VAULT_PASSWORD", "synthetic-secret")
    monkeypatch.setattr(fc.subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)))
    for mode in ("image", "audio", "paired"):
        ctl = fc.BystanderControl(mode=mode)
        fc._launch(ctl._mode)
        cmd, kw = calls.pop()
        assert cmd[-2:] == ["--panel", mode]
        assert "synthetic-secret" not in repr((cmd, kw))
        assert kw["close_fds"] and "-I" in cmd and "-S" in cmd
    with pytest.raises(ValueError):
        fc.BystanderControl("an arbitrary private description")
