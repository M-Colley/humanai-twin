"""Exercise an abruptly killed CLI while its sensor process is inside a blocking read."""

import os
import socket
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from aitwin.vault import Vault

_CAMERA = """
import os
import socket
from pathlib import Path

CAP_PROP_BUFFERSIZE = 1

class VideoCapture:
    def __init__(self, index): pass
    def isOpened(self): return True
    def set(self, *args): pass
    def release(self): pass

    def read(self):
        with socket.create_connection(("127.0.0.1", int(os.environ["TEST_SENSOR_PORT"])), timeout=25) as device:
            device.sendall(os.getpid().to_bytes(8, "big"))
            # A blocking system call releases the GIL, as many native camera reads do.
            device.recv(1)
            Path(__file__).with_name("read-returned").touch()
        return False, None
"""


def test_hard_foreground_exit_terminates_blocked_sensor_worker(tmp_path):
    vault_path = tmp_path / "owner.vault"
    with Vault.create(vault_path, "field test"):
        pass
    (tmp_path / "cv2.py").write_text(_CAMERA, encoding="utf-8")
    source = Path(__file__).resolve().parents[1] / "src"

    with ExitStack() as resources:
        device = resources.enter_context(socket.socket())
        device.bind(("127.0.0.1", 0))
        device.listen(1)
        device.settimeout(20)
        environment = os.environ.copy()
        search = [str(tmp_path), str(source), environment.get("PYTHONPATH", "")]
        environment.update(
            PYTHONPATH=os.pathsep.join(filter(None, search)),
            TEST_SENSOR_PORT=str(device.getsockname()[1]),
        )
        cli = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "aitwin.cli",
                "--password-stdin",
                "--vault",
                str(vault_path),
                "session",
                "--mode",
                "image",
                "--duration-seconds",
                "60",
                "--interval-seconds",
                "30",
            ],
            cwd=tmp_path,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
        )
        try:
            cli.stdin.write(b"field test\nSTART\n")
            cli.stdin.flush()
            peer, _ = device.accept()
            resources.enter_context(peer)
            peer.settimeout(8)
            with peer.makefile("rb") as stream:
                pid_bytes = stream.read(8)
                assert len(pid_bytes) == 8, "Sensor worker exited before the blocking read"
                pid = int.from_bytes(pid_bytes, "big")
                assert pid > 0 and pid != cli.pid
                if os.name == "nt":
                    import ctypes
                    from ctypes import wintypes

                    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
                    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                    kernel.OpenProcess.restype = wintypes.HANDLE
                    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
                    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
                    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
                    assert handle
                    resources.callback(kernel.CloseHandle, handle)

                cli.kill()
                cli.wait(timeout=5)
                try:
                    assert stream.read(1) == b""
                except ConnectionResetError:
                    pass  # An abrupt worker exit can reset the test device connection.
                assert not (tmp_path / "read-returned").exists()
                if os.name == "nt":
                    assert kernel.WaitForSingleObject(handle, 5000) == 0
        finally:
            if cli.poll() is None:
                cli.kill()
                cli.wait(timeout=5)
            cli.stdin.close()

    with Vault.open(vault_path, "field test") as vault:
        assert vault.records() == []
