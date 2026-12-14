"""Share the display precondition across owner and study interfaces."""

import gc
import os
import sys

import pytest


@pytest.fixture(scope="session")
def tk_runtime():
    """Skip an absent runtime or headless session. Surface other startup failures."""
    tk = pytest.importorskip("tkinter")
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        pytest.skip("Run under xvfb-run or provide a graphical display.")
    return tk


@pytest.fixture(scope="module")
def display(tk_runtime):
    root = tk_runtime.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()
        gc.collect()
