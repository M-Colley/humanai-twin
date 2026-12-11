"""Export a generated PNG with a disclosure and without private prompt metadata."""

import io
import os
from contextlib import ExitStack
from pathlib import Path

from PIL.PngImagePlugin import PngInfo


def generated_png_bytes(image):
    """Encode RGB pixels with the generated-scene disclosure and no source metadata."""
    clean = image.convert("RGB")
    clean.info.clear()
    info = PngInfo()
    info.add_text("Description", "Generated scene from HumanAI Twin")
    with io.BytesIO() as buffer:
        clean.save(buffer, format="PNG", pnginfo=info)
        return buffer.getvalue()


def _remove_created(path, identity):
    try:
        if os.path.samestat(path.stat(), identity):
            path.unlink()
    except FileNotFoundError:
        pass


def write_new_files(files):
    """Create new files exclusively and roll back this attempt if a write or close fails."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    with ExitStack() as rollback:
        for path, payload in files:
            destination = Path(path)
            fd = os.open(destination, flags, 0o600)
            with os.fdopen(fd, "wb") as output:
                rollback.callback(_remove_created, destination, os.fstat(output.fileno()))
                output.write(payload)
        rollback.pop_all()


def write_new(path, payload):
    """Create a private output file exclusively."""
    write_new_files(((path, payload),))
    return Path(path)


def save_generated_png(image, path):
    """Encode before reserving a new destination, and clean up failed writes."""
    return write_new(path, generated_png_bytes(image))
