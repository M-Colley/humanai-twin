"""Export a generated PNG with a disclosure and without private prompt metadata."""

import io
import os
from pathlib import Path

from PIL.PngImagePlugin import PngInfo


def save_generated_png(image, path):
    """Encode before reserving a new destination, and clean up failed writes."""
    destination = Path(path)
    clean = image.convert("RGB")
    clean.info.clear()
    info = PngInfo()
    info.add_text("Description", "Generated scene from HumanAI Twin")
    with io.BytesIO() as buffer:
        clean.save(buffer, format="PNG", pnginfo=info)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        fd = os.open(destination, flags, 0o600)
        identity = os.fstat(fd)
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(buffer.getbuffer())
        except BaseException:
            if destination.exists() and os.path.samestat(destination.stat(), identity):
                destination.unlink()
            raise
    return destination
