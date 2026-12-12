"""Tk controls for private media cues shared by the desktop views."""

import tkinter as tk
from tkinter import filedialog, ttk

from .sensory_cue import SensoryCue

_TITLES = {"image": "image", "audio": "sound"}
_FILE_TYPES = {
    "image": ("Image files", ("*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp", "*.tif", "*.tiff")),
    "audio": ("WAV files", "*.wav"),
}
_LABELS = {
    (): "Media cue ▾",
    ("image",): "Image cue ▾",
    ("audio",): "Sound cue ▾",
    ("image", "audio"): "Image and sound cues ▾",
}


class MediaCuePicker(ttk.Menubutton):
    """Hold only the current descriptors. File names stay inside the selection callback."""

    def __init__(self, parent, on_change):
        from .desktop import _action

        super().__init__(parent)
        self._cue = None
        self._selection = None
        self._on_change = on_change
        self._menu = tk.Menu(self, tearoff=False)
        self.configure(menu=self._menu)
        self._clear_items = {}
        for channel, title in _TITLES.items():
            self._menu.add_command(
                label=f"Choose {title}…",
                command=_action(self, lambda name=channel: self.choose(name)),
            )
        self._menu.add_separator()
        for channel, title in _TITLES.items():
            self._menu.add_command(
                label=f"Clear {title}",
                command=_action(self, lambda name=channel: self._remove(name)),
            )
            self._clear_items[channel] = self._menu.index("end")
        self._menu.add_command(label="Clear media cue", command=_action(self, self.clear))
        self.bind("<Destroy>", self._destroyed, add="+")
        self._update_menu()

    @property
    def cue(self):
        return self._cue

    def choose(self, channel):
        from .desktop import _exists

        request = object()
        self._selection = request
        path = filedialog.askopenfilename(
            parent=self,
            title=f"Choose an {_TITLES[channel]} cue"
            if channel == "image"
            else "Choose a sound cue",
            filetypes=(_FILE_TYPES[channel], ("All files", "*")),
        )
        # A native file picker can keep running while the owner locks the workspace.
        if not path or self._selection is not request or not _exists(self):
            return
        selected = SensoryCue.from_files(**{channel: path})
        if self._selection is request and _exists(self):
            self._replace(channel, getattr(selected, channel))

    def clear(self, *, notify=True):
        self._selection = None
        if self._cue is not None:
            self._set(None, notify=notify)

    def _remove(self, channel):
        self._selection = None
        if self._cue is not None and channel in self._cue.modalities:
            self._replace(channel, None)

    def _replace(self, channel, descriptor):
        fields = {name: getattr(self._cue, name, None) for name in _TITLES}
        fields[channel] = descriptor
        cue = (
            SensoryCue(**fields) if any(value is not None for value in fields.values()) else None
        )
        self._set(cue)

    def _set(self, cue, *, notify=True):
        self._cue = cue
        self._update_menu()
        if notify:
            self._on_change()

    def _update_menu(self):
        modalities = self._cue.modalities if self._cue is not None else ()
        self.configure(text=_LABELS[modalities])
        for channel, item in self._clear_items.items():
            self._menu.entryconfigure(
                item, state="normal" if channel in modalities else "disabled"
            )
        self._menu.entryconfigure("end", state="normal" if modalities else "disabled")

    def _destroyed(self, event):
        if event.widget is self:
            self._selection = self._cue = None
