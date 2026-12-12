"""Match owner-reported reactions to completed field samples on the host clock."""

from math import isfinite
from operator import itemgetter

LIVE_REACTIONS = ("positive", "neutral", "negative")
_MAX_MARKS = 480
_MAX_WINDOW_SECONDS = 3600


def _host_time(value):
    if type(value) not in (float, int):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


class FieldReactions:
    """Hold private, bounded marks until the capture results can resolve them."""

    def __init__(self):
        self._marks = []
        self.unmatched = 0

    def add(self, reaction, host_time_s) -> bool:
        """Accept an explicit reaction if there is room in the pending session."""
        if type(reaction) is not str or reaction not in LIVE_REACTIONS:
            raise ValueError("Choose positive, neutral or negative.")
        if not _host_time(host_time_s):
            raise ValueError("A reaction requires a finite host clock time.")
        if len(self._marks) >= _MAX_MARKS:
            return False
        self._marks.append((host_time_s, reaction))
        return True

    def clear(self):
        """Discard pending reactions and their assignment count."""
        self._marks.clear()
        self.unmatched = 0

    def finish(self, slots):
        """Consume marks, retaining the latest one inside each completed window."""
        marks, self._marks = self._marks, []
        self.unmatched = 0
        if not marks:
            return {}

        windows = []
        for index, slot in enumerate(slots):
            start, end = slot.get("reaction_open_host_s"), slot.get("reaction_close_host_s")
            if _host_time(start) and _host_time(end) and 0 < end - start <= _MAX_WINDOW_SECONDS:
                windows.append((index, start, end, slot.get("status")))

        assigned = {}
        # A stable time order gives the last received mark precedence on equal clock ticks.
        for pressed, reaction in sorted(marks, key=itemgetter(0)):
            matches = [window for window in windows if window[1] <= pressed < window[2]]
            if len(matches) != 1 or matches[0][3] != "completed":
                self.unmatched += 1
                continue
            index, start, _, _ = matches[0]
            assigned[index] = {
                "value": reaction,
                "slot": index,
                "offset_ms": int((pressed - start) * 1000),
            }
        return assigned
