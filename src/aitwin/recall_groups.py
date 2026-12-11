"""Select ranked recall evidence while retaining distinct nearby observations."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import timedelta
from functools import cached_property, lru_cache

from .audio_memory import DISTINCT_DISTANCE, audio_vector, descriptor_from
from .history import _end, _instant

_WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
_QUANTITIES = re.compile(r"(?:[<>=≤≥≈~+±−-]+\s*)?\d+(?:[.,:/–−-]\d+)*(?:\s*[%‰°])?")
_PROTECTED = frozenset(
    """no not never none neither nor nobody nothing nowhere without cannot hardly barely
    zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen
    fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy
    eighty ninety hundred thousand million billion""".split()
)


def check_repeat_window(seconds):
    if type(seconds) is not int or not 1 <= seconds <= 86400:
        raise ValueError("Choose a repeat window of 1 to 86400 seconds.")
    return seconds


@dataclass
class _Caption:
    words: tuple
    exact_guard: tuple
    fuzzy: bool

    @cached_property
    def shingles(self):
        return set(zip(self.words, self.words[1:], self.words[2:]))

    @cached_property
    def counts(self):
        return Counter(self.words)

    def matches(self, other):
        if self.words == other.words:
            return self.exact_guard == other.exact_guard
        if not (self.fuzzy and other.fuzzy):
            return False
        # A reorder can exchange actors or destinations while retaining almost all trigrams.
        if len(self.words) == len(other.words) and self.counts == other.counts:
            return False
        smaller, larger = sorted((self.shingles, other.shingles), key=len)
        # Repeating one short phrase can give passages of very different lengths the same set.
        shortest, longest = sorted((len(self.words), len(other.words)))
        if len(smaller) < 5 or shortest * 5 < longest * 4 or len(smaller) * 5 < len(larger) * 4:
            return False
        shared = len(smaller & larger)
        return 5 * shared >= 4 * (len(smaller) + len(larger) - shared)


def _caption(description):
    text = unicodedata.normalize("NFC", description.casefold()).replace("’", "'")
    words = tuple(_WORDS.findall(text))
    if not words:
        return None
    # Short fragments like "C++" and "C#" need their punctuation to remain distinct.
    if len(words) < 3:
        return _Caption(words, (" ".join(text.split()),), False)
    quantities = tuple("".join(q.split()) for q in _QUANTITIES.findall(text))
    guarded = quantities or any(w in _PROTECTED or w.endswith("n't") for w in words)
    return _Caption(words, quantities, len(words) >= 8 and not guarded)


def _compatible_sound(left, right):
    return left is None or right is None or 1.0 - left @ right < DISTINCT_DISTANCE


class NearbyRepeats:
    """Greedily compare eligible hits to retained representatives on the current snapshot."""

    def __init__(self, records_by_id, seconds):
        self.records = records_by_id
        self.window = timedelta(seconds=check_repeat_window(seconds))
        self.suppressed_count = 0

    def __call__(self, ranked_rows, capacity):
        selected, _ = self.select(ranked_rows, capacity)
        return selected

    def select(self, ranked_rows, capacity):
        """Return unchanged hits and the number of repeats inspected before filling capacity."""
        if type(capacity) is not int or capacity < 0:
            raise ValueError("Choose a nonnegative integer recall capacity.")
        selected = []
        self.suppressed_count = 0
        if not capacity:
            return selected, 0
        captions = lru_cache(maxsize=min(capacity, 64))(_caption)
        retained = {}
        for hit in ranked_rows:
            row = self.records.get(hit["id"])
            if row is None:
                continue
            modality = row.get("modality")
            try:
                start = _instant(row.get("occurred_at"))
            except (TypeError, ValueError):
                start = None
            if modality and start is not None and isinstance(row.get("description"), str):
                end = _end(row, start)
                caption = captions(row["description"])
                if caption is not None:
                    descriptor = descriptor_from(row)
                    sound = audio_vector(descriptor) if descriptor is not None else None
                    previous = retained.setdefault(modality, [])
                    if any(
                        start - right <= self.window
                        and left - end <= self.window
                        and caption.matches(other)
                        and _compatible_sound(sound, other_sound)
                        for left, right, other, other_sound in previous
                    ):
                        self.suppressed_count += 1
                        continue
                    previous.append((start, end, caption, sound))
            selected.append(hit)
            if len(selected) == capacity:
                break
        return selected, self.suppressed_count
