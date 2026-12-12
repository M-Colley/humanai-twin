"""Group chronologically ordered, unsaved sensory drafts into owner-reviewable events."""

from __future__ import annotations

import json
import math
import re
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from . import audio_memory
from .capture import MAX_SECONDS, REACTIONS, USES, capture_timing, field_reaction, observation
from .semantic import MiniLMEncoder
from .visual_memory import GAZE_VISUAL_MEMORY, describe_visual, descriptor_from, visual_vector

# Each threshold has the units of its reported channel.
_THRESHOLDS = {
    "palette_rgb": 0.20,
    "rms_db": 12.0,
    "audio_cosine": audio_memory.DISTINCT_DISTANCE,
    "words": 0.70,
    "visual_cosine": 0.12,
    "text_cosine": 0.60,
}
_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = frozenset("a an and are at by for from i in is it of on the to was with".split())


def _meaningful_lines(description):
    # Sensor status, color codes and clip length already have structured features.
    for line in description.splitlines():
        if line.startswith(("Observed image colors: ", "Audio observation lasting ")):
            continue
        if line == "Speech recognizer returned no words.":
            continue
        if line.strip():
            yield line


@dataclass
class _Sample:
    slot: int
    time: datetime
    draft: dict
    palette: np.ndarray | None
    rms: float | None
    words: set[str]
    lines: tuple[str, ...]
    owner_notes: tuple[str, ...]
    visual: np.ndarray | None
    acoustic: np.ndarray | None
    semantic: np.ndarray | None
    proposed_uses: tuple

    @classmethod
    def read(cls, slot, draft, encoder):
        if not isinstance(draft, dict) or not isinstance(draft.get("features", {}), dict):
            raise ValueError("Expected a sample with a feature dictionary.")
        features = draft.get("features", {})
        if "id" in draft or "episode" in features:
            raise ValueError("Segment unsaved, individual capture drafts.")
        if not draft.get("occurred_at"):
            raise ValueError("Every sample needs a timestamp with a UTC offset.")
        record = observation(
            **{
                k: draft[k]
                for k in (
                    "description",
                    "modality",
                    "occurred_at",
                    "tags",
                    "reaction",
                    "encoder",
                    "uses",
                )
                if k in draft
            }
        )
        if not isinstance(record["encoder"], str) or not 1 <= len(record["encoder"]) <= 512:
            raise ValueError("Supply a short encoder identifier.")
        retained = record["features"]
        if (mark := field_reaction(features, record["reaction"])) is not None:
            if mark["slot"] != slot:
                raise ValueError("A capture reaction mark must identify its own sample.")
            retained["field_reaction"] = mark
        for key in ("rgb_offset_ns", "audio_offset_ns", "audio_last_offset_ns", "audio_channel"):
            if key in features:
                if type(features[key]) is not int or not 0 <= features[key] < 2**63:
                    raise ValueError(f"Expected a nonnegative integer for {key}.")
                retained[key] = features[key]
        if "audio_status" in features:
            if features["audio_status"] not in (
                "complete",
                "uncovered",
                "muted",
                "discontinuous",
            ):
                raise ValueError("Unknown microphone coverage status.")
            retained["audio_status"] = features["audio_status"]
        if "duration_seconds" in features:
            seconds = features["duration_seconds"]
            if type(seconds) not in (int, float) or not 0 <= seconds <= MAX_SECONDS:
                raise ValueError("Expected a bounded clip duration.")
            retained["duration_seconds"] = seconds
        palette = None
        if "palette" in features:
            colors = features["palette"]
            if (
                not isinstance(colors, list)
                or not 1 <= len(colors) <= 4
                or not all(isinstance(c, str) and _COLOR.fullmatch(c) for c in colors)
            ):
                raise ValueError("Expected one to four RGB palette colors.")
            palette = np.array([list(bytes.fromhex(c[1:])) for c in colors], dtype=float) / 255
            retained["palette"] = colors.copy()
        rms = features.get("rms_dbfs")
        if "rms_dbfs" in features and rms is None:
            rms = -96.0  # Quantization floor of the PCM16 capture format.
        if rms is not None and (type(rms) not in (int, float) or not -160 <= rms <= 0):
            raise ValueError("Expected a PCM16 level between -160 and 0 dBFS or silence.")
        if "rms_dbfs" in features:
            retained["rms_dbfs"] = features["rms_dbfs"]
        lines = tuple(_meaningful_lines(record["description"]))
        content = " ".join(
            line.removeprefix("Image classifier candidates: ")
            .removeprefix("Suggested visual description: ")
            .removeprefix("Speech transcript: ")
            for line in lines
        )
        visual = None
        if "visual_memory" in features:
            visual = visual_vector(features["visual_memory"])
            retained["visual_memory"] = {
                key: deepcopy(features["visual_memory"][key])
                for key in ("version", "colors", "spectrum", "trend")
            }
        if GAZE_VISUAL_MEMORY in features:
            gaze = descriptor_from(draft, key=GAZE_VISUAL_MEMORY)
            if gaze is None:
                raise ValueError("Invalid gaze region appearance summary in a sample.")
            retained[GAZE_VISUAL_MEMORY] = deepcopy(gaze)
        acoustic = None
        if "audio_memory" in features:
            descriptor = audio_memory.descriptor_from(draft)
            if descriptor is None:
                raise ValueError("Invalid sound summary in a captured sample.")
            acoustic = audio_memory.audio_vector(descriptor)
            retained["audio_memory"] = deepcopy(descriptor)
        proposed_uses = tuple(record["uses"])
        record["uses"] = []
        return cls(
            slot,
            datetime.fromisoformat(record["occurred_at"]),
            record,
            palette,
            rms,
            set(_WORDS.findall(content.casefold())) - _STOP,
            lines,
            tuple(line for line in lines if line.startswith("Owner note: ")),
            visual,
            acoustic,
            encoder.encode([content])[0] if encoder is not None and content else None,
            proposed_uses,
        )


def _distance(left, right):
    result = {}
    if left.palette is not None and right.palette is not None:
        # Symmetric nearest-color distances ignore palette index permutations.
        distances = np.linalg.norm(left.palette[:, None] - right.palette[None, :], axis=2)
        result["palette_rgb"] = float(
            max(distances.min(0).mean(), distances.min(1).mean()) / math.sqrt(3)
        )
    if left.rms is not None and right.rms is not None:
        result["rms_db"] = abs(left.rms - right.rms)
    if left.acoustic is not None and right.acoustic is not None:
        result["audio_cosine"] = float(np.clip(1 - left.acoustic @ right.acoustic, 0.0, 1.0))
    if left.semantic is not None and right.semantic is not None:
        result["text_cosine"] = float(np.clip(1 - left.semantic @ right.semantic, 0.0, 2.0))
    elif left.words or right.words:
        result["words"] = 1 - len(left.words & right.words) / len(left.words | right.words)
    if left.visual is not None and right.visual is not None:
        result["visual_cosine"] = float(np.clip(1 - np.dot(left.visual, right.visual), 0.0, 2.0))
    return result


class EpisodeSegmenter:
    """Hold at most max_samples encoded observations between emitted drafts."""

    def __init__(self, *, max_gap_seconds=30.0, max_samples=60, semantic_model=None):
        if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise ValueError("The maximum sample gap must be positive and finite.")
        if type(max_samples) is not int or not 1 <= max_samples <= 120:
            raise ValueError("Choose a segment capacity between 1 and 120 samples.")
        self.max_gap_seconds = max_gap_seconds
        self.max_samples = max_samples
        self.encoder = semantic_model
        if semantic_model is not None and not isinstance(semantic_model, MiniLMEncoder):
            self.encoder = MiniLMEncoder(semantic_model)
        self._samples = []
        self._boundary = {"reason": "start"}
        self._next_slot = 0
        self._line_slots = {}
        self._text_size = 0

    def _boundary_before(self, current):
        first, last = self._samples[0], self._samples[-1]
        elapsed = (current.time - last.time).total_seconds()
        if elapsed < 0:
            raise ValueError("Supply drafts in ascending event-time order.")
        if current.slot > last.slot + 1 or elapsed > self.max_gap_seconds:
            return {
                "reason": "sampling_gap",
                "between_starts_seconds": elapsed,
                "missing_slots": current.slot - last.slot - 1,
            }
        if (
            "field_reaction" in last.draft["features"]
            or "field_reaction" in current.draft["features"]
        ):
            return {"reason": "owner_reaction"}
        if current.draft["modality"] != last.draft["modality"]:
            return {"reason": "modality_changed"}
        if current.proposed_uses != last.proposed_uses:
            return {"reason": "proposed_uses_changed"}
        # A deliberate note or a change in the owner's own labels has a boundary of its own.
        if (
            current.draft["modality"] == "note"
            or current.owner_notes != last.owner_notes
            or any(current.draft[k] != last.draft[k] for k in ("tags", "reaction", "encoder"))
        ):
            return {"reason": "annotation_or_encoder_changed"}
        if current.draft["features"].keys() != last.draft["features"].keys():
            return {"reason": "channels_changed"}
        if any(
            current.draft["features"].get(k) != last.draft["features"].get(k)
            for k in ("audio_status", "audio_channel")
        ):
            return {"reason": "channels_changed"}
        adjacent, anchored = _distance(last, current), _distance(first, current)
        changes = {
            k: max(adjacent.get(k, 0), anchored.get(k, 0))
            for k in adjacent.keys() | anchored.keys()
        }
        if not changes:
            return {"reason": "insufficient_evidence"}
        crossed = {k: round(v, 5) for k, v in changes.items() if v >= _THRESHOLDS[k]}
        if crossed:
            return {"reason": "observed_change", "distances": crossed}
        added = sum(len(line) + 1 for line in set(current.lines) - self._line_slots.keys())
        if len(self._samples) >= self.max_samples or self._text_size + added > 32001:
            return {"reason": "capacity"}
        return None

    def push(self, draft, *, slot=None, owner_boundary=False):
        """Return a completed event when the incoming sample starts another one."""
        if slot is None:
            slot = self._next_slot
        if type(slot) is not int or slot < self._next_slot:
            raise ValueError("Sample slots must be increasing nonnegative integers.")
        sample = _Sample.read(slot, draft, self.encoder)
        boundary = self._boundary_before(sample) if self._samples else None
        if not self._samples and slot > 0:
            boundary = {"reason": "sampling_gap", "missing_slots": slot}
        if owner_boundary and not (boundary and boundary["reason"] == "sampling_gap"):
            boundary = {"reason": "owner_boundary"}
        completed = self._emit() if boundary and self._samples else None
        if boundary:
            self._boundary = boundary
        self._samples.append(sample)
        for line in sample.lines:
            if line not in self._line_slots:
                self._line_slots[line] = slot
                self._text_size += len(line) + 1
        self._next_slot = slot + 1
        return completed

    def _emit(self):
        first, last = self._samples[0], self._samples[-1]
        representative = self._samples[(len(self._samples) - 1) // 2]
        result = representative.draft
        spread = {}
        for sample in self._samples:
            for channel, distance in _distance(representative, sample).items():
                spread[channel] = max(spread.get(channel, 0), round(distance, 5))
        result["features"]["episode"] = {
            "first_slot": first.slot,
            "last_slot": last.slot,
            "sample_count": len(self._samples),
            "last_sample_at": last.time.isoformat(),
            "representative_slot": representative.slot,
            "representative_at": representative.time.isoformat(),
            "representative_modality": result["modality"],
            "representative_encoder": result["encoder"],
            "description_line_slots": list(self._line_slots.values()),
            "max_distance_from_representative": spread,
            "boundary": self._boundary,
        }
        if "rgb_offset_ns" in first.draft["features"]:
            result["features"]["episode"].update(
                first_rgb_offset_ns=first.draft["features"]["rgb_offset_ns"],
                last_rgb_offset_ns=last.draft["features"]["rgb_offset_ns"],
            )
        result["modality"] = "episode"
        result["encoder"] = "episode-segment-v1"
        result["occurred_at"] = first.time.isoformat()
        if self._line_slots:
            result["description"] = "\n".join(self._line_slots)
        self._samples.clear()
        self._line_slots.clear()
        self._text_size = 0
        return result

    def finish(self):
        """Flush the remaining draft and reset for another independent session."""
        completed = self._emit() if self._samples else None
        self._next_slot = 0
        self._boundary = {"reason": "start"}
        return completed


def segment_slots(indexed, *, cuts=(), **options):
    """Group (slot index, draft) pairs, honoring boundaries requested by the owner."""
    return [event for event, _ in _groups(indexed, True, cuts, options)]


def segment(drafts, *, cuts=(), max_gap_seconds=30.0, max_samples=60, semantic_model=None):
    """Segment chronological in-memory drafts. All resulting model uses start disabled."""
    return segment_slots(
        enumerate(drafts),
        cuts=cuts,
        max_gap_seconds=max_gap_seconds,
        max_samples=max_samples,
        semantic_model=semantic_model,
    )


def segment_field(drafts, report, **options):
    """Honor missed and failed scheduled slots when collecting review drafts."""
    indices = (i for i, slot in enumerate(report["slots"]) if slot["status"] == "completed")
    return segment_slots(zip(indices, drafts, strict=True), **options)


def _groups(indexed, grouped, cuts, options):
    """Yield an original draft together with its source samples for in-review splitting."""
    requested = set(cuts)
    if requested and not grouped:
        raise ValueError("Explicit cuts require grouped review.")
    if not all(type(i) is int and i >= 0 for i in requested):
        raise ValueError("Each cut must identify a nonnegative integer sample slot.")
    grouper = EpisodeSegmenter(**options) if grouped else None
    sources = {}
    for index, draft in indexed:
        if grouper is None:
            yield draft, {index: draft}
            continue
        ready = grouper.push(draft, slot=index, owner_boundary=index in requested)
        requested.discard(index)
        if ready:
            yield ready, sources
            sources = {}
        sources[index] = draft
    if requested:
        raise ValueError("Each requested cut must refer to a captured sample.")
    if sources:
        yield grouper.finish(), sources


class ReviewStopped(Exception):
    """The session controller withdrew permission to present or persist pending drafts."""


def _allow(action):
    return action()


def remove_audio_memory(features):
    """Copy features without the sound summary or any derived grouping distances."""
    cleaned = deepcopy(features)
    cleaned.pop("audio_memory", None)
    episode = cleaned.get("episode")
    if not isinstance(episode, dict):
        return cleaned
    spread = episode.get("max_distance_from_representative")
    if isinstance(spread, dict):
        spread.pop("audio_cosine", None)
    boundary = episode.get("boundary")
    distances = boundary.get("distances") if isinstance(boundary, dict) else None
    if isinstance(distances, dict):
        distances.pop("audio_cosine", None)
    return cleaned


def remove_gaze_memory(features):
    """Copy features without the wearer-gaze appearance summary."""
    return {key: value for key, value in features.items() if key != GAZE_VISUAL_MEMORY}


def describe_gaze_memory(draft):
    """Give a separately labeled summary of the encoded gaze region."""
    descriptor = descriptor_from(draft, key=GAZE_VISUAL_MEMORY)
    return f"Wearer gaze region appearance. {describe_visual(descriptor)}" if descriptor else ""


def _apply_review_redactions(features, clear_features, clear_audio, clear_gaze):
    if clear_features:
        return capture_timing(features)
    if clear_audio:
        features = remove_audio_memory(features)
    if clear_gaze:
        features = remove_gaze_memory(features)
    return features


def _review_choice(draft, sources, guard, notice, disclose):
    def display(text):
        guard(lambda: disclose(lambda: print(text, flush=True)))

    def ask(prompt):
        # A human can leave the terminal waiting indefinitely. Never hold a gate during input.
        answer = input(prompt)
        guard(lambda: None)
        return answer

    split = " / inspect and split original samples [x]" if len(sources) > 1 else ""
    clear_features = False
    while True:
        display(
            json.dumps(
                {**draft, "features": remove_gaze_memory(draft["features"])},
                ensure_ascii=False,
                indent=2,
            )
        )
        if notice:
            display(notice)
        sound = audio_memory.descriptor_from(draft)
        if sound is not None:
            display(audio_memory.describe_audio(sound))
        remove_sound = (
            " / remove sound summary [b]" if "audio_memory" in draft["features"] else ""
        )
        if gaze_summary := describe_gaze_memory(draft):
            display(gaze_summary)
        remove_gaze = (
            " / remove gaze region [g]" if GAZE_VISUAL_MEMORY in draft["features"] else ""
        )
        choice = (
            ask(
                "Save / edit / clear features / reaction / tags / uses / next / quit "
                f"[s/e/c/r/t/u/N/q]{remove_sound}{remove_gaze}{split}: "
            )
            .strip()
            .casefold()
        )
        if choice in {"s", "", "n", "q"}:
            return choice, clear_features
        if choice == "e":
            text = ask("Replacement description: ").strip()
            if 0 < len(text) <= 32_000:
                draft["description"] = text
                episode = draft["features"].get("episode")
                if episode is not None:
                    episode["description_line_slots"] = []
            else:
                print("Enter 1 to 32000 characters.")
        elif choice == "c":
            draft["features"] = capture_timing(draft["features"])
            clear_features = True
        elif choice == "b" and remove_sound:
            draft["features"] = remove_audio_memory(draft["features"])
        elif choice == "g" and remove_gaze:
            draft["features"] = remove_gaze_memory(draft["features"])
        elif choice == "r":
            reaction = (
                ask("Reaction (positive, neutral, negative, unspecified): ").strip().lower()
            )
            if reaction in REACTIONS:
                if reaction != draft["reaction"]:
                    draft["features"].pop("field_reaction", None)
                draft["reaction"] = reaction
            else:
                print("Choose a listed reaction.")
        elif choice == "t":
            tags = [
                t.strip()
                for t in ask("Comma-separated tags (blank clears): ").split(",")
                if t.strip()
            ]
            if len(tags) <= 64 and all(len(t) <= 100 for t in tags):
                draft["tags"] = list(dict.fromkeys(tags))
            else:
                print("Supply up to 64 tags of at most 100 characters each.")
        elif choice == "u":
            uses = set(
                ask("Allowed uses (recall create, blank clears): ").strip().lower().split()
            )
            if uses <= set(USES):
                draft["uses"] = [p for p in USES if p in uses]
            else:
                print("Choose recall, create, both or a blank line.")
        elif choice == "x" and split:
            for index, sample in sources.items():
                original = sample
                if GAZE_VISUAL_MEMORY in sample.get("features", {}):
                    original = {**sample, "features": remove_gaze_memory(sample["features"])}
                display(json.dumps({"slot": index, "original": original}, ensure_ascii=False))
            cut = ask(
                "First slot of new episode (rebuilds from originals, blank cancels): "
            ).strip()
            if cut.isascii() and cut.isdigit() and len(cut) <= 12:
                index = int(cut)
                if index in sources and index != next(iter(sources)):
                    return index, clear_features
            print("Split cancelled.")


@dataclass(frozen=True)
class ReviewSplit:
    """Persistence requested separate owner approval for these source boundaries."""

    cuts: tuple[int, ...]
    message: str


@dataclass(frozen=True)
class ReviewSkipped:
    """Explain why the source could not be saved and continue review."""

    message: str


def review(
    drafts,
    vault,
    *,
    slots=None,
    grouped=True,
    default_uses=(),
    max_gap_seconds=30.0,
    semantic_model=None,
    max_samples=60,
    cuts=(),
    save=None,
    guard=None,
    prepare=None,
    disclose=None,
    indexed=False,
):
    """Review samples with an optional preview preparation hook and disclosure guard."""
    if isinstance(default_uses, str):
        raise ValueError("Choose only recall or create permissions.")
    default_uses = frozenset(default_uses)
    if not default_uses <= set(USES):
        raise ValueError("Choose only recall or create permissions.")
    if grouped and semantic_model is not None and not isinstance(semantic_model, MiniLMEncoder):
        # The parent group and each owner split share the same local inference session.
        semantic_model = MiniLMEncoder(semantic_model)
    options = {
        "max_gap_seconds": max_gap_seconds,
        "max_samples": max_samples,
        "semantic_model": semantic_model,
    }
    if indexed:
        if slots is not None:
            raise ValueError("Indexed drafts already specify their source slots.")
        samples = drafts
    else:
        samples = enumerate(drafts) if slots is None else zip(slots, drafts, strict=True)
    result = {"reviewed": 0, "episode_count": 0, "saved_ids": [], "slot_ids": {}, "quit": False}

    def checked_samples():
        for sample in samples:
            guard(lambda: None)
            yield sample

    groups = _groups(checked_samples() if guard is not None else samples, grouped, cuts, options)
    persist = save if save is not None else lambda draft, _original: vault.add(draft)
    try:
        _review_groups(
            groups,
            result,
            default_uses,
            options,
            persist,
            guard or _allow,
            prepare,
            disclose or _allow,
        )
    except ReviewStopped:
        result["quit"] = True
    return result


def _review_groups(groups, result, default_uses, options, save, guard, prepare, disclose):
    for original, samples in groups:
        queue = deque([(original, samples, default_uses, False, False, False)])
        result["episode_count"] += 1
        while queue:
            source, samples, grants, clear_features, clear_audio, clear_gaze = queue.popleft()
            draft = deepcopy(source)
            draft["uses"] = [u for u in USES if u in grants]
            notice = prepare(draft, source) if prepare is not None else None
            draft["features"] = _apply_review_redactions(
                draft["features"], clear_features, clear_audio, clear_gaze
            )
            result["reviewed"] += 1
            try:
                choice, cleared_here = _review_choice(draft, samples, guard, notice, disclose)
            except (EOFError, KeyboardInterrupt):
                choice = "q"
            if choice == "q":
                result["quit"] = True
                return
            cuts = (choice,) if type(choice) is int else ()
            if choice == "s":
                saved = guard(lambda: save(draft, source))
                if isinstance(saved, ReviewSkipped):
                    print(saved.message)
                    continue
                if isinstance(saved, ReviewSplit):
                    cuts = saved.cuts
                    if not cuts or any(
                        i not in samples or i == next(iter(samples)) for i in cuts
                    ):
                        raise ValueError(
                            "The proposed split must fall inside the reviewed samples."
                        )
                    print(saved.message)
                    print(
                        "Each piece will open with its original description for separate review."
                    )
                else:
                    result["saved_ids"].append(saved)
                    result["slot_ids"].update(dict.fromkeys(samples, saved))
            if cuts:
                pieces = list(_groups(samples.items(), True, cuts, options))
                pieces[0][0]["features"]["episode"]["boundary"] = source["features"]["episode"][
                    "boundary"
                ]
                clear_audio = clear_audio or (
                    "audio_memory" in source["features"]
                    and "audio_memory" not in draft["features"]
                )
                clear_gaze = clear_gaze or (
                    GAZE_VISUAL_MEMORY in source["features"]
                    and GAZE_VISUAL_MEMORY not in draft["features"]
                )
                queue.extendleft(
                    (
                        part,
                        evidence,
                        tuple(draft["uses"]),
                        clear_features or cleared_here,
                        clear_audio,
                        clear_gaze,
                    )
                    for part, evidence in reversed(pieces)
                )
                result["episode_count"] += len(pieces) - 1
