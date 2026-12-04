"""Replay encoded image/WAV inputs and report exact event-boundary and coverage measures."""

import argparse
import io
import json
import wave
from datetime import UTC, datetime, timedelta

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from aitwin.capture import encode_episode, observation
from aitwin.episodes import segment, segment_field


def encode_frame(image, sound, visual_memory=False):
    with io.BytesIO() as pixels, io.BytesIO() as audio:
        image.save(pixels, "PNG")
        with wave.open(audio, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(sound.astype("<i2").tobytes())
        pixels.seek(0)
        audio.seek(0)
        options = {"visual_memory": True} if visual_memory else {}
        return encode_episode(pixels, audio, **options)


def inputs(photo=None, speech=None):
    if photo is None:
        image = Image.new("RGB", (128, 128), "#30582f")
        draw = ImageDraw.Draw(image)
        draw.ellipse((25, 12, 110, 94), fill="#77964e")
        draw.line((0, 105, 128, 30), fill="#67b5de", width=14)
    else:
        with Image.open(photo) as opened:
            image = opened.convert("RGB").resize((128, 128))
    if speech is None:
        audio = np.sin(np.arange(8000) * (2 * np.pi * 261.63 / 16000))
    else:
        with wave.open(str(speech), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError("Supply mono 16 kHz PCM16 speech.")
            if not 8000 <= wav.getnframes() <= 16000 * 120:
                raise ValueError("Supply between 0.5 and 120 seconds of speech.")
            data = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(float)
        chunks = data[: len(data) // 8000 * 8000].reshape(-1, 8000)
        audio = chunks[np.argmax(np.mean(chunks**2, axis=1))]
    peak = np.max(np.abs(audio))
    if peak == 0:
        raise ValueError("The supplied clip needs some audible content.")
    return image, audio / peak


def evaluate(photo=None, speech=None, *, visual_memory=False, semantic_model=None):
    image, audio = inputs(photo, speech)
    blue = Image.blend(image, Image.new("RGB", image.size, "#1b44ef"), 0.9)
    # Each stream contains two visual boundaries and two audio boundaries. Slot 12 is missing.
    labels = {3, 4, 7, 9}
    gap_starts = {13}
    baseline, detected, gaps, compressed = set(), set(), set(), 0
    expected = set()
    observed = 0
    origin = datetime(2026, 1, 1, tzinfo=UTC)
    for trial in range(8):
        generator = np.random.default_rng(trial)
        drafts, slots = [], []
        for i in range(16):
            if i == 12:
                slots.append({"status": "failed"})
                continue
            frame = ImageEnhance.Brightness(blue if i == 3 else image).enhance(
                generator.uniform(0.97, 1.03)
            )
            level = 10000 if 7 <= i < 9 else 1400
            sound = audio * (level * generator.uniform(0.96, 1.04))
            draft = encode_frame(frame, sound, visual_memory)
            draft["occurred_at"] = (origin + timedelta(seconds=i)).isoformat()
            drafts.append(draft)
            slots.append({"status": "completed"})
        found = segment_field(drafts, {"slots": slots})
        details = [r["features"]["episode"] for r in found]
        expected.update((trial, i) for i in labels)
        detected.update(
            (trial, r["first_slot"])
            for r in details
            if r["boundary"]["reason"] == "observed_change"
        )
        gaps.update(
            (trial, r["first_slot"]) for r in details if r["boundary"]["reason"] == "sampling_gap"
        )
        baseline.update((trial, i) for i in range(1, 16) if i not in {12, 13})
        compressed += len(found)
        observed += len(drafts)

    def scores(found):
        tp = len(found & expected)
        return {
            "true_positive": tp,
            "false_positive": len(found - expected),
            "missed": len(expected - found),
            "precision": tp / max(len(found), 1),
            "recall": tp / len(expected),
        }

    # Two layouts share palette and audio. Colors alone cannot distinguish them.
    bars = Image.new("RGB", (128, 128), "#233028")
    painter = ImageDraw.Draw(bars)
    for x in range(0, 128, 16):
        painter.rectangle((x, 0, x + 7, 127), fill="#d8dfbd")
    layouts = []
    for i, frame in enumerate((bars, bars, bars.transpose(Image.Transpose.ROTATE_90))):
        draft = encode_frame(frame, audio * 1400, visual_memory)
        draft["occurred_at"] = (origin + timedelta(seconds=i)).isoformat()
        layouts.append(draft)
    layout_groups = segment(layouts)
    words = [
        "I walked through the quiet woods.",
        "My stroll among silent trees.",
        "The orchestra tuned its violins.",
    ]
    notes = [
        observation(
            "Speech transcript: " + w,
            modality="audio",
            encoder="fixture-transcript",
            occurred_at=(origin + timedelta(seconds=i)).isoformat(),
        )
        for i, w in enumerate(words)
    ]
    speech_boundaries = [
        r["features"]["episode"]["first_slot"]
        for r in segment(notes, semantic_model=semantic_model)
    ][1:]
    expected_gaps = {(t, i) for t in range(8) for i in gap_starts}
    return {
        "media": "supplied photo and speech with imposed transitions"
        if photo and speech
        else "generated or mixed media",
        "trials": 8,
        "accepted_samples": observed,
        "review_drafts": compressed,
        "boundary_scores": scores(detected),
        "every_sample_baseline": scores(baseline),
        "missing_slot_boundaries_correct": len(gaps & expected_gaps),
        "missing_slot_boundaries_expected": len(expected_gaps),
        "spurious_gaps": len(gaps - expected_gaps),
        "visual_memory": visual_memory,
        "same_palette_layout_cut_detected": len(layout_groups) > 1,
        "text_method": "MiniLM" if semantic_model else "word overlap",
        "paraphrase_and_topic_change": {"expected": [2], "detected": speech_boundaries},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", dest="photo", help="optional local photograph")
    parser.add_argument(
        "--audio", dest="speech", help="optional local mono PCM16 16 kHz WAV recording"
    )
    parser.add_argument("--visual-memory", action="store_true")
    parser.add_argument("--semantic-model", help="optional local MiniLM model directory")
    parser.add_argument("--check", action="store_true", help="require expected fixture outcomes")
    options = vars(parser.parse_args())
    check = options.pop("check")
    report = evaluate(**options)
    print(json.dumps(report, indent=2))
    if check and (
        report["boundary_scores"]["precision"] != 1
        or report["boundary_scores"]["recall"] != 1
        or report["review_drafts"] != 48
        or report["missing_slot_boundaries_correct"] != 8
        or report["spurious_gaps"]
        or report["same_palette_layout_cut_detected"] != options["visual_memory"]
        or report["paraphrase_and_topic_change"]["detected"]
        != ([2] if options["semantic_model"] else [1, 2])
    ):
        raise SystemExit("The replay differed from the reference fixtures.")
