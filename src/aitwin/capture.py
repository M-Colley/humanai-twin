"""Convert bounded inputs into editable drafts. Device media stays in memory."""

import io
import json
import math
import wave
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .field_reactions import LIVE_REACTIONS

REACTIONS = ("unspecified", *LIVE_REACTIONS)
USES = ("recall", "create")
MAX_PIXELS = 32_000_000
MAX_SECONDS = 120


def capture_timing(features):
    """Retain the Aria capture span and clock uncertainty when clearing descriptors."""
    return {
        name: features[name]
        for name in ("aria_coverage_us", "aria_wall_time_basis", "aria_wall_time_uncertainty_us")
        if name in features
    }


def field_reaction(features, reaction):
    """Return capture reaction timing while the draft carries the same owner rating."""
    if "field_reaction" not in features:
        return None
    mark = features["field_reaction"]
    if (
        not isinstance(mark, dict)
        or mark.keys() != {"value", "slot", "offset_ms"}
        or mark["value"] not in LIVE_REACTIONS
        or type(mark["slot"]) is not int
        or not 0 <= mark["slot"] < 120
        or type(mark["offset_ms"]) is not int
        or not 0 <= mark["offset_ms"] <= 3_600_000
    ):
        raise ValueError("Invalid capture reaction mark.")
    return dict(mark) if mark["value"] == reaction else None


def observation(
    description,
    *,
    modality="note",
    occurred_at=None,
    reaction="unspecified",
    tags=(),
    uses=(),
    features=None,
    encoder="owner",
):
    """Construct a versioned observation. All persisted content is inspectable."""
    if modality not in {"note", "image", "audio", "episode"}:
        raise ValueError("Choose note, image, audio or episode.")
    if not isinstance(description, str) or not 0 < len(description.strip()) <= 32_000:
        raise ValueError("Enter a description between 1 and 32000 characters.")
    if reaction not in REACTIONS:
        raise ValueError("Unknown reaction.")
    if isinstance(uses, str) or set(uses) - set(USES):
        raise ValueError("Unknown permission.")
    if (
        isinstance(tags, str)
        or len(tags) > 64
        or any(not isinstance(t, str) or not t.strip() or len(t) > 100 for t in tags)
    ):
        raise ValueError("Supply up to 64 nonempty tags of at most 100 characters each.")
    stamp = datetime.fromisoformat(occurred_at) if occurred_at else datetime.now(UTC)
    if stamp.utcoffset() is None:
        raise ValueError("Include the time zone offset.")
    features = dict(features or {})
    if "field_reaction" in features:
        mark = field_reaction(features, reaction)
        if mark is None:
            del features["field_reaction"]
        else:
            features["field_reaction"] = mark
    return {
        "schema_version": 1,
        "occurred_at": stamp.astimezone(UTC).isoformat(),
        "modality": modality,
        "description": description.strip(),
        "reaction": reaction,
        "tags": list(dict.fromkeys(t.strip() for t in tags)),
        "uses": [use for use in USES if use in uses],
        "features": features,
        "encoder": encoder,
    }


@lru_cache(maxsize=1)
def _classifier(folder):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ValueError("Install the sense extra to use local image classification.") from exc
    folder = Path(folder)
    classes = (folder / "synset.txt").read_text(encoding="utf-8").splitlines()
    if len(classes) != 1000:
        raise ValueError("SqueezeNet needs the 1000 ImageNet synset labels in class order.")
    ort.disable_telemetry_events()
    session = ort.InferenceSession(
        str(folder / "squeezenet1.1-7.onnx"), providers=["CPUExecutionProvider"]
    )
    return session, classes


def _visual_labels(image, folder):
    session, classes = _classifier(Path(folder).resolve())
    cropped = ImageOps.fit(image, (224, 224), method=Image.Resampling.BILINEAR)
    pixels = np.asarray(cropped, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    batch = ((pixels - mean) / std).transpose(2, 0, 1)[None, ...]
    scores = session.run(None, {session.get_inputs()[0].name: batch})[0].reshape(-1)
    if scores.size != len(classes) or not np.isfinite(scores).all():
        raise ValueError("Unexpected classifier output.")
    return [classes[idx].split(" ", 1)[1].split(",")[0] for idx in np.argsort(-scores)[:3]]


def encode_image(source, vision_model=None, *, visual_memory=False):
    """Encode a path or binary stream without retaining pixels, EXIF or the filename."""
    with Image.open(source) as opened:
        if opened.width * opened.height > MAX_PIXELS:
            raise ValueError("Choose an image of at most 32 megapixels.")
        image = ImageOps.exif_transpose(opened).convert("RGB")
    thumb = image.copy()
    thumb.thumbnail((128, 128))
    indexed = thumb.quantize(colors=4)
    palette = indexed.getpalette()
    colors = [
        "#" + bytes(palette[index * 3 : index * 3 + 3]).hex()
        for _, index in sorted(indexed.getcolors(), reverse=True)
    ]
    features = {"palette": colors}
    if vision_model and (Path(vision_model) / "model.safetensors").is_file():
        from .caption import caption

        text = "Suggested visual description: " + caption(image, vision_model)
        encoder = "smolvlm-256m-instruct+palette-v1"
    elif vision_model:
        labels = _visual_labels(image, vision_model)
        text = "Image classifier candidates: " + ", ".join(labels) + "."
        encoder = "squeezenet1.1-7+palette-v1"
    else:
        text = "Observed image colors: " + ", ".join(colors) + "."
        encoder = "palette-v1"
    if visual_memory:
        from .visual_memory import encode_visual

        features["visual_memory"] = encode_visual(image)
        encoder += "+visual-memory-v1"
    return observation(text, modality="image", features=features, encoder=encoder)


@lru_cache(maxsize=1)
def _speech(folder):
    try:
        from vosk import KaldiRecognizer, Model, SetLogLevel
    except ImportError as exc:
        raise ValueError("Install the sense extra to use local transcription.") from exc
    if not folder.is_dir():
        raise ValueError("Choose an unpacked local Vosk model directory.")
    SetLogLevel(-1)
    return KaldiRecognizer, Model(str(folder))


def encode_audio(source, speech_model=None, *, audio_memory=False):
    """Encode a short mono PCM16 WAV with optional local transcript and band summary."""
    if isinstance(source, Path):
        source = str(source)
    with wave.open(source, "rb") as clip:
        frames, rate = clip.getnframes(), clip.getframerate()
        if clip.getnchannels() != 1 or clip.getsampwidth() != 2:
            raise ValueError("Choose a mono, 16-bit PCM WAV file.")
        if not 8000 <= rate <= 48000 or not 0 < frames <= MAX_SECONDS * rate:
            raise ValueError("Choose a nonempty WAV at 8 to 48 kHz, up to 120 seconds.")
        pcm = clip.readframes(frames)
    if len(pcm) != frames * 2:
        raise ValueError("The WAV file ends before its declared duration.")
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    rms = float(np.sqrt(np.mean(np.square(samples))))
    features = {
        "duration_seconds": round(frames / rate, 3),
        "rms_dbfs": round(20 * math.log10(rms), 1) if rms else None,
    }
    text = f"Audio observation lasting {frames / rate:.1f} seconds."
    encoder = "pcm-summary-v1"
    if speech_model:
        from scipy.signal import resample_poly

        folder = Path(speech_model).resolve()
        recognizer_type, model = _speech(folder)
        recognizer = recognizer_type(model, 16_000)
        if rate != 16_000:
            gcd = math.gcd(rate, 16_000)
            scaled = resample_poly(samples, 16_000 // gcd, rate // gcd) * 32768
            pcm = np.clip(np.rint(scaled), -32768, 32767).astype("<i2").tobytes()
        parts = []
        for offset in range(0, len(pcm), 8000):
            if recognizer.AcceptWaveform(pcm[offset : offset + 8000]):
                parts.append(json.loads(recognizer.Result())["text"])
        parts.append(json.loads(recognizer.FinalResult())["text"])
        words = " ".join(part for part in parts if part)
        text = "Speech transcript: " + words if words else "Speech recognizer returned no words."
        encoder = "vosk:" + folder.name
    if audio_memory:
        from .audio_memory import encode_audio_memory

        descriptor = encode_audio_memory(samples, rate)
        if descriptor is not None:
            features["audio_memory"] = descriptor
            encoder += "+audio-memory-v1"
    return observation(text, modality="audio", features=features, encoder=encoder)


def encode_episode(
    image_source,
    audio_source,
    *,
    vision_model=None,
    speech_model=None,
    visual_memory=False,
    audio_memory=False,
):
    """Combine an owner-paired frame and clip from one event into a single review draft."""
    visual = encode_image(image_source, vision_model, visual_memory=visual_memory)
    audio = encode_audio(audio_source, speech_model, audio_memory=audio_memory)
    return observation(
        visual["description"] + "\n" + audio["description"],
        modality="episode",
        features={**visual["features"], **audio["features"]},
        encoder=f"{visual['encoder']} + {audio['encoder']}",
    )


def camera_frame(index=0):
    """Read one frame and release the selected camera before further processing."""
    try:
        import cv2
    except ImportError as exc:
        raise ValueError("Install the devices extra to capture a camera frame.") from exc
    if not isinstance(index, int) or index < 0:
        raise ValueError("Select a local camera by numeric index.")
    camera = cv2.VideoCapture(index)
    try:
        ok, frame = camera.read()
        if not ok:
            raise ValueError("The selected camera returned no frame.")
        with io.BytesIO() as stream:
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).save(stream, format="PNG")
            return stream.getvalue()
    finally:
        camera.release()


def microphone_clip(seconds=5):
    """Acquire one bounded microphone clip, returning a WAV in memory."""
    if type(seconds) is not int or not 1 <= seconds <= 30:
        raise ValueError("Choose a duration of 1 to 30 whole seconds.")
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise ValueError(
            "Install the devices extra and PortAudio for microphone capture."
        ) from exc
    native_rate = round(sd.query_devices(kind="input")["default_samplerate"])
    rate = native_rate if 8000 <= native_rate <= 48000 else 16_000
    with sd.RawInputStream(channels=1, samplerate=rate, dtype="int16") as stream:
        data, overflowed = stream.read(rate * seconds)
    if overflowed:
        raise ValueError("Microphone samples were lost. Try a shorter recording.")
    with io.BytesIO() as buffer:
        with wave.open(buffer, "wb") as clip:
            clip.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            clip.writeframes(
                np.frombuffer(data, dtype=np.int16).astype("<i2", copy=False).tobytes()
            )
        return buffer.getvalue()
