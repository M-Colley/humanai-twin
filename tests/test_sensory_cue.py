import wave

import numpy as np
import pytest
from PIL import Image

from aitwin.model import PersonalModel
from aitwin.sensory_cue import SensoryCue
from aitwin.visual_memory import encode_visual


def _image(color):
    with Image.new("RGB", (24, 24), color) as image:
        return encode_visual(image)


def _sound(*bands):
    return {"version": 1, "bands": list(bands)}


def _record(
    uid, *, description="Owner memory", image=None, audio=None, uses=("recall",), **extras
):
    features = {}
    if image is not None:
        features["visual_memory"] = image
    if audio is not None:
        features["audio_memory"] = audio
    return {"id": uid, "description": description, "uses": uses, "features": features, **extras}


def _wav(path, frequency, seconds=0.2):
    rate = 8000
    times = np.arange(round(rate * seconds)) / rate
    samples = (5000 * np.sin(2 * np.pi * frequency * times)).astype("<i2")
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(samples.tobytes())


def test_sensory_files_reuse_capture_summaries_without_retaining_the_paths(tmp_path):
    image = tmp_path / "private-scene.png"
    audio = tmp_path / "private-recording.wav"
    with Image.new("RGB", (24, 24), "green") as pixels:
        pixels.save(image)
    _wav(audio, 125)
    cue = SensoryCue.from_files(image=image, audio=audio)
    assert cue.modalities == ("image", "audio")
    assert cue.image == _image("green")
    assert cue.audio == _sound(20, 0, 0, 0, 0, 0)
    assert "private" not in repr(cue)
    image.unlink()
    audio.unlink()
    assert cue.similarities(_record("both", image=cue.image, audio=cue.audio)) == {
        "image": 1.0,
        "audio": 1.0,
    }


def test_unusable_files_fail_without_exposing_filenames(tmp_path):
    silent = tmp_path / "private-silence.wav"
    brief = tmp_path / "private-brief.wav"
    _wav(silent, 0)
    _wav(brief, 125, 0.05)
    for path in (silent, brief):
        with pytest.raises(ValueError, match="measurable band energy") as exc:
            SensoryCue.from_files(audio=path)
        assert path.name not in str(exc.value)
    malformed = tmp_path / "private-malformed.wav"
    malformed.write_bytes(b"bad")
    with pytest.raises(ValueError, match="mono PCM16") as exc:
        SensoryCue.from_files(audio=malformed)
    assert malformed.name not in str(exc.value)
    with pytest.raises(ValueError, match="readable image"):
        SensoryCue.from_files(image=tmp_path / "nonexistent.png")


def test_every_supplied_cue_must_match_a_currently_permitted_record():
    green, red = _image("green"), _image("red")
    low, high = _sound(20, 0, 0, 0, 0, 0), _sound(0, 0, 0, 0, 0, 20)
    cue = SensoryCue(image=green, audio=low)
    model = PersonalModel(
        [
            _record("both", image=green, audio=low, description="Something beside the forest"),
            _record("image", image=green),
            _record("audio", audio=low),
            _record("wrong-image", image=red, audio=low, description="Something in the forest"),
            _record("wrong-audio", image=green, audio=high),
            _record("both-no-word", image=green, audio=low),
            _record("withheld", image=green, audio=low, uses=[]),
            _record("creation-only", image=green, audio=low, uses=["create"]),
            _record("empty-features") | {"features": None},
            _record("invalid-audio", image=green, audio={"version": 2, "bands": low["bands"]}),
        ]
    )
    results = model.recall(cue=cue)
    assert [hit["id"] for hit in results] == ["both", "both-no-word"]
    assert all(hit["cue_similarity"] == {"image": 1.0, "audio": 1.0} for hit in results)
    assert all("features" not in hit and "visual_memory" not in hit for hit in results)
    assert [hit["id"] for hit in model.recall("forest", cue=cue)] == ["both"]
    assert model.recall("water", cue=cue) == []
    assert model.candidates("", "recall", allowed_ids={"wrong-audio"}, cue=cue) == []
    assert [hit["id"] for hit in model.candidates("", "create", cue=cue)] == ["creation-only"]


def test_sensory_scores_order_matching_cues_and_ignore_distant_summaries():
    cue = SensoryCue(audio=_sound(20, 0, 0, 0, 0, 0))
    model = PersonalModel(
        [
            _record("a-near", audio=_sound(18, 2, 0, 0, 0, 0)),
            _record("b-distant", audio=_sound(12, 8, 0, 0, 0, 0)),
            _record("c-exact", audio=_sound(20, 0, 0, 0, 0, 0)),
        ]
    )
    hits = model.recall(cue=cue)
    assert [hit["id"] for hit in hits] == ["c-exact", "a-near"]
    assert hits[0]["score"] == 1.0 and hits[0]["score"] > hits[1]["score"] > 0
    assert hits[1]["cue_similarity"]["audio"] == pytest.approx(np.sqrt(0.9))
    hits[0]["cue_similarity"]["audio"] = 0
    assert model.recall(cue=cue, limit=1)[0]["cue_similarity"] == {"audio": 1}


def test_brief_includes_similarity_without_exporting_cue_or_negative_record_content():
    green, red = _image("green"), _image("red")
    cue = SensoryCue(image=green)
    model = PersonalModel(
        [
            _record("keep", image=green, uses=["create"], description="A river through forest"),
            _record("known-dislike", image=green, uses=["create"], reaction="negative"),
            _record("irrelevant-dislike", image=red, uses=["create"], reaction="negative"),
            _record("recall-only", image=green),
        ]
    )
    brief = model.brief(cue=cue)
    assert brief["cue_modalities"] == ["image"]
    assert brief["evidence_ids"] == ["keep"]
    assert brief["evidence"][0]["cue_similarity"] == {"image": 1}
    assert [item["id"] for item in brief["exclusions"]] == ["known-dislike"]
    assert "spectrum" not in str(brief)


def test_cue_and_model_keep_only_the_original_summaries():
    image = _image("green")
    cue = SensoryCue(image=image | {"filename": "private.png"})
    record = _record("owner", image=image)
    model = PersonalModel([record])
    image["colors"][0][:3] = [15, 0, 0]
    cue.image["colors"][0][:3] = [15, 0, 0]
    assert cue.image == _image("green")
    assert [hit["id"] for hit in model.recall(cue=cue)] == ["owner"]
    with pytest.raises(ValueError, match="image or sound"):
        SensoryCue()
