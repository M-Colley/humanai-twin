import json

import numpy as np
import pytest
from PIL import Image

from aitwin.visual_memory import (
    VECTOR_SIZE,
    describe_visual,
    encode_visual,
    render_visual,
    synthesize,
    visual_vector,
)


def textile(transposed=False):
    _, x = np.indices((128, 128))
    palette = np.uint8([(51, 119, 153), (204, 102, 51)])
    pixels = palette[(x // 8) % 2]
    return Image.fromarray(pixels.transpose(1, 0, 2) if transposed else pixels)


def record(uid, image, **extra):
    return {
        "id": uid,
        "features": {"visual_memory": encode_visual(image)},
        "uses": ["create"],
        **extra,
    }


def edge_fraction(image):
    pixels = np.asarray(image, dtype=float)
    x = np.abs(np.diff(pixels, axis=1)).mean()
    y = np.abs(np.diff(pixels, axis=0)).mean()
    return x / (x + y)


def test_accessible_summary_distinguishes_direction_at_identical_colors():
    a, b = (describe_visual(encode_visual(textile(turn))) for turn in (False, True))
    assert a == "Vertical bands. Main colors are blue and brown."
    assert b == "Horizontal bands. Main colors are blue and brown."
    assert describe_visual(encode_visual(Image.new("RGB", (4, 4), "black"))) == (
        "Solid color. Main color is black."
    )


def test_orientation_transfers_at_fixed_colors_without_copying():
    a, b = textile(), textile(True)
    ra, rb = record("same", a), record("same", b)
    desc, desc_b = (r["features"]["visual_memory"] for r in (ra, rb))
    assert desc["colors"] == desc_b["colors"]
    assert len(json.dumps(desc)) < 600
    vector = visual_vector(desc)
    assert len(vector) == VECTOR_SIZE == 122 and np.linalg.norm(vector) == pytest.approx(1.0)
    assert vector @ visual_vector(desc_b) < 0.65
    for seed in range(8):
        va, _ = render_visual([ra], ["same"], size=128, seed=seed)
        vb, _ = render_visual([rb], ["same"], size=128, seed=seed)
        assert edge_fraction(va) > 0.78
        assert edge_fraction(vb) < 0.22
        assert a.tobytes() != va.tobytes() and b.tobytes() != vb.tobytes()
        assert sorted(va.getcolors()) == sorted(vb.getcolors()) == sorted(a.getcolors())
    variant, _ = render_visual([ra], ["same"], size=128, seed=8)
    assert variant.tobytes() != va.tobytes()
    renamed, _ = render_visual([{**ra, "id": "unrelated-id"}], ["unrelated-id"], size=128, seed=8)
    assert renamed.tobytes() == variant.tobytes()


def test_spatial_trend_retains_broad_color_placement():
    rows, _ = np.indices((128, 128))
    source = Image.fromarray(
        np.where(rows[:, :, None] < 64, [0, 34, 51], [255, 221, 153]).astype(np.uint8)
    )
    other = source.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    for fixture, sign in ((source, 1), (other, -1)):
        out, trace = render_visual([record("a", fixture)], ["a"], size=128)
        avg = np.asarray(out, dtype=float).mean(axis=(1, 2))
        assert sign * (avg[64:].mean() - avg[:64].mean()) > 80
        assert sign * trace["statistics"]["trend"][1] > 0.8


def test_equal_weight_fitting_and_current_purpose_recheck(tmp_path):
    ra, rb = record("a", textile()), record("b", textile(True))
    mix, report = render_visual([ra, rb], ["a", "b"], weights={"a": 3, "b": 1})
    assert report["weights"] == {"a": 0.75, "b": 0.25}
    assert report["statistics"]["orientation_mass"][0] == 0.75
    assert report["statistics"]["orientation_mass"][4] == 0.25
    permitted, original_trace = render_visual([ra], ["a"])
    assert mix.tobytes() != permitted.tobytes()
    for restricted in (
        [],
        [{**rb, "uses": ["recall"]}],
        [{**rb, "reaction": "negative"}],
        [{**rb, "uses": "create"}],
        [{**rb, "features": {}}],
    ):
        out, trace = render_visual([ra, *restricted], ["a", "b"], weights={"a": 3, "b": 1})
        assert out.tobytes() == permitted.tobytes() and trace == original_trace
    path = tmp_path / "image.png"
    result = synthesize([ra], ["a"], path)
    with Image.open(path) as image:
        assert image.info == {"Description": "Generated scene from HumanAI Twin"}
        assert image.tobytes() == permitted.tobytes()
    assert result == original_trace
    with pytest.raises(FileExistsError):
        synthesize([ra], ["a"], path)


def test_invalid_or_ungranted_input_fails_closed():
    r = record("a", Image.new("RGB", (1, 1), (17, 17, 17)))
    assert len(render_visual([r], ["a"])[0].getcolors()) == 1
    with pytest.raises(ValueError, match="No eligible"):
        render_visual([r], ["a"], weights={})
    for weight in (-1, np.nan, np.inf, True, "high"):
        with pytest.raises(ValueError, match="weights"):
            render_visual([r], ["a"], weights={"a": weight})
    with pytest.raises(ValueError, match="unique"):
        render_visual([r], ["a", "a"])
    with pytest.raises(ValueError, match="Duplicate"):
        render_visual([r, r], ["a"])
    damaged = {**r["features"]["visual_memory"], "spectrum": [-5] * 56}
    with pytest.raises(ValueError, match="frequency"):
        visual_vector(damaged)
    private = {**r, "uses": [], "features": {"visual_memory": damaged}}
    with pytest.raises(ValueError, match="No eligible"):
        render_visual([private], ["a"])
