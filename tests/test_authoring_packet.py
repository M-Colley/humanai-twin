"""Exercise packaging and strict validation for blinded creativity judging."""

import hashlib
import io
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from aitwin.authoring_packet import match_ratings, merge_packets, pack, read_packet

FIRST = "01" * 16
SECOND = "fe" * 16
MANIFEST = "manifest.json"


def png(*, mode="RGBA", size=(32, 32), private=True):
    info = PngInfo()
    if private:
        info.add_text("owner", "participant 93, personal condition")
    buffer = io.BytesIO()
    with Image.new(mode, size, "red") as image:
        image.save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


def item(uid=FIRST, brief="Design a garden entrance."):
    return {"artifact": uid, "brief": brief, "png": png()}


def entries(payload):
    with ZipFile(io.BytesIO(payload)) as archive:
        return [(entry.filename, archive.read(entry)) for entry in archive.infolist()]


def save(tmp_path, content, *, changed_info=None, comment=b""):
    target = tmp_path / "judge.zip"
    with ZipFile(target, "w") as archive:
        archive.comment = comment
        for name, raw in content:
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o600 << 16
            if changed_info is not None:
                changed_info(entry)
            archive.writestr(entry, raw)
    return target


def change_manifest(content, change):
    manifest = json.loads(content[0][1])
    change(manifest)
    return [(MANIFEST, json.dumps(manifest).encode()), *content[1:]]


def test_round_trip_sorted_opaque_entries_and_clean_pixels(tmp_path):
    items = [item(SECOND, "Design a garden pond."), item()]
    payload = pack(items)
    assert payload == pack(reversed(items))
    target = tmp_path / "judge.zip"
    target.write_bytes(payload)
    assert b"participant 93" not in payload
    with ZipFile(target) as archive:
        assert archive.namelist() == [MANIFEST, f"{FIRST}.png", f"{SECOND}.png"]
        assert all(entry.date_time == (1980, 1, 1, 0, 0, 0) for entry in archive.infolist())
        assert json.loads(archive.read(MANIFEST))["items"][0].keys() == {
            "artifact",
            "brief",
            "sha256",
        }
    result = read_packet(target)
    assert list(result) == [FIRST, SECOND]
    assert result[FIRST]["brief"] == "Design a garden entrance."
    assert result[SECOND]["brief"] == "Design a garden pond."
    assert len(list(tmp_path.iterdir())) == 1
    for artifact in result.values():
        assert hashlib.sha256(artifact["png"]).hexdigest() == artifact["sha256"]
        with Image.open(io.BytesIO(artifact["png"])) as image:
            assert image.info == {"Description": "Generated scene from HumanAI Twin"}
            assert image.mode == "RGB"
            assert image.getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.parametrize("uid", ["../frame", "", "abc", "F0" * 16, "x" * 32, 5])
def test_rejects_nonopaque_ids(uid):
    with pytest.raises(ValueError, match="lowercase hexadecimal"):
        pack([item(uid)])


@pytest.mark.parametrize("brief", ["", " \n ", "a" * 1201, "\x00private", 3])
def test_rejects_invalid_briefs(brief):
    with pytest.raises(ValueError, match="public brief"):
        pack([item(brief=brief)])


def test_rejects_duplicate_artifacts_and_private_fields():
    with pytest.raises(ValueError, match="uniquely identified"):
        pack([item(), item()])
    with pytest.raises(ValueError, match="Unexpected fields"):
        pack([item() | {"participant": "private"}])
    with pytest.raises(ValueError, match="at least one"):
        pack([])


@pytest.mark.parametrize("size", [(31, 31), (32, 64), (1025, 1025)])
def test_rejects_out_of_range_dimensions(size):
    with pytest.raises(ValueError, match="32 to 1024"):
        pack([item() | {"png": png(size=size)}])


def test_rejects_non_png_and_animation():
    with pytest.raises(ValueError, match="must be a PNG"):
        pack([item() | {"png": b"private text"}])
    with (
        io.BytesIO() as buffer,
        Image.new("RGB", (32, 32), "red") as first,
        Image.new("RGB", (32, 32), "blue") as second,
    ):
        first.save(buffer, format="PNG", save_all=True, append_images=[second])
        with pytest.raises(ValueError, match="static square PNG"):
            pack([item() | {"png": buffer.getvalue()}])


def test_reader_rejects_duplicate_and_nonflat_names(tmp_path):
    content = entries(pack([item()]))
    with pytest.warns(UserWarning, match="Duplicate name"):
        target = save(tmp_path, content + [content[-1]])
    with pytest.raises(ValueError, match="manifest in ID order"):
        read_packet(target)
    with pytest.raises(ValueError, match="manifest in ID order"):
        read_packet(save(tmp_path, [content[0], (f"dir/{FIRST}.png", content[1][1])]))


def test_reader_rejects_excess_zip_metadata(tmp_path):
    content = entries(pack([item()]))
    with pytest.raises(ValueError, match="manifest and its images"):
        read_packet(save(tmp_path, content, comment=b"private"))
    for field, value in (("comment", b"private"), ("compress_type", ZIP_DEFLATED)):
        with pytest.raises(ValueError, match="unexpected entry"):
            read_packet(
                save(tmp_path, content, changed_info=lambda entry: setattr(entry, field, value))
            )
    target = save(tmp_path, content)
    target.write_bytes(target.read_bytes() + b"private")
    with pytest.raises(ValueError, match="outside its entries"):
        read_packet(target)


def test_reader_checks_manifest_schema_and_digest(tmp_path):
    content = entries(pack([item()]))
    altered = change_manifest(
        content, lambda manifest: manifest["items"][0].update(participant="private")
    )
    with pytest.raises(ValueError, match="Unexpected fields"):
        read_packet(save(tmp_path, altered))
    duplicate = [
        (MANIFEST, content[0][1].replace(b'{"protocol":', b'{"items":[],"protocol":')),
        content[1],
    ]
    with pytest.raises(ValueError, match="duplicate field"):
        read_packet(save(tmp_path, duplicate))
    altered = change_manifest(
        content, lambda manifest: manifest["items"][0].update(sha256="0" * 64)
    )
    with pytest.raises(ValueError, match="manifest digest"):
        read_packet(save(tmp_path, altered))


def test_reader_rejects_image_metadata_even_with_matching_digest(tmp_path):
    content = entries(pack([item()]))
    raw = png(mode="RGB")
    altered = change_manifest(
        content,
        lambda manifest: manifest["items"][0].update(sha256=hashlib.sha256(raw).hexdigest()),
    )
    with pytest.raises(ValueError, match="only RGB data and the generation disclosure"):
        read_packet(save(tmp_path, [altered[0], (content[1][0], raw)]))


def test_packet_merge_preserves_released_png_bytes_across_encoders(tmp_path):
    content = entries(pack([item(SECOND)]))
    info = PngInfo()
    info.add_text("Description", "Generated scene from HumanAI Twin")
    with io.BytesIO() as buffer, Image.new("RGB", (32, 32), "red") as image:
        image.save(buffer, format="PNG", pnginfo=info, compress_level=0)
        raw = buffer.getvalue()
    assert raw != content[1][1]
    digest = hashlib.sha256(raw).hexdigest()
    altered = change_manifest(
        content, lambda manifest: manifest["items"][0].update(sha256=digest)
    )
    second = save(tmp_path, [altered[0], (content[1][0], raw)])
    first = tmp_path / "first.zip"
    first.write_bytes(pack([item()]))
    merged = tmp_path / "merged.zip"
    merged.write_bytes(merge_packets([second, first]))
    result = read_packet(merged)
    assert list(result) == [FIRST, SECOND]
    assert result[SECOND]["png"] == raw
    assert result[SECOND]["sha256"] == digest
    with pytest.raises(ValueError, match="uniquely identified"):
        merge_packets([second, second])


@pytest.fixture
def rated(tmp_path):
    path = tmp_path / "judge.zip"
    path.write_bytes(pack([item(), item(SECOND)]))
    packet = read_packet(path)
    rows = [
        {"artifact": uid, "sha256": entry["sha256"], "creativity": creativity}
        for creativity, (uid, entry) in zip((1, 7), packet.items(), strict=True)
    ]
    return packet, rows


def test_match_ratings_verifies_independent_set(rated):
    packet, rows = rated
    assert match_ratings(packet, reversed(rows)) == {FIRST: 1, SECOND: 7}
    with pytest.raises(ValueError, match="needs every artifact"):
        match_ratings(packet, rows[:1])
    with pytest.raises(ValueError, match="unknown or duplicate"):
        match_ratings(packet, [*rows, rows[0]])
    with pytest.raises(ValueError, match="unknown or duplicate"):
        match_ratings(packet, [rows[0] | {"artifact": "af" * 16}, rows[1]])
    with pytest.raises(ValueError, match="digest differs"):
        match_ratings(packet, [rows[0] | {"sha256": "0" * 64}, rows[1]])
    with pytest.raises(ValueError, match="Unexpected fields"):
        match_ratings(packet, [rows[0] | {"condition": "private"}, rows[1]])


@pytest.mark.parametrize("score", [True, False, 1.0, "1", None, 0, 8])
def test_match_ratings_rejects_invalid_scores(rated, score):
    packet, rows = rated
    with pytest.raises(ValueError, match="integers from 1 to 7"):
        match_ratings(packet, [rows[0] | {"creativity": score}, rows[1]])
