"""Publish opaque, metadata-clean stimuli for independent creativity judges."""

import hashlib
import io
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from PIL import Image

from .images import generated_png_bytes

_PROTOCOL = "humanai-authoring-packet-v1"
_MANIFEST = "manifest.json"
_MAX_IMAGES = 256
_MAX_IMAGE_BYTES = 4 * 1024**2
_MAX_PACKET_BYTES = 128 * 1024**2
_MAX_MANIFEST_BYTES = 2 * 1024**2
_MIN_PIXELS = 32
_MAX_PIXELS = 1024
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_ZIP_MODE = 0o600 << 16
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_DISCLOSURE = b"Description\x00Generated scene from HumanAI Twin"


def _artifact(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise ValueError("Use a 32-character lowercase hexadecimal artifact ID.")
    return value


def _brief(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 1200
        or not all(char.isprintable() or char == "\n" for char in value)
    ):
        raise ValueError("Provide a public brief of 1 to 1200 printable characters.")
    return value


def _fields(value, names):
    if not isinstance(value, dict) or set(value) != names:
        raise ValueError("Unexpected fields in the judge packet or ratings.")


def _png(raw, *, sanitize):
    """Enforce bounded static PNG geometry before decoding."""
    if (
        not isinstance(raw, bytes)
        or not raw.startswith(_PNG_SIGNATURE)
        or len(raw) > _MAX_IMAGE_BYTES
    ):
        raise ValueError("Each artifact must be a PNG of at most 4 MiB.")
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
            width, height = image.size
            if not _MIN_PIXELS <= width == height <= _MAX_PIXELS or image.n_frames != 1:
                raise ValueError("Use a static square PNG of 32 to 1024 pixels.")
            if not sanitize and image.mode != "RGB":
                raise ValueError("Published artifacts must use RGB pixels.")
            image.verify()
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
            image.load()
            if sanitize:
                return generated_png_bytes(image)
    except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("The artifact PNG is invalid.") from exc
    return raw


def _check_png_chunks(raw):
    """Allow RGB pixels and the exact generation disclosure in the published PNG."""
    cursor = len(_PNG_SIGNATURE)
    expected = b"IHDR"
    while cursor + 12 <= len(raw):
        length = int.from_bytes(raw[cursor : cursor + 4], "big")
        kind = raw[cursor + 4 : cursor + 8]
        end = cursor + 12 + length
        if end > len(raw):
            break
        if (
            expected == b"IHDR"
            and kind == b"IHDR"
            and length == 13
            and raw[cursor + 16 : cursor + 21] == b"\x08\x02\0\0\0"
        ):
            expected = b"tEXt"
        elif expected == b"tEXt" and kind == b"tEXt" and raw[cursor + 8 : end - 4] == _DISCLOSURE:
            expected = b"IDAT"
        elif expected in (b"IDAT", b"IEND") and kind == b"IDAT":
            expected = b"IEND"
        elif expected == b"IEND" and kind == b"IEND" and length == 0 and end == len(raw):
            return
        else:
            break
        cursor = end
    raise ValueError("Published PNGs may contain only RGB data and the generation disclosure.")


def _zip_entry(name):
    entry = ZipInfo(name, date_time=_ZIP_DATE)
    entry.create_system = 3
    entry.external_attr = _ZIP_MODE
    return entry


def pack(items):
    """Return a ZIP of opaque images and caller-approved generic briefs in ID order."""
    payload, _ = pack_with_digests(items)
    return payload


def pack_with_digests(items) -> tuple[bytes, dict[str, str]]:
    """Encode released images and return the digests of the exact published bytes."""
    records = {}
    byte_count = 0
    for item in items:
        _fields(item, {"artifact", "brief", "png"})
        uid = _artifact(item["artifact"])
        if uid in records or len(records) >= _MAX_IMAGES:
            raise ValueError("Provide up to 256 uniquely identified artifacts.")
        brief = _brief(item["brief"])
        png = _png(item["png"], sanitize=True)
        byte_count += len(png)
        if len(png) > _MAX_IMAGE_BYTES or byte_count > _MAX_PACKET_BYTES:
            raise ValueError("The judge packet exceeds the image or total size limit.")
        records[uid] = {"brief": brief, "png": png, "sha256": hashlib.sha256(png).hexdigest()}
    return _archive(records), {uid: item["sha256"] for uid, item in records.items()}


def merge_packets(paths: Iterable[Path]) -> bytes:
    """Combine validated releases without changing any published image bytes."""
    records = {}
    byte_count = 0
    for path in paths:
        for uid, item in read_packet(path).items():
            if uid in records or len(records) >= _MAX_IMAGES:
                raise ValueError("Provide up to 256 uniquely identified artifacts.")
            byte_count += len(item["png"])
            if byte_count > _MAX_PACKET_BYTES:
                raise ValueError("The judge packet exceeds the total size limit.")
            records[uid] = item
    return _archive(records)


def _archive(records):
    if not records:
        raise ValueError("The judge packet needs at least one artifact.")
    ordered = sorted(records.items())
    manifest = {
        "protocol": _PROTOCOL,
        "items": [
            {"artifact": uid, "brief": item["brief"], "sha256": item["sha256"]}
            for uid, item in ordered
        ],
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    with io.BytesIO() as buffer:
        with ZipFile(buffer, "w", compression=ZIP_STORED, allowZip64=False) as archive:
            archive.writestr(_zip_entry(_MANIFEST), manifest_bytes)
            for uid, item in ordered:
                archive.writestr(_zip_entry(f"{uid}.png"), item["png"])
        if buffer.tell() > _MAX_PACKET_BYTES:
            raise ValueError("The judge packet exceeds the total size limit.")
        return buffer.getvalue()


def _unique_json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("The judge manifest contains a duplicate field.")
    return result


def _manifest(raw):
    manifest = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_json_object)
    _fields(manifest, {"protocol", "items"})
    items = manifest["items"]
    if manifest["protocol"] != _PROTOCOL or not isinstance(items, list):
        raise ValueError("Unknown judge packet format.")
    if not 1 <= len(items) <= _MAX_IMAGES:
        raise ValueError("The judge packet needs 1 to 256 artifacts.")
    result = {}
    for item in items:
        _fields(item, {"artifact", "brief", "sha256"})
        uid = _artifact(item["artifact"])
        if uid in result:
            raise ValueError("The judge manifest repeats an artifact ID.")
        digest = item["sha256"]
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(
                "The judge manifest needs a lowercase SHA-256 digest for each image."
            )
        result[uid] = {"brief": _brief(item["brief"]), "sha256": digest}
    return result


def _check_archive(archive, size):
    entries = archive.infolist()
    if (
        not 2 <= len(entries) <= _MAX_IMAGES + 1
        or archive.comment
        or entries[0].filename != _MANIFEST
    ):
        raise ValueError("The judge ZIP must contain a manifest and its images only.")
    local_size = central_size = 0
    for entry in entries:
        expected = _zip_entry(entry.filename)
        maximum = _MAX_MANIFEST_BYTES if entry.filename == _MANIFEST else _MAX_IMAGE_BYTES
        if (
            entry.orig_filename != entry.filename
            or not entry.filename.isascii()
            or entry.compress_type != ZIP_STORED
            or entry.flag_bits
            or entry.extra
            or entry.comment
            or entry.date_time != expected.date_time
            or entry.create_system != expected.create_system
            or entry.external_attr != expected.external_attr
            or entry.internal_attr
            or entry.reserved
            or entry.volume
            or entry.extract_version != expected.extract_version
            or entry.create_version != expected.create_version
            or not 0 < entry.file_size <= maximum
            or entry.compress_size != entry.file_size
            or entry.header_offset != local_size
        ):
            raise ValueError("The judge ZIP contains an unexpected entry.")
        # ZIP_STORED members use a 30-byte local header and 46-byte central record.
        # No extra fields, comments, data descriptors, prefixes or suffixes are used.
        local_size += 30 + len(entry.filename) + entry.file_size
        central_size += 46 + len(entry.filename)
    if size != local_size + central_size + 22:
        raise ValueError("The judge ZIP contains data outside its entries.")
    return entries


def read_packet(path):
    """Check and read the opaque manifest and PNGs without extracting any files."""
    with Path(path).open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > _MAX_PACKET_BYTES:
            raise ValueError("The judge packet exceeds the total size limit.")
        try:
            with ZipFile(stream) as archive:
                entries = _check_archive(archive, size)
                result = _manifest(archive.read(entries[0]))
                if list(result) != sorted(result) or [
                    entry.filename for entry in entries[1:]
                ] != [f"{uid}.png" for uid in result]:
                    raise ValueError("The judge ZIP images must match the manifest in ID order.")
                for item, entry in zip(result.values(), entries[1:], strict=True):
                    png = archive.read(entry)
                    if hashlib.sha256(png).hexdigest() != item["sha256"]:
                        raise ValueError("The artifact PNG does not match its manifest digest.")
                    _check_png_chunks(png)
                    item["png"] = _png(png, sanitize=False)
                return result
        except (BadZipFile, UnicodeDecodeError, RecursionError) as exc:
            raise ValueError("The judge ZIP or its manifest is invalid.") from exc


def match_ratings(packet, rows):
    """Return one complete independent creativity rating per artifact ID."""
    if not packet:
        raise ValueError("Ratings require a nonempty judge packet.")
    ratings = {}
    for row in rows:
        _fields(row, {"artifact", "sha256", "creativity"})
        uid = _artifact(row["artifact"])
        if uid in ratings or uid not in packet:
            raise ValueError("An unknown or duplicate artifact ID appears in the ratings.")
        if row["sha256"] != packet[uid]["sha256"]:
            raise ValueError("The rating digest differs from the judge packet.")
        score = row["creativity"]
        if type(score) is not int or not 1 <= score <= 7:
            raise ValueError("Creativity ratings must be integers from 1 to 7.")
        ratings[uid] = score
    if ratings.keys() != packet.keys():
        raise ValueError("A complete independent rating set needs every artifact.")
    return ratings
