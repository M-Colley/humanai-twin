"""An encrypted SQLite vault for JSON experience descriptors.

The encrypted inventory binds public record UUIDs and their order to hashes of
sealed rows. SQLite sees ciphertext, row lengths, and row counts. A complete
rollback to an authentic earlier database requires external state to detect.
Each concurrent worker should open its own Vault connection.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import struct
from bisect import bisect_left
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from typing import NamedTuple, Self
from uuid import UUID, uuid4

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from .history import _instant, is_preference_event, is_preference_reset

_FORMAT = b"aitwin/vault/1/"
_INVENTORY_ENTRY = struct.Struct("16s32s")
_NONCE_BYTES = 12
_KNOWLEDGE_TIME = struct.Struct(">q")
_KNOWLEDGE_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_KNOWLEDGE_JOIN = (
    "SELECT experiences.token, experiences.sealed, knowledge_times.sealed FROM experiences "
    "LEFT JOIN knowledge_times USING(token)"
)


class VaultError(ValueError):
    """The password, vault format, or authenticated contents are invalid."""


class ReplayOverlapError(VaultError):
    """A proposed source range spans existing episodes or both saved and new slots."""

    def __init__(self, first, last, cuts, covered):
        self.cuts = tuple(sorted(cuts))
        intervals = ", ".join(f"{lo} through {hi}" if lo != hi else str(lo) for lo, hi in covered)
        super().__init__(
            f"Slots {first} through {last} cross earlier approvals at slots {intervals}. "
            f"Review separate pieces starting at {', '.join(map(str, self.cuts))}."
        )


class ReplayBlockedError(VaultError):
    """A replay would include material withdrawn with future replay blocked."""

    def __init__(self, overlaps, cuts=()):
        self.overlaps = tuple(overlaps)
        self.cuts = tuple(sorted(cuts))
        super().__init__("An earlier owner withdrawal blocks this material from replay.")


class RecordsPage(NamedTuple):
    """A bounded view of one authenticated vault revision."""

    revision: str
    total: int
    offset: int
    rows: list[dict]
    included_exists: bool


def _encode_record(record: dict) -> bytes:
    if not isinstance(record, dict) or "id" in record:
        raise ValueError("Supply a JSON object without the reserved 'id' field.")
    try:
        data = json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
        if json.loads(data) != record:
            raise ValueError("Record keys and values must preserve their JSON types.")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Records must contain only finite, JSON-native values.") from exc
    return data


def _knowledge_now() -> datetime:
    return datetime.now(UTC)


def _knowledge_microseconds(value: str | datetime) -> int:
    try:
        stamp = _instant(value) if isinstance(value, str) else value
        if not isinstance(stamp, datetime) or stamp.utcoffset() is None:
            raise ValueError
        elapsed = stamp - _KNOWLEDGE_EPOCH
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Supply an approval cutoff with a UTC offset.") from exc
    return (elapsed.days * 86400 + elapsed.seconds) * 1_000_000 + elapsed.microseconds


def _cipher(password: str | bytes, salt: bytes) -> AESGCM:
    if isinstance(password, str):
        password = password.encode("utf-8")
    if not isinstance(password, bytes) or not password:
        raise ValueError("A nonempty vault password is required.")
    if not isinstance(salt, bytes) or len(salt) != 16:
        raise VaultError("Invalid vault salt.")
    key = Scrypt(salt=salt, length=32, n=2**17, r=8, p=1).derive(password)
    return AESGCM(key)


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(
        path.resolve().as_uri() + "?mode=rw", uri=True, isolation_level=None, timeout=15
    )
    try:
        connection.execute("PRAGMA trusted_schema = OFF")
        connection.execute("PRAGMA temp_store = MEMORY")
        connection.execute("PRAGMA secure_delete = ON")
        connection.execute("PRAGMA synchronous = FULL")
    except BaseException:
        connection.close()
        raise
    return connection


@contextmanager
def _new_file(path: Path) -> Iterator[None]:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        created = os.fstat(fd)
    finally:
        os.close(fd)
    try:
        yield
    except BaseException:
        if path.exists() and os.path.samestat(created, path.stat()):
            path.unlink()
        raise


_PAGE_SIZE = 128
_PAGE_ENTRY = struct.Struct(">16s32sBB")
_REPLAY_SPAN = struct.Struct(">32sQQ")
_SEGMENTED = b"HumanAI catalog v2\0"
_REPLAY_BLOCK_SUFFIX = b"Replay blocks v1\0"
_REPLAY_BLOCK_ENTRY = struct.Struct(">16s32s32sQQ")
_REPLAY_BLOCK_SEGMENT = -1
_REPLAY_BLOCK_LABEL = b"index/replay-blocks"
_EMPTY_ROOT = hashlib.sha256(b"empty catalog").digest()
_ENCODER_KEY_BYTES = 32
_VECTOR_BYTES = 384 * 4
_VECTOR_ENTRY = struct.Struct(f">16s{_VECTOR_BYTES}s")
_VECTOR_PAGE_OVERHEAD = _ENCODER_KEY_BYTES + _NONCE_BYTES + 16


def _references(record: dict) -> tuple[bytes, ...]:
    if not is_preference_event(record) or "references" not in record:
        return ()
    if is_preference_reset(record):
        raise ValueError("A preference reset cannot reference observations.")
    refs = record["references"]
    try:
        if not isinstance(refs, list) or not 1 <= len(refs) <= 255:
            raise ValueError
        ids = tuple(UUID(item["id"]).bytes for item in refs)
        if len(set(ids)) != len(ids):
            raise ValueError
    except (TypeError, KeyError, ValueError, AttributeError) as exc:
        raise ValueError("A comparison needs 1 to 255 distinct source UUIDs.") from exc
    return ids


def _same_snapshot(first, second):
    # Python equality treats True, 1 and 1.0 as equal. An owner edit may change any JSON type.
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def _matches_token(token, sealed):
    return isinstance(sealed, bytes) and hashlib.sha256(sealed).digest() == token


def _digest_bytes(value):
    decoded = bytes.fromhex(value)
    if len(decoded) != 32 or decoded.hex() != value:
        raise ValueError("Expected a canonical SHA-256 digest.")
    return decoded


def _replay_source_digest(value):
    try:
        return _digest_bytes(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Supply a lowercase 64-digit hexadecimal recording fingerprint."
        ) from exc


def _overlapping_ranges(rows, first, last):
    index = max(0, bisect_left(rows, (first,)) - 1)
    while index < len(rows) and rows[index][0] <= last:
        if rows[index][1] >= first:
            yield rows[index]
        index += 1


class _Catalog:
    """In-memory mapping authenticated from ordered inventory pages and sealed row digests."""

    def __init__(self, version):
        self.version = version
        self.revision = ""
        self.pages: list[dict[bytes, bytes]] = []
        self.locations: dict[bytes, int] = {}
        self.parents: dict[bytes, tuple[bytes, ...]] = {}
        self.children: dict[bytes, set[bytes]] = {}
        self.ingest_keys: dict[bytes, bytes] = {}
        self.ingested: dict[bytes, bytes] = {}
        self.source_spans: dict[bytes, tuple[bytes, int, int]] = {}
        self.stream_ranges: dict[bytes, list[tuple[int, int, bytes]]] = {}
        self.replay_blocks: dict[bytes, tuple[bytes, tuple[bytes, int, int]]] = {}
        self.blocked_replay_keys: dict[bytes, bytes] = {}
        self.blocked_stream_ranges: dict[bytes, list[tuple[int, int, bytes]]] = {}
        self.replay_blocks_digest: bytes | None = None
        self.hash_levels: list[list[bytes]] = []

    @property
    def root(self):
        return self.hash_levels[-1][0] if self.hash_levels else _EMPTY_ROOT

    def page_changed(self, number, sealed):
        index = number
        digest = hashlib.sha256(b"\x00" + sealed).digest()
        level = 0
        while True:
            if level == len(self.hash_levels):
                self.hash_levels.append([])
            nodes = self.hash_levels[level]
            if index == len(nodes):
                nodes.append(digest)
            else:
                nodes[index] = digest
            if len(nodes) == 1:
                break
            left = index - index % 2
            right = nodes[left + 1] if left + 1 < len(nodes) else bytes(32)
            digest = hashlib.sha256(b"\x01" + nodes[left] + right).digest()
            index //= 2
            level += 1

    def append_page(self):
        if not self.pages or len(self.pages[-1]) >= _PAGE_SIZE:
            self.pages.append({})
        return len(self.pages) - 1

    def bind(self, uid, refs):
        for source in self.parents.pop(uid, ()):
            self.children[source].remove(uid)
            if not self.children[source]:
                del self.children[source]
        if refs:
            self.parents[uid] = refs
            for source in refs:
                self.children.setdefault(source, set()).add(uid)

    def overlaps(self, stream, first, last):
        return _overlapping_ranges(self.stream_ranges.get(stream, ()), first, last)

    def replay_conflict(self, key, span):
        if span is not None:
            source, first, last = span
            rows = self.blocked_stream_ranges.get(source, ())
            blocked = [(lo, hi) for lo, hi, _ in _overlapping_ranges(rows, first, last)]
            if blocked:
                cuts = {i for lo, hi in blocked for i in (lo, hi + 1) if first < i <= last}
                return ReplayBlockedError(blocked, cuts)
        uid = self.blocked_replay_keys.get(key)
        if uid is not None:
            _, (_, first, last) = self.replay_blocks[uid]
            return ReplayBlockedError(((first, last),))
        return None

    def block_replay(self, uid, key, span):
        source, first, last = span
        rows = self.blocked_stream_ranges.get(source, ())
        if (
            first > last
            or uid in self.locations
            or uid in self.replay_blocks
            or key in self.ingested
            or key in self.blocked_replay_keys
            or next(self.overlaps(*span), None) is not None
            or next(_overlapping_ranges(rows, first, last), None) is not None
        ):
            raise VaultError("Duplicate or overlapping replay block in inventory.")
        rows = self.blocked_stream_ranges.setdefault(source, [])
        rows.insert(bisect_left(rows, (first,)), (first, last, uid))
        self.replay_blocks[uid] = key, span
        self.blocked_replay_keys[key] = uid

    def lift_replay_block(self, uid):
        blocked = self.replay_blocks.pop(uid, None)
        if blocked is None:
            return False
        key, (source, first, _) = blocked
        del self.blocked_replay_keys[key]
        rows = self.blocked_stream_ranges[source]
        rows.pop(bisect_left(rows, (first,)))
        if not rows:
            del self.blocked_stream_ranges[source]
        return True

    def replay_block_ranges(self, source):
        return tuple(
            (first, last) for first, last, _ in self.blocked_stream_ranges.get(source, ())
        )

    def unpack_replay_blocks(self, entries):
        if not entries or len(entries) % _REPLAY_BLOCK_ENTRY.size:
            raise VaultError("Invalid replay block inventory.")
        for uid, key, source, first, last in _REPLAY_BLOCK_ENTRY.iter_unpack(entries):
            self.block_replay(uid, key, (source, first, last))

    def pack_replay_blocks(self):
        return b"".join(
            _REPLAY_BLOCK_ENTRY.pack(uid, key, *span)
            for uid, (key, span) in sorted(self.replay_blocks.items())
        )

    def match_span(self, key, span):
        _, first, last = span
        overlaps = list(self.overlaps(*span))
        if not overlaps:
            return None
        if len(overlaps) == 1:
            lo, hi, uid = overlaps[0]
            if lo <= first and last <= hi:
                key_owner = self.ingested.get(key, uid)
                same_range = (lo, hi) == (first, last)
                if key_owner != uid or (same_range and self.ingest_keys[uid] != key):
                    raise VaultError(
                        "Source timing changed for this recording. Use a distinct stream name for another recording."
                    )
                return uid
        cuts = {i for lo, hi, _ in overlaps for i in (lo, hi + 1) if first < i <= last}
        covered = [(max(first, lo), min(last, hi)) for lo, hi, _ in overlaps]
        return ReplayOverlapError(first, last, cuts, covered)

    def bind_span(self, uid, span):
        stream, first, last = span
        if first > last or uid in self.source_spans or next(self.overlaps(*span), None):
            raise VaultError("Overlapping or invalid replay slots in inventory.")
        rows = self.stream_ranges.setdefault(stream, [])
        rows.insert(bisect_left(rows, (first,)), (first, last, uid))
        self.source_spans[uid] = span

    def unbind_span(self, uid):
        span = self.source_spans.pop(uid, None)
        if span:
            stream, first, _ = span
            rows = self.stream_ranges[stream]
            rows.pop(bisect_left(rows, (first,)))
            if not rows:
                del self.stream_ranges[stream]

    def put(self, page, uid, token, refs, ingest_key=None, span=None):
        self.pages[page][uid] = token
        self.locations[uid] = page
        self.bind(uid, refs)
        if ingest_key is not None:
            if ingest_key in self.ingested:
                raise VaultError("Duplicate replay fingerprint in inventory.")
            self.ingested[ingest_key] = uid
            self.ingest_keys[uid] = ingest_key
            if span:
                self.bind_span(uid, span)

    def unpack(self, number, data):
        self.pages.append({})
        offset = 0
        while offset < len(data):
            if len(data) - offset < _PAGE_ENTRY.size or len(self.pages[number]) >= _PAGE_SIZE:
                raise VaultError("Invalid inventory page.")
            uid, token, count, flags = _PAGE_ENTRY.unpack_from(data, offset)
            offset += _PAGE_ENTRY.size
            if flags not in (0, 1, 2):
                raise VaultError("Invalid inventory page flags.")
            key = data[offset : offset + 32] if flags else None
            offset += 32 if flags else 0
            span = None
            if flags == 2:
                if offset + _REPLAY_SPAN.size > len(data):
                    raise VaultError("Incomplete replay slot range.")
                span = _REPLAY_SPAN.unpack_from(data, offset)
                offset += _REPLAY_SPAN.size
            end = offset + count * 16
            if end > len(data) or uid in self.locations:
                raise VaultError("Invalid inventory page entry.")
            refs = tuple(data[i : i + 16] for i in range(offset, end, 16))
            self.put(number, uid, token, refs, key, span)
            offset = end

    def pack(self, number):
        result = bytearray()
        for uid, token in self.pages[number].items():
            refs = self.parents.get(uid, ())
            key = self.ingest_keys.get(uid)
            span = self.source_spans.get(uid)
            flags = 2 if span else int(key is not None)
            result.extend(_PAGE_ENTRY.pack(uid, token, len(refs), flags))
            if key is not None:
                result.extend(key)
            if span:
                result.extend(_REPLAY_SPAN.pack(*span))
            result.extend(b"".join(refs))
        return bytes(result)


class Vault:
    """Store encoded observations under an owner-supplied password."""

    def __init__(self, connection: sqlite3.Connection, cipher: AESGCM, salt: bytes):
        self._db = connection
        self._cipher: AESGCM | None = cipher
        self._salt = salt
        self._verified_version: int | None = None
        self._catalog: _Catalog | None = None

    @property
    def path(self) -> Path:
        """Return the main file associated with this open vault, including after a backup."""
        return Path(self._db.execute("PRAGMA database_list").fetchone()[2])

    @classmethod
    def create(cls, path: str | Path, password: str | bytes) -> Vault:
        """Create a segmented vault at an unused path in an existing directory."""
        path = Path(path)
        salt = os.urandom(16)
        cipher = _cipher(password, salt)
        with _new_file(path):
            vault = cls(_connect(path), cipher, salt)
            try:
                with vault._transaction(write=True):
                    vault._initialize()
            except BaseException:
                vault.close()
                raise
        return vault

    def _initialize(self):
        self._db.execute(
            "CREATE TABLE header (id INTEGER PRIMARY KEY CHECK (id = 1), "
            "salt BLOB NOT NULL, inventory BLOB NOT NULL)"
        )
        self._db.execute(
            "CREATE TABLE experiences (token BLOB PRIMARY KEY, sealed BLOB NOT NULL) WITHOUT ROWID"
        )
        self._db.execute(
            "CREATE TABLE segments (number INTEGER PRIMARY KEY, sealed BLOB NOT NULL)"
        )
        self._db.execute("INSERT INTO header VALUES (1, ?, ?)", (self._salt, b""))
        self._catalog = _Catalog(2)
        self._write_inventory(set())

    @classmethod
    def open(cls, path: str | Path, password: str | bytes) -> Vault:
        """Unlock and authenticate a legacy or a segmented vault."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        try:
            db = _connect(path)
            try:
                row = db.execute("SELECT salt FROM header WHERE id = 1").fetchone()
                if row is None:
                    raise VaultError("Missing vault header.")
                vault = cls(db, _cipher(password, row[0]), row[0])
                with vault._transaction():
                    vault._inventory()
            except BaseException:
                db.close()
                raise
        except sqlite3.DatabaseError as exc:
            raise VaultError("Cannot read vault database.") from exc
        return vault

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[None]:
        if self._cipher is None:
            raise VaultError("Vault is closed.")
        try:
            with self._db:
                self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                self._knowledge_ready = False
                yield
        except BaseException as exc:
            # The in-memory tree may have been updated before a statement or commit failed.
            if write or not isinstance(exc, KeyError):
                self._catalog = None
                self._verified_version = None
            if isinstance(exc, sqlite3.DatabaseError):
                raise VaultError("Vault database operation failed.") from exc
            raise

    def _seal(self, data: bytes, label: bytes) -> bytes:
        assert self._cipher is not None
        nonce = os.urandom(_NONCE_BYTES)
        return nonce + self._cipher.encrypt(nonce, data, _FORMAT + label)

    def _unseal(self, sealed: bytes, label: bytes) -> bytes:
        assert self._cipher is not None
        if not isinstance(sealed, bytes) or len(sealed) < _NONCE_BYTES + 16:
            raise VaultError("Invalid vault ciphertext.")
        try:
            return self._cipher.decrypt(
                sealed[:_NONCE_BYTES], sealed[_NONCE_BYTES:], _FORMAT + label
            )
        except InvalidTag as exc:
            raise VaultError("Vault password or data failed authentication.") from exc

    def _inventory(self) -> _Catalog:
        version = self._db.execute("PRAGMA data_version").fetchone()[0]
        if self._verified_version == version and self._catalog is not None:
            return self._catalog
        row = self._db.execute("SELECT salt, inventory FROM header WHERE id=1").fetchone()
        if row is None or row[0] != self._salt or not isinstance(row[1], bytes):
            raise VaultError("Invalid vault header.")
        header = row[1]
        if header.startswith(_SEGMENTED):
            catalog = _Catalog(2)
            root = self._unseal(header[len(_SEGMENTED) :], b"index/root")
            blocked = None
            for number, sealed in self._db.execute(
                "SELECT number, sealed FROM segments ORDER BY number"
            ):
                if number == _REPLAY_BLOCK_SEGMENT:
                    if not isinstance(sealed, bytes):
                        raise VaultError("Invalid encrypted replay block inventory.")
                    blocked = sealed
                    continue
                if number != len(catalog.pages):
                    raise VaultError("Missing inventory page.")
                page = self._unseal(sealed, b"index/page/" + number.to_bytes(8, "big"))
                catalog.unpack(number, page)
                catalog.page_changed(number, sealed)
            expected_root = len(catalog.pages).to_bytes(8, "big") + catalog.root
            if root[: len(expected_root)] != expected_root:
                raise VaultError("Inventory root failed authentication.")
            block_suffix = root[len(expected_root) :]
            if block_suffix or blocked is not None:
                if not isinstance(blocked, bytes):
                    raise VaultError("Missing or invalid encrypted replay block inventory.")
                digest = hashlib.sha256(blocked).digest()
                if block_suffix != _REPLAY_BLOCK_SUFFIX + digest:
                    raise VaultError("Replay block inventory failed authentication.")
                catalog.unpack_replay_blocks(self._unseal(blocked, _REPLAY_BLOCK_LABEL))
                catalog.replay_blocks_digest = digest
        else:
            catalog = _Catalog(1)
            data = self._unseal(header, b"inventory")
            if len(data) % _INVENTORY_ENTRY.size:
                raise VaultError("Invalid legacy inventory.")
            for uid, token in _INVENTORY_ENTRY.iter_unpack(data):
                if uid in catalog.locations:
                    raise VaultError("Duplicate inventory entry.")
                catalog.put(catalog.append_page(), uid, token, ())
        expected = {token: uid for page in catalog.pages for uid, token in page.items()}
        if len(expected) != len(catalog.locations):
            raise VaultError("Duplicate encrypted row.")
        legacy_refs = {}
        for token, sealed in self._db.execute("SELECT token, sealed FROM experiences"):
            uid = expected.pop(token, None)
            if uid is None or not _matches_token(token, sealed):
                raise VaultError("Vault row failed inventory verification.")
            if catalog.version == 1:
                record = json.loads(self._unseal(sealed, b"record/" + uid))
                # Version 1 allowed arbitrary JSON in fields now used for comparison provenance.
                try:
                    refs = _references(record)
                except ValueError:
                    continue
                if refs:
                    legacy_refs[uid] = refs
        for uid, refs in legacy_refs.items():
            if all(source in catalog.locations and source not in legacy_refs for source in refs):
                catalog.bind(uid, refs)
        if expected or not catalog.children.keys() <= catalog.locations.keys():
            raise VaultError("Vault is missing an authenticated record.")
        catalog.revision = hashlib.sha256(header).hexdigest()
        self._catalog, self._verified_version = catalog, version
        return catalog

    @property
    def format_version(self) -> int:
        """Return 1 for the original flat inventory and 2 for authenticated pages."""
        with self._transaction():
            return self._inventory().version

    def revision(self) -> str:
        """Return the opaque digest of the current authenticated inventory header."""
        with self._transaction():
            return self._inventory().revision

    @contextmanager
    def guard_revision(self, expected: str) -> Iterator[None]:
        """Reserve a matching revision during a short external publication step."""
        with self._transaction(write=True):
            if self._inventory().revision != expected:
                raise VaultError(
                    "The vault changed. Reload its current evidence before exporting."
                )
            yield

    def _write_inventory(self, dirty):
        catalog = self._catalog
        assert catalog is not None
        if catalog.version == 1:
            data = b"".join(
                _INVENTORY_ENTRY.pack(uid, token)
                for page in catalog.pages
                for uid, token in page.items()
            )
            header = self._seal(data, b"inventory")
        else:
            for number in sorted(dirty):
                sealed = self._seal(
                    catalog.pack(number), b"index/page/" + number.to_bytes(8, "big")
                )
                self._db.execute(
                    "INSERT INTO segments VALUES (?, ?) ON CONFLICT(number) DO UPDATE SET sealed=excluded.sealed",
                    (number, sealed),
                )
                catalog.page_changed(number, sealed)
            root = len(catalog.pages).to_bytes(8, "big") + catalog.root
            if catalog.replay_blocks_digest is not None:
                root += _REPLAY_BLOCK_SUFFIX + catalog.replay_blocks_digest
            header = _SEGMENTED + self._seal(root, b"index/root")
        self._db.execute("UPDATE header SET inventory=? WHERE id=1", (header,))
        catalog.revision = hashlib.sha256(header).hexdigest()

    def _write_replay_blocks(self, catalog):
        if catalog.replay_blocks:
            sealed = self._seal(catalog.pack_replay_blocks(), _REPLAY_BLOCK_LABEL)
            self._db.execute(
                "INSERT INTO segments VALUES (?, ?) ON CONFLICT(number) DO UPDATE SET sealed=excluded.sealed",
                (_REPLAY_BLOCK_SEGMENT, sealed),
            )
            catalog.replay_blocks_digest = hashlib.sha256(sealed).digest()
        else:
            self._db.execute("DELETE FROM segments WHERE number = ?", (_REPLAY_BLOCK_SEGMENT,))
            catalog.replay_blocks_digest = None

    def _sealed_row(self, token):
        row = self._db.execute(
            "SELECT sealed FROM experiences WHERE token=?", (token,)
        ).fetchone()
        if row is None or not _matches_token(token, row[0]):
            raise VaultError("Vault record failed inventory verification.")
        return row[0]

    def _read(self, uid, catalog):
        if uid not in catalog.locations:
            raise KeyError(str(UUID(bytes=uid)))
        token = catalog.pages[catalog.locations[uid]][uid]
        return self._decode_record(uid, self._sealed_row(token))

    def _decode_record(self, uid, sealed):
        record = json.loads(self._unseal(sealed, b"record/" + uid))
        record["id"] = str(UUID(bytes=uid))
        return record

    def _insert(self, uid, data):
        sealed = self._seal(data, b"record/" + uid)
        token = hashlib.sha256(sealed).digest()
        self._db.execute("INSERT INTO experiences VALUES (?, ?)", (token, sealed))
        return token

    def _insert_known(self, uid, data):
        token = self._insert(uid, data)
        self._write_knowledge(uid, token, _knowledge_microseconds(_knowledge_now()))
        return token

    def _has_knowledge_times(self):
        return (
            self._db.execute(
                "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='knowledge_times'"
            ).fetchone()
            is not None
        )

    def _write_knowledge(self, uid, token, microseconds):
        if not self._knowledge_ready:
            # Earlier clients delete and replace the same experiences rows. The trigger
            # retracts their old approval stamp even when the client cannot write a new one.
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS knowledge_times "
                "(token BLOB PRIMARY KEY, sealed BLOB NOT NULL) WITHOUT ROWID"
            )
            self._db.execute(
                "CREATE TRIGGER IF NOT EXISTS knowledge_times_experience_delete "
                "AFTER DELETE ON experiences BEGIN "
                "DELETE FROM knowledge_times WHERE token=old.token; END"
            )
            self._knowledge_ready = True
        sealed = self._seal(_KNOWLEDGE_TIME.pack(microseconds), b"knowledge/time/" + uid + token)
        self._db.execute("INSERT INTO knowledge_times VALUES (?, ?)", (token, sealed))

    def _decode_knowledge(self, uid, token, sealed):
        try:
            data = self._unseal(sealed, b"knowledge/time/" + uid + token)
            return _KNOWLEDGE_TIME.unpack(data)[0]
        except (VaultError, struct.error) as exc:
            raise VaultError("Record approval time failed authentication.") from exc

    @staticmethod
    def _uid(identifier: str) -> bytes:
        try:
            return UUID(identifier).bytes
        except (AttributeError, TypeError, ValueError) as exc:
            raise KeyError(identifier) from exc

    def _check_refs(self, catalog, refs):
        if any(
            source not in catalog.locations
            or source in catalog.parents
            or is_preference_event(self._read(source, catalog))
            for source in refs
        ):
            raise VaultError(
                "Every comparison reference must identify a current source observation."
            )

    def _append(self, catalog, record, dirty, ingest_key=None, span=None):
        data = _encode_record(record)
        refs = _references(record)
        self._check_refs(catalog, refs)
        uid = uuid4()
        if uid.bytes in catalog.locations or uid.bytes in catalog.replay_blocks:
            raise VaultError("Record UUID collision.")
        page = catalog.append_page()
        catalog.put(page, uid.bytes, self._insert_known(uid.bytes, data), refs, ingest_key, span)
        dirty.add(page)
        return str(uid)

    def add(self, record: dict) -> str:
        """Append one JSON descriptor."""
        return self.add_many([record])[0]

    def add_once(self, record: dict, *, ingest_key: str, source_span=None) -> tuple[str, bool]:
        """Import once per key or previously approved span of an immutable recording."""
        try:
            key = _digest_bytes(ingest_key)
        except (TypeError, ValueError) as exc:
            raise ValueError("Supply a lowercase 64-digit hexadecimal ingest key.") from exc
        span = None
        if source_span is not None:
            try:
                stream_hex, first, last = source_span
                stream = _digest_bytes(stream_hex)
                if (
                    type(first) is not int
                    or type(last) is not int
                    or not 0 <= first <= last < 2**64
                ):
                    raise ValueError
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    "Supply a stream digest and an inclusive nonnegative slot range."
                ) from exc
            span = (stream, first, last)
        with self._transaction(write=True):
            catalog = self._inventory()
            if catalog.version != 2:
                raise VaultError(
                    "Migrate this vault to a new segmented file before replay import."
                )
            blocked = catalog.replay_conflict(key, span)
            resolved = blocked or (catalog.match_span(key, span) if span else None)
            if not isinstance(resolved, (ReplayOverlapError, ReplayBlockedError)):
                existing = catalog.ingested.get(key)
                if resolved is not None:
                    return str(UUID(bytes=resolved)), False
                if existing is not None:
                    if span:
                        # Bind an exact match from an earlier key-only format to this recording.
                        if existing in catalog.source_spans:
                            raise VaultError(
                                "This replay fingerprint already belongs to another source range."
                            )
                        catalog.bind_span(existing, span)
                        self._write_inventory({catalog.locations[existing]})
                    return str(UUID(bytes=existing)), False
                dirty = set()
                identifier = self._append(catalog, record, dirty, key, span)
                self._write_inventory(dirty)
                return identifier, True
        # Routine replay conflicts leave the verified catalog intact.
        raise resolved

    def add_many(self, records: Iterable[dict]) -> list[str]:
        """Append a batch atomically, in order. A failure rolls back the entire batch."""
        with self._transaction(write=True):
            catalog = self._inventory()
            dirty = set()
            result = [self._append(catalog, record, dirty) for record in records]
            if dirty:
                self._write_inventory(dirty)
            return result

    def add_checked(
        self, record: dict, *, expected: list[dict], expected_revision: str | None = None
    ) -> str:
        """Append only if all previously displayed sources still match within the transaction."""
        with self._transaction(write=True):
            catalog = self._inventory()
            if expected_revision is not None and catalog.revision != expected_revision:
                raise VaultError("The vault changed. Reload the observations before saving.")
            checked = set()
            for snapshot in expected:
                uid = self._uid(snapshot["id"])
                if uid not in catalog.locations or not _same_snapshot(
                    self._read(uid, catalog), snapshot
                ):
                    raise VaultError("A source changed. Reload the observations before saving.")
                checked.add(uid)
            if not set(_references(record)) <= checked:
                raise VaultError("Include each comparison source in the expected snapshots.")
            dirty = set()
            identifier = self._append(catalog, record, dirty)
            self._write_inventory(dirty)
            return identifier

    def get(self, identifier: str) -> dict:
        with self._transaction():
            return self._read(self._uid(identifier), self._inventory())

    def records(self) -> list[dict]:
        """Return an authenticated snapshot in insertion order."""
        return self.records_with_revision()[1]

    def records_with_revision(
        self, *, known_before: str | datetime | None = None
    ) -> tuple[str, list[dict]]:
        """Read one snapshot, optionally keeping only versions approved before the cutoff."""
        cutoff = _knowledge_microseconds(known_before) if known_before is not None else None
        with self._transaction():
            catalog = self._inventory()
            return catalog.revision, self._snapshot_records(catalog, cutoff)

    def _linked_events(self, event: str):
        """Read linked events and their shared evidence in one authenticated snapshot."""
        with self._transaction():
            catalog = self._inventory()
            events = []
            evidence = {}
            for uid, refs in catalog.parents.items():
                record = self._read(uid, catalog)
                if record.get("event") != event:
                    continue
                if _references(record) != refs:
                    raise VaultError("Event sources disagree with the vault inventory.")
                events.append(record)
                for ref in refs:
                    key = str(UUID(bytes=ref))
                    if key not in evidence:
                        evidence[key] = self._read(ref, catalog)
            return catalog.revision, events, evidence

    def replay_block_ranges(self, stream_digest: str) -> tuple[tuple[int, int], ...]:
        """Read the current inclusive blocked ranges for one recording."""
        source = _replay_source_digest(stream_digest)
        with self._transaction():
            return self._inventory().replay_block_ranges(source)

    def replay_span_with_revision(self, identifier: str) -> tuple[str, tuple[int, int] | None]:
        """Read one observation's inclusive source range without returning its fingerprint."""
        uid = self._uid(identifier)
        with self._transaction():
            catalog = self._inventory()
            if uid not in catalog.locations:
                raise KeyError(identifier)
            span = catalog.source_spans.get(uid)
            return catalog.revision, None if span is None else (span[1], span[2])

    @contextmanager
    def guard_replay_blocks(self, stream_digest: str, expected_ranges) -> Iterator[None]:
        """Reserve a matching recording policy during a short private disclosure."""
        source = _replay_source_digest(stream_digest)
        expected = tuple(expected_ranges)
        with self._transaction(write=True):
            if self._inventory().replay_block_ranges(source) != expected:
                raise VaultError(
                    "Replay blocks for this recording changed. Start the review again."
                )
            yield

    def replay_blocks_with_revision(self) -> tuple[str, list[dict]]:
        """List replay blocks separately from memory records, at one authenticated revision."""
        with self._transaction():
            catalog = self._inventory()
            rows = [
                {"id": str(UUID(bytes=uid)), "source": source.hex(), "start": first, "end": last}
                for uid, (_, (source, first, last)) in sorted(catalog.replay_blocks.items())
            ]
            return catalog.revision, rows

    def lift_replay_block(self, identifier: str, *, revision: str) -> bool:
        """Lift the reviewed block. Future replay still requires a new approval."""
        uid = self._uid(identifier)
        with self._transaction(write=True):
            catalog = self._inventory()
            if catalog.revision != revision:
                raise VaultError("The vault changed. Preview the replay block again.")
            if not catalog.lift_replay_block(uid):
                return False
            self._write_replay_blocks(catalog)
            self._write_inventory(set())
            return True

    def _withdrawal_snapshot(self):
        """Read records and authenticated replay evidence at the same revision."""
        with self._transaction():
            catalog = self._inventory()
            records = self._snapshot_records(catalog)
            spans = {
                str(UUID(bytes=uid)): (catalog.ingest_keys[uid], span)
                for uid, span in catalog.source_spans.items()
            }
            return catalog.revision, records, spans

    def _snapshot_records(self, catalog, cutoff=None):
        entries = (entry for page in catalog.pages for entry in page.items())
        expected = {token: (position, uid) for position, (uid, token) in enumerate(entries)}
        records = [None] * len(catalog.locations)
        if len(expected) != len(records):
            raise VaultError("Duplicate encrypted row.")

        query = (
            _KNOWLEDGE_JOIN
            if cutoff is not None and self._has_knowledge_times()
            else "SELECT token, sealed, NULL FROM experiences"
        )
        for token, sealed, approval in self._db.execute(query):
            match = expected.pop(token, None)
            if match is None or not _matches_token(token, sealed):
                raise VaultError("Vault record failed inventory verification.")
            position, uid = match
            if cutoff is not None and (
                approval is None or self._decode_knowledge(uid, token, approval) >= cutoff
            ):
                continue
            records[position] = self._decode_record(uid, sealed)
        if expected:
            raise VaultError("Vault is missing an authenticated record.")
        return records if cutoff is None else [record for record in records if record is not None]

    def records_page(
        self, offset: int = 0, *, limit: int = 100, include_id: str | None = None
    ) -> RecordsPage:
        """Read up to `limit` records in newest-first insertion order.

        `offset` is zero-based. An out-of-range offset selects the last page, or
        zero for an empty vault. Membership of `include_id`, even outside the
        page, is checked against the same revision.
        """
        if type(offset) is not int or offset < 0:
            raise ValueError("Record offset must be a nonnegative integer.")
        if type(limit) is not int or limit <= 0:
            raise ValueError("Record page size must be a positive integer.")
        include = self._uid(include_id) if include_id is not None else None
        with self._transaction():
            catalog = self._inventory()
            total = len(catalog.locations)
            if offset >= total:
                offset = max(0, (total - 1) // limit) * limit

            rows = []
            skip, remaining = offset, limit
            for page in reversed(catalog.pages):
                if skip >= len(page):
                    skip -= len(page)
                    continue
                count = min(remaining, len(page) - skip)
                for uid in islice(reversed(page), skip, skip + count):
                    rows.append(self._read(uid, catalog))
                remaining -= count
                if not remaining:
                    break
                skip = 0

            included_exists = include is not None and include in catalog.locations
            return RecordsPage(catalog.revision, total, offset, rows, included_exists)

    def _has_document_vectors(self):
        return (
            self._db.execute(
                "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='document_vectors'"
            ).fetchone()
            is not None
        )

    def _initialize_document_vectors(self):
        self._db.execute(
            "CREATE TABLE document_vectors (number INTEGER PRIMARY KEY, sealed BLOB NOT NULL)"
        )
        # These triggers also run when an older version edits a page of this vault.
        self._db.execute(
            "CREATE TRIGGER document_vectors_segment_update AFTER UPDATE OF sealed ON segments "
            "BEGIN DELETE FROM document_vectors WHERE number=old.number; END"
        )
        self._db.execute(
            "CREATE TRIGGER document_vectors_segment_delete AFTER DELETE ON segments "
            "BEGIN DELETE FROM document_vectors WHERE number=old.number; END"
        )

    @staticmethod
    def _vector_page_label(catalog, number, encoder_key):
        digest = catalog.hash_levels[0][number]
        return b"document-vector/page/v1/" + number.to_bytes(8, "big") + digest + encoder_key

    def _read_vector_page(self, catalog, number, encoder_key):
        row = self._db.execute(
            "SELECT sealed FROM document_vectors WHERE number=? AND typeof(sealed)='blob' "
            "AND length(sealed) BETWEEN ? AND ?",
            (
                number,
                _VECTOR_PAGE_OVERHEAD + _VECTOR_ENTRY.size,
                _VECTOR_PAGE_OVERHEAD + _PAGE_SIZE * _VECTOR_ENTRY.size,
            ),
        ).fetchone()
        if row is None:
            return {}
        try:
            payload = self._unseal(row[0], self._vector_page_label(catalog, number, encoder_key))
        except VaultError as exc:
            # A damaged derivative or another checkpoint's page can be recomputed.
            if isinstance(exc.__cause__, InvalidTag):
                return {}
            raise
        entries = payload[_ENCODER_KEY_BYTES:]
        if not payload.startswith(encoder_key) or len(entries) % _VECTOR_ENTRY.size:
            return {}
        vectors = dict(_VECTOR_ENTRY.iter_unpack(entries))
        if len(vectors) * _VECTOR_ENTRY.size != len(entries) or (
            not vectors.keys() <= catalog.pages[number].keys()
        ):
            return {}
        return vectors

    def _read_document_vectors(
        self, revision: str, encoder_key: bytes, ids: Iterable[str]
    ) -> dict[str, bytes]:
        """Return authenticated derivative bytes for requested IDs in one revision."""
        if not isinstance(encoder_key, bytes) or len(encoder_key) != _ENCODER_KEY_BYTES:
            raise ValueError("Expected a 32-byte encoder key.")
        with self._transaction():
            catalog = self._inventory()
            if (
                catalog.version != 2
                or catalog.revision != revision
                or not self._has_document_vectors()
            ):
                return {}
            requested = {}
            for identifier in ids:
                uid = self._uid(identifier)
                page = catalog.locations.get(uid)
                if page is not None:
                    requested.setdefault(page, {})[uid] = identifier
            hits = {}
            for page, page_ids in requested.items():
                vectors = self._read_vector_page(catalog, page, encoder_key)
                hits.update(
                    {
                        identifier: vectors[uid]
                        for uid, identifier in page_ids.items()
                        if uid in vectors
                    }
                )
            return hits

    def _write_document_vectors(
        self, revision: str, encoder_key: bytes, vectors: dict[str, bytes]
    ) -> None:
        """Merge derivative bytes at the matching revision without editing experience rows."""
        if not isinstance(encoder_key, bytes) or len(encoder_key) != _ENCODER_KEY_BYTES:
            raise ValueError("Expected a 32-byte encoder key.")
        if not vectors:
            return
        if any(
            not isinstance(row, bytes) or len(row) != _VECTOR_BYTES for row in vectors.values()
        ):
            raise ValueError("Expected 384 float32 values per document vector.")
        if self._cipher is None:
            raise VaultError("Vault is closed.")
        timeout = self._db.execute("PRAGMA busy_timeout").fetchone()[0]
        try:
            # A cache set can yield to a concurrent user write without delaying the query.
            self._db.execute("PRAGMA busy_timeout = 0")
            with self._transaction(write=True):
                catalog = self._inventory()
                if catalog.version != 2 or catalog.revision != revision:
                    return
                grouped = {}
                for identifier, vector in vectors.items():
                    uid = self._uid(identifier)
                    page = catalog.locations.get(uid)
                    if page is not None:
                        grouped.setdefault(page, {})[uid] = vector
                if not grouped:
                    return
                initialized = self._has_document_vectors()
                if not initialized:
                    self._initialize_document_vectors()
                for page, updates in grouped.items():
                    merged = (
                        self._read_vector_page(catalog, page, encoder_key) if initialized else {}
                    )
                    merged.update(updates)
                    payload = encoder_key + b"".join(
                        _VECTOR_ENTRY.pack(uid, row) for uid, row in merged.items()
                    )
                    sealed = self._seal(
                        payload, self._vector_page_label(catalog, page, encoder_key)
                    )
                    self._db.execute(
                        "INSERT INTO document_vectors VALUES (?, ?) "
                        "ON CONFLICT(number) DO UPDATE SET sealed=excluded.sealed",
                        (page, sealed),
                    )
        except VaultError as exc:
            error = exc.__cause__
            if not isinstance(error, sqlite3.OperationalError) or (
                getattr(error, "sqlite_errorcode", 0) & 0xFF
            ) not in (sqlite3.SQLITE_READONLY, sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise
        finally:
            self._db.execute(f"PRAGMA busy_timeout = {timeout}")

    def backup(self, path: str | Path) -> None:
        """Copy a consistent encrypted snapshot to an unused path."""
        with self._transaction():
            self._inventory()
            with _new_file(Path(path)), closing(_connect(Path(path))) as destination:
                self._db.backup(destination)

    def migrate(self, destination: str | Path) -> None:
        """Export a compact segmented copy with the same password, UUIDs and insertion order."""
        self._copy_segmented(destination, self._salt, self._cipher)

    def rekey(self, destination: str | Path, password: str | bytes) -> None:
        """Re-encrypt one authenticated snapshot into a new segmented vault with a fresh salt."""
        salt = os.urandom(16)
        self._copy_segmented(destination, salt, _cipher(password, salt))

    def _copy_segmented(self, destination, salt, cipher):
        destination = Path(destination)
        with _new_file(destination), self._transaction():
            original = self._inventory()
            has_knowledge = self._has_knowledge_times()
            with closing(_connect(destination)) as db:
                copy = Vault(db, cipher, salt)
                with copy._transaction(write=True):
                    copy._initialize()
                    catalog = copy._catalog
                    assert catalog is not None
                    for page in original.pages:
                        for uid, token in page.items():
                            sealed = self._sealed_row(token)
                            data = self._unseal(sealed, b"record/" + uid)
                            approval = None
                            if has_knowledge:
                                timestamp = self._db.execute(
                                    "SELECT sealed FROM knowledge_times WHERE token=?", (token,)
                                ).fetchone()
                                if timestamp is not None:
                                    approval = self._decode_knowledge(uid, token, timestamp[0])
                            if cipher is self._cipher:
                                db.execute(
                                    "INSERT INTO experiences VALUES (?, ?)", (token, sealed)
                                )
                            else:
                                token = copy._insert(uid, data)
                            if approval is not None:
                                copy._write_knowledge(uid, token, approval)
                            catalog.put(
                                catalog.append_page(),
                                uid,
                                token,
                                original.parents.get(uid, ()),
                                original.ingest_keys.get(uid),
                                original.source_spans.get(uid),
                            )
                    for uid, (key, span) in original.replay_blocks.items():
                        catalog.block_replay(uid, key, span)
                    if catalog.replay_blocks:
                        copy._write_replay_blocks(catalog)
                    copy._write_inventory(range(len(catalog.pages)))

    def _remove(self, catalog, uid, dirty):
        page = catalog.locations.pop(uid)
        token = catalog.pages[page].pop(uid)
        self._db.execute("DELETE FROM experiences WHERE token=?", (token,))
        catalog.bind(uid, ())
        catalog.unbind_span(uid)
        key = catalog.ingest_keys.pop(uid, None)
        if key is not None:
            del catalog.ingested[key]
        dirty.add(page)

    def _clear_dependents(self, catalog, uid, dirty):
        for child in tuple(catalog.children.get(uid, ())):
            self._remove(catalog, child, dirty)

    def _replace_body(self, catalog, uid, data, refs, dirty):
        page = catalog.locations[uid]
        self._db.execute("DELETE FROM experiences WHERE token=?", (catalog.pages[page][uid],))
        catalog.put(page, uid, self._insert_known(uid, data), refs)
        dirty.add(page)

    def replace(
        self,
        identifier: str,
        record: dict,
        *,
        expected: dict | None = None,
        expected_revision: str | None = None,
    ) -> None:
        """Replace one source and invalidate dependent comparisons in the same transaction."""
        data = _encode_record(record)
        uid = self._uid(identifier)
        with self._transaction(write=True):
            catalog = self._inventory()
            if expected_revision is not None and catalog.revision != expected_revision:
                raise VaultError("The vault changed. Preview the edit again.")
            current = self._read(uid, catalog)
            if expected is not None and not _same_snapshot(current, expected):
                raise VaultError("This experience changed. Reload it before saving your edits.")
            del current["id"]
            if _same_snapshot(current, record):
                return
            if is_preference_reset(current) or is_preference_reset(record):
                raise VaultError(
                    "Preference resets are separate events. Forget this reset to undo it."
                )
            refs = _references(record)
            self._check_refs(catalog, refs)
            if uid in refs:
                raise VaultError("A comparison cannot reference itself.")
            dirty = set()
            self._clear_dependents(catalog, uid, dirty)
            self._replace_body(catalog, uid, data, refs, dirty)
            self._write_inventory(dirty)

    def withdraw(
        self,
        identifiers: Iterable[str],
        *,
        revision: str,
        use: str | None = None,
        block_replay: bool = False,
    ) -> dict[str, list[str]]:
        """Forget observations or revoke one use at the reviewed revision, in one transaction.

        Return sorted, distinct changed source IDs and removed dependent comparison IDs.
        Blocking replay after forgetting retains the source range and key outside observation rows.
        An unchanged grant leaves the source, its comparisons and the revision intact.
        """
        if use not in (None, "recall", "create"):
            raise ValueError("Choose recall, create or complete removal.")
        if type(block_replay) is not bool or (block_replay and use is not None):
            raise ValueError("Block future replay only when forgetting observations.")
        if isinstance(identifiers, str):
            identifiers = (identifiers,)
        targets = sorted({self._uid(identifier) for identifier in identifiers})
        changed = []
        removed = set()
        blocked = []
        unprotected = []
        with self._transaction(write=True):
            catalog = self._inventory()
            if catalog.revision != revision:
                raise VaultError("The vault changed. Reload the observations before withdrawal.")
            dirty = set()
            for uid in targets:
                record = self._read(uid, catalog)
                if is_preference_event(record):
                    kind = "preference reset" if is_preference_reset(record) else "comparison"
                    raise VaultError(f"Withdraw observations only. A target is a {kind}.")
                if use is not None:
                    uses = record.get("uses", [])
                    if not isinstance(uses, list):
                        raise VaultError("The observation has an invalid grant list.")
                    if use not in uses:
                        continue
                    record["uses"] = [grant for grant in uses if grant != use]
                removed.update(catalog.children.get(uid, ()))
                identifier = str(UUID(bytes=uid))
                if use is None:
                    span = catalog.source_spans.get(uid) if block_replay else None
                    key = catalog.ingest_keys[uid] if span is not None else None
                    self._remove(catalog, uid, dirty)
                    if span is not None:
                        catalog.block_replay(uid, key, span)
                        blocked.append(identifier)
                    elif block_replay:
                        unprotected.append(identifier)
                else:
                    del record["id"]
                    self._replace_body(catalog, uid, _encode_record(record), (), dirty)
                changed.append(identifier)
            reminders = set()
            for child in removed:
                if self._read(child, catalog).get("event") == "intention":
                    reminders.add(child)
                self._remove(catalog, child, dirty)
            if blocked:
                self._write_replay_blocks(catalog)
            if dirty:
                self._write_inventory(dirty)
        receipt = {
            "changed_ids": changed,
            "removed_comparison_ids": [
                str(UUID(bytes=uid)) for uid in sorted(removed - reminders)
            ],
        }
        if reminders:
            receipt["removed_reminder_ids"] = [str(UUID(bytes=uid)) for uid in sorted(reminders)]
        if block_replay:
            receipt.update(blocked_replay_ids=blocked, unprotected_replay_ids=unprotected)
        return receipt

    def forget(self, identifier: str, *, expected_revision: str | None = None) -> bool:
        """Remove a record and its dependents, optionally guarding a reviewed revision."""
        try:
            uid = self._uid(identifier)
        except KeyError:
            return False
        with self._transaction(write=True):
            catalog = self._inventory()
            if expected_revision is not None and catalog.revision != expected_revision:
                raise VaultError(
                    "The vault changed. Review the current record before forgetting it."
                )
            if uid not in catalog.locations:
                return False
            self._read(uid, catalog)
            dirty = set()
            self._clear_dependents(catalog, uid, dirty)
            self._remove(catalog, uid, dirty)
            self._write_inventory(dirty)
            return True

    def close(self) -> None:
        self._db.close()
        self._cipher = None
        self._catalog = None

    def __enter__(self) -> Self:
        if self._cipher is None:
            raise VaultError("Vault is closed.")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
