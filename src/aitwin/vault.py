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
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Self
from uuid import UUID, uuid4

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

_FORMAT = b"aitwin/vault/1/"
_INVENTORY_ENTRY = struct.Struct("16s32s")
_NONCE_BYTES = 12


class VaultError(ValueError):
    """The password, vault format, or authenticated contents are invalid."""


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


class Vault:
    """Store encoded observations under an owner-supplied password."""

    def __init__(self, connection: sqlite3.Connection, cipher: AESGCM, salt: bytes):
        self._db = connection
        self._cipher: AESGCM | None = cipher
        self._salt = salt
        self._verified_version: int | None = None

    @classmethod
    def create(cls, path: str | Path, password: str | bytes) -> Vault:
        """Create a new vault at an unused path in an existing directory."""
        path = Path(path)
        salt = os.urandom(16)
        cipher = _cipher(password, salt)
        with _new_file(path):
            vault = cls(_connect(path), cipher, salt)
            try:
                with vault._transaction(write=True):
                    vault._db.execute(
                        "CREATE TABLE header (id INTEGER PRIMARY KEY CHECK (id = 1), "
                        "salt BLOB NOT NULL, inventory BLOB NOT NULL)"
                    )
                    vault._db.execute(
                        "CREATE TABLE experiences (token BLOB PRIMARY KEY, "
                        "sealed BLOB NOT NULL) WITHOUT ROWID"
                    )
                    vault._db.execute(
                        "INSERT INTO header VALUES (1, ?, ?)",
                        (salt, vault._seal(b"", b"inventory")),
                    )
            except BaseException:
                vault.close()
                raise
        return vault

    @classmethod
    def open(cls, path: str | Path, password: str | bytes) -> Vault:
        """Unlock an existing vault and verify its complete ciphertext inventory."""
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
                yield
        except sqlite3.DatabaseError as exc:
            raise VaultError("Vault database operation failed.") from exc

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

    def _inventory(self) -> dict[bytes, bytes]:
        row = self._db.execute("SELECT salt, inventory FROM header WHERE id = 1").fetchone()
        if row is None or row[0] != self._salt:
            raise VaultError("Missing or modified vault header.")
        data = self._unseal(row[1], b"inventory")
        if len(data) % _INVENTORY_ENTRY.size:
            raise VaultError("Invalid vault inventory.")
        entries = dict(_INVENTORY_ENTRY.iter_unpack(data))
        if len(entries) * _INVENTORY_ENTRY.size != len(data):
            raise VaultError("Duplicate record in vault inventory.")
        # SQLite changes this connection-local counter after another connection commits.
        version = self._db.execute("PRAGMA data_version").fetchone()[0]
        if version != self._verified_version:
            self._check_rows(entries)
            self._verified_version = version
        return entries

    def _write_inventory(self, entries: dict[bytes, bytes]) -> None:
        data = b"".join(_INVENTORY_ENTRY.pack(*entry) for entry in entries.items())
        self._db.execute(
            "UPDATE header SET inventory = ? WHERE id = 1",
            (self._seal(data, b"inventory"),),
        )

    def _check_rows(self, entries: dict[bytes, bytes]) -> None:
        expected = set(entries.values())
        for token, sealed in self._db.execute("SELECT token, sealed FROM experiences"):
            if (
                token not in expected
                or not isinstance(sealed, bytes)
                or hashlib.sha256(sealed).digest() != token
            ):
                raise VaultError("Vault row failed inventory verification.")
            expected.remove(token)
        if expected:
            raise VaultError("Vault is missing an authenticated record.")

    def _read(self, uid: bytes, entries: dict[bytes, bytes]) -> dict:
        identifier = str(UUID(bytes=uid))
        if uid not in entries:
            raise KeyError(identifier)
        token = entries[uid]
        row = self._db.execute(
            "SELECT sealed FROM experiences WHERE token = ?", (token,)
        ).fetchone()
        if (
            row is None
            or not isinstance(row[0], bytes)
            or hashlib.sha256(row[0]).digest() != token
        ):
            raise VaultError("Vault record failed inventory verification.")
        record = json.loads(self._unseal(row[0], b"record/" + uid))
        record["id"] = identifier
        return record

    def _insert(self, uid: bytes, data: bytes) -> bytes:
        sealed = self._seal(data, b"record/" + uid)
        token = hashlib.sha256(sealed).digest()
        self._db.execute("INSERT INTO experiences VALUES (?, ?)", (token, sealed))
        return token

    def add(self, record: dict) -> str:
        """Append a JSON descriptor and return its generated UUID."""
        data = _encode_record(record)
        uid = uuid4()
        with self._transaction(write=True):
            entries = self._inventory()
            if uid.bytes in entries:
                raise VaultError("Record UUID collision.")
            entries[uid.bytes] = self._insert(uid.bytes, data)
            self._write_inventory(entries)
        return str(uid)

    @staticmethod
    def _uid(identifier: str) -> bytes:
        try:
            return UUID(identifier).bytes
        except (AttributeError, TypeError, ValueError) as exc:
            raise KeyError(identifier) from exc

    def get(self, identifier: str) -> dict:
        """Return one authenticated descriptor with its ID, or raise KeyError."""
        uid = self._uid(identifier)
        with self._transaction():
            return self._read(uid, self._inventory())

    def records(self) -> list[dict]:
        """Return an in-memory snapshot in capture order."""
        with self._transaction():
            entries = self._inventory()
            if self._db.execute("SELECT count(*) FROM experiences").fetchone()[0] != len(entries):
                raise VaultError("Vault record count differs from its inventory.")
            return [self._read(uid, entries) for uid in entries]

    def backup(self, path: str | Path) -> None:
        """Copy a consistent encrypted snapshot to a new, unused local path."""
        path = Path(path)
        with self._transaction():
            self._inventory()
            with _new_file(path), closing(_connect(path)) as destination:
                self._db.backup(destination)

    def replace(self, identifier: str, record: dict, *, expected: dict | None = None) -> None:
        """Replace in place. Pass the previously read record to reject a stale edit."""
        data = _encode_record(record)
        uid = self._uid(identifier)
        with self._transaction(write=True):
            entries = self._inventory()
            current = self._read(uid, entries)
            if expected is not None and current != expected:
                raise VaultError("This experience changed. Reload it before saving your edits.")
            self._db.execute("DELETE FROM experiences WHERE token = ?", (entries[uid],))
            entries[uid] = self._insert(uid, data)
            self._write_inventory(entries)

    def forget(self, identifier: str) -> bool:
        """Delete a descriptor. Return False if the ID does not exist."""
        try:
            uid = self._uid(identifier)
        except KeyError:
            return False
        with self._transaction(write=True):
            entries = self._inventory()
            if uid not in entries:
                return False
            self._read(uid, entries)
            self._db.execute("DELETE FROM experiences WHERE token = ?", (entries.pop(uid),))
            self._write_inventory(entries)
        return True

    def close(self) -> None:
        self._db.close()
        self._cipher = None

    def __enter__(self) -> Self:
        if self._cipher is None:
            raise VaultError("Vault is closed.")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
