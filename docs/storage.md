# Longitudinal encrypted storage

New vaults use segmented format 2. Each encrypted inventory page contains up to 128 ordered record identifiers, their ciphertext digests and optional lineage metadata. A binary SHA-256 Merkle tree commits to the ordered page ciphertexts. Its authenticated header holds the root digest and page count. Each page binds its number as AES-GCM associated data. A new record usually changes the tail page, one tree path and the fixed-size header. The full tree lives in process memory while the vault is unlocked. SQLite persists the sealed pages and header. [Implementation](../src/aitwin/vault.py) · [AEAD interface](https://cryptography.io/en/latest/hazmat/primitives/aead/)

The owner can record multiple approved observations in one transaction with `vault.add_many(records)`. A comparison can use `vault.add_checked(record, expected=observations, expected_revision=revision)`. The write proceeds only when each supplied observation matches the displayed snapshot and the revision still matches. A comparison names its source observations in `references`. The inventory records those links under encryption. Editing or forgetting a source also removes its dependent comparisons within the same transaction. A failed write rolls back the database and discards the in-memory catalog.

A replay importer computes a canonical SHA-256 fingerprint before calling `vault.add_once(record, ingest_key=fingerprint)`. Two concurrent imports of the same key produce one stored row. The journey importer also supplies `source_span=(stream_digest, first_slot, last_slot)`. The encrypted catalog tracks disjoint inclusive ranges for each stream. A replay entirely covered by one approved episode returns the existing identifier. A crossing range raises `ReplayOverlapError` with the slot boundaries needed to review each piece. These checks share the transaction that appends the record. Owner edits, backup and migration preserve the range. Ordinary forgetting releases it. A later approved reimport receives a fresh identifier. Record exports omit the replay index. The stream name must identify a single immutable acquisition with stable slot numbering.

An explicit replay block commits its encrypted policy to the catalog root in the same transaction as withdrawal. The policy retains a source digest, ingest key, retired ID and inclusive endpoints. Normal replay rechecks both the source span and ingest key inside the append transaction. Older versions reject a vault while it contains a policy extension they cannot authenticate. Current versions continue to open earlier segmented vaults, and encrypted copies made after the withdrawal preserve its replay protection. [Owner controls](privacy.md#withdraw-an-interval-after-review)

## Reusing a model snapshot

`records_with_revision()` returns the authenticated revision and ordered records in one read transaction. It reads the sealed records in one scan, verifies their digests and observation bindings, then returns them in inventory order. `revision()` provides a cheap cache check on an unchanged warm connection. A new connection or an intervening commit from another connection triggers complete verification of all encrypted pages and row digests. A reader therefore pays a cost proportional to history size on first open and after an external writer commits. The private catalog uses memory proportional to record count and the number of comparison references. [SQLite data-version semantics](https://sqlite.org/pragma.html#pragma_data_version)

`records_page(offset=0, limit=100, include_id=None)` reads a bounded view in reverse insertion order. The count, offset, visible records and optional membership check share the same transaction. The desktop uses the membership check to track the open draft even when its record is on another page. Whole-vault authentication still checks the encrypted inventory and record digests when required. Legacy format 1 also decrypts records during that authentication to recover old comparison references. [SQLite isolation](https://sqlite.org/isolation.html)

At 65,536 synthetic observations, the median authenticated read on an already open connection fell from 1.32 s to 0.79 s across three runs per version on one Windows host. The subsequent lexical CLI call fell from 2.63 s to 2.41 s, including vault opening and fitting and excluding process startup and imports. Peak Python allocations during the full read rose from 98.0 MB to 100.7 MB in a separately traced run. The ordered records and parsed recall results matched in each comparison. [Raw full-read trials](../research/history-read-results.json)

```sh
uv run --locked python scripts/benchmark_history_reads.py
```

A long inference can run on an in-memory snapshot. Generate the result in memory, then acquire `vault.guard_revision(revision)` for its final export. The guard obtains SQLite's write reservation and verifies the current authenticated header before yielding. Other editors can commit after the guard exits. Callers should keep the guard brief and finish other vault operations before entering. A restored authentic snapshot can reproduce its old revision. A separately trusted history anchor would be needed to distinguish rollback from intentional restore. [SQLite transactions](https://sqlite.org/lang_transaction.html) · [Threat model](privacy.md)

If a format 2 fit uses MiniLM, the vault can retain one encrypted vector block per inventory page. AES-GCM binds the block to the vault key, current page digest, page number and encoder fingerprint. The checked block contains 384-dimensional float32 document vectors and their observation IDs. A changed page discards its block in the same mutation transaction. A stale fit cannot write a block after a different revision commits. An unreadable block is rebuilt from authenticated observations. The cache leaves `vault.revision()` intact. The lexical index, purpose-specific preferences and query scores are still computed from the eligible snapshot. [SQLite triggers](https://sqlite.org/lang_createtrigger.html) · [Model specification](model.md#local-semantic-retrieval)

## Existing vaults and compaction

Old files stay in format 1 when opened, edited or backed up. The 0.1 release used a single encrypted inventory and rewrote it on every mutation. Format 2 requires a separate destination. The migration preserves each UUID, insertion order, record body, valid dependency link and any existing private replay key. The destination uses the original vault's password and encryption key. The same operation compacts a format 2 file by repacking sparsely occupied pages. A file that already exists causes the operation to fail. Backups and old source files retain their own contents and permissions. [Released format 1 source](https://github.com/M-Colley/humanai-twin/blob/aa98210e567ff9f024f98829db9ac20c00094d9d/src/aitwin/vault.py)

```python
from getpass import getpass
from aitwin.vault import Vault

password = getpass("Vault passphrase: ")
with Vault.open("participant.vault", password) as original:
    original.migrate("participant-segmented.vault")
    original_rows = original.records()
with Vault.open("participant-segmented.vault", password) as migrated:
    assert migrated.format_version == 2
    assert migrated.records() == original_rows
```

Replay fingerprints require format 2. Legacy observations without fingerprints retain their identifiers during migration. A source file that predates replay tracking carries no information that would allow the importer to deduplicate its historical records by origin.

Use `Vault.rekey(destination, password)` to copy an authenticated snapshot under a new passphrase. The operation writes segmented format 2 even for a format 1 source. It verifies the authenticated ciphertext and record ID binding while reading each observation. The destination derives its own key from a fresh salt and saves each record under a fresh nonce. Its new inventory preserves record order, UUIDs, replay spans and links from comparisons to their source observations. Both `migrate` and `rekey` create a previously unused file and commit the copied records in one destination transaction. [Owner transfer procedure](privacy.md#copy-a-vault-under-a-new-passphrase)

## Reproduce the measurements

Run the first command from a Git clone containing the 0.1 commit. It loads the published baseline implementation from that commit. The second command measures batched appends. The last command runs a multi-session sequence with corrections, feedback, owner withdrawals, replay, closure and compaction. Each run uses synthetic data in a temporary directory.

```shell
uv run python scripts/benchmark_scale.py --sizes 256 1024 4096 --compare-v1
uv run python scripts/benchmark_scale.py --sizes 4096 65536 --batch-size 128
uv run python scripts/benchmark_scale.py --sizes 128 --batch-size 128 --history-records 65536 --sessions 32
```

The following single-run Windows measurements used CPython 3.12.13 and SQLite 3.53.1. The byte count measures the authenticated inventory ciphertext emitted during appends, including GCM nonces and tags. SQLite journal traffic, durability flushes and record ciphertext have separate costs. Each short synthetic record included text, an event time, a permitted use and a reaction. [Raw results and environment](../research/storage-results.json) · [Benchmark code](../scripts/benchmark_scale.py)

| Records | Format | Records per transaction | Inventory ciphertext bytes | Largest inventory ciphertext, bytes | Append time, seconds |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | Released 0.1 | 1 | 1,586,176 | 12,316 | 1.82 |
| 256 | Segmented | 1 | 850,176 | 6,428 | 1.82 |
| 1,024 | Released 0.1 | 1 | 25,219,072 | 49,180 | 7.33 |
| 1,024 | Segmented | 1 | 3,400,704 | 6,428 | 7.15 |
| 4,096 | Released 0.1 | 1 | 402,866,176 | 196,636 | 32.58 |
| 4,096 | Segmented | 1 | 13,602,816 | 6,428 | 28.66 |
| 4,096 | Segmented | 128 | 207,872 | 6,428 | 0.36 |
| 65,536 | Segmented | 128 | 3,325,952 | 6,428 | 8.92 |

At 4,096 single-record transactions, format 2 sealed 3.38% of the inventory bytes produced by the released writer. Single-record wall time improved by 12% on this host. Batching 128 owner-approved records per transaction amortized the cost of durable commits. Ordinary full pages occupied 6,428 ciphertext bytes. Replay keys add 32 bytes to their entries. The optional interval adds 48 bytes for its stream digest and two slot indices. Each comparison reference adds 16 bytes to its entry. The format supports up to 255 distinct sources per comparison. Revocation touches every page containing an affected dependent record.

A second exercise appended 65,536 synthetic image and audio descriptors across 32 sessions. Each session reopened the vault, stored a source comparison, corrected one source, verified comparison removal, deleted another source and replayed a diary import. The final reopen and independent compacted copy each returned all 65,536 surviving records in their expected order and with their expected contents. Sentinel scans of both SQLite files passed. The exercise took 25.70 seconds. The last session authenticated its starting history in 0.34 seconds. This workload measures encrypted storage behavior on one computer. Longitudinal participant behavior, high-contention synchronization, ten-year media distributions and wearable power consumption require additional observations.
