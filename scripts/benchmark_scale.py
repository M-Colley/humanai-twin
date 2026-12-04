"""Measure synthetic vault writes, authenticated reopening, mutations and query latency."""

import argparse
import hashlib
import importlib.util
import json
import platform
import statistics
import subprocess
import tempfile
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

from aitwin.capture import observation
from aitwin.model import PersonalModel
from aitwin.vault import Vault

_RELEASE = "aa98210e567ff9f024f98829db9ac20c00094d9d"
_TERMS = ("forest", "harbour", "gallery", "park", "campus", "workshop")


def released_vault(folder):
    """Import the exact published 0.1 writer from this repository's Git history."""
    root = Path(__file__).resolve().parents[1]
    code = subprocess.check_output(
        ["git", "-C", str(root), "show", f"{_RELEASE}:src/aitwin/vault.py"]
    )
    path = folder / "published_legacy.py"
    path.write_bytes(code)
    spec = importlib.util.spec_from_file_location("published_legacy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Vault, hashlib.sha256(code).hexdigest()


def benchmark(size, folder, vault_type, label, batch_size):
    path = folder / f"{label}-{size}.vault"
    start = perf_counter()
    inventory_bytes = 0
    largest_block = 0
    ids = []
    with vault_type.create(path, "synthetic scale measurement") as vault:
        opened = perf_counter()
        seal = vault._seal

        def measured_seal(data, name):
            nonlocal inventory_bytes, largest_block
            sealed = seal(data, name)
            if name == b"inventory" or name.startswith(b"index/"):
                inventory_bytes += len(sealed)
                largest_block = max(largest_block, len(sealed))
            return sealed

        vault._seal = measured_seal
        for offset in range(0, size, batch_size):
            group = [
                observation(
                    f"Observation {i} in the {_TERMS[i % len(_TERMS)]}.",
                    occurred_at="2026-01-01T12:00:00+00:00",
                    uses=["recall", "create"],
                    reaction="positive" if i % 5 == 0 else "unspecified",
                )
                for i in range(offset, min(size, offset + batch_size))
            ]
            if batch_size == 1:
                ids.append(vault.add(group[0]))
            else:
                ids.extend(vault.add_many(group))
    written = perf_counter()
    with vault_type.open(path, "synthetic scale measurement") as vault:
        authenticated = perf_counter()
        records = vault.records()
        decoded = perf_counter()
        assert [r["id"] for r in records] == ids
        midpoint = ids[size // 2]
        vault.replace(midpoint, {"description": "Revised synthetic experience"})
        assert vault.get(midpoint)["description"] == "Revised synthetic experience"
        assert vault.forget(midpoint)
    changed = perf_counter()
    model = PersonalModel(records)
    fitted = perf_counter()
    latencies = []
    for word in _TERMS * 4:
        before = perf_counter()
        model.recall(word)
        latencies.append((perf_counter() - before) * 1000)
    return {
        "format": label,
        "batch_size": batch_size,
        "records": size,
        "bytes_after_mutation": path.stat().st_size,
        "inventory_ciphertext_bytes_sealed_for_appends": inventory_bytes,
        "largest_appended_inventory_ciphertext": largest_block,
        "create_s": opened - start,
        "append_s": written - opened,
        "open_s": authenticated - written,
        "decode_s": decoded - authenticated,
        "edit_get_forget_s": changed - decoded,
        "fit_s": fitted - changed,
        "median_recall_ms": statistics.median(latencies),
    }


def longitudinal(folder, count, sessions):
    """Exercise cumulative storage with withdrawals, feedback, replay, recovery and compaction."""
    path = folder / "longitudinal.vault"
    compacted = folder / "compacted.vault"
    password = "synthetic longitudinal password"
    locations = (
        "a quiet birch forest",
        "a busy harbour",
        "a ceramics workshop",
        "a pine forest after snowfall",
        "a sculpture garden",
        "a creek beside a gallery",
    )
    colors = ("#345528", "#81bdcf", "#a87d4c", "#e8edef", "#68a46c", "#7898a5")
    start = datetime(2026, 1, 1, tzinfo=UTC)
    expected = {}
    source_ids = []
    eligible = deque()
    open_times = []
    start_time = perf_counter()
    with Vault.create(path, password):
        pass
    for day in range(sessions):
        opening = perf_counter()
        with Vault.open(path, password) as vault:
            open_times.append(perf_counter() - opening)
            batch = []
            for i in range(day * count // sessions, (day + 1) * count // sessions):
                j = i % len(locations)
                record = observation(
                    f"Synthetic visit {i} to {locations[j]} with a sketchbook.",
                    modality="image" if i % 2 == 0 else "audio",
                    tags=["sketchbook", "field visit"],
                    occurred_at=(start + timedelta(days=day, seconds=i % 3600)).isoformat(),
                    uses=["recall", "create"],
                    features={"palette": [colors[j]]}
                    if i % 2 == 0
                    else {"duration_seconds": 2.0},
                    reaction=("positive", "neutral", "unspecified")[i % 3],
                )
                batch.append(record)
                if len(batch) == 128 or i + 1 == (day + 1) * count // sessions:
                    ids = vault.add_many(batch)
                    source_ids.extend(ids)
                    eligible.extend(ids)
                    expected.update(
                        (uid, {**row, "id": uid}) for uid, row in zip(ids, batch, strict=True)
                    )
                    batch.clear()
            # A daily preference crosses the newest and an old inventory page.
            a, b = (vault.get(uid) for uid in (eligible.popleft(), eligible.pop()))
            comparison = {
                "kind": "comparison",
                "uses": [],
                "references": [{"id": r["id"], "digest": "synthetic"} for r in (a, b)],
            }
            vote = vault.add_checked(comparison, expected=[a, b])
            editable = {key: val for key, val in a.items() if key != "id"}
            editable["uses"] = ["recall"]
            vault.replace(a["id"], editable, expected=a)
            expected[a["id"]] = {**editable, "id": a["id"]}
            try:
                vault.get(vote)
            except KeyError:
                pass
            else:
                raise AssertionError("Withdrawal left a dependent comparison.")
            assert vault.forget(b["id"])
            del expected[b["id"]]
            marker = {"description": f"Synthetic owner diary, day {day}.", "uses": ["recall"]}
            key = hashlib.sha256(f"day/{day}".encode()).hexdigest()
            uid, created = vault.add_once(marker, ingest_key=key)
            assert created
            expected[uid] = {**marker, "id": uid}
            assert vault.add_once(marker, ingest_key=key) == (uid, False)
    with Vault.open(path, password) as vault:
        assert vault.records() == list(expected.values())
        vault.migrate(compacted)
    with Vault.open(compacted, password) as vault:
        assert vault.records() == list(expected.values())
    for saved in (path, compacted):
        raw = saved.read_bytes()
        assert b"Synthetic visit" not in raw and b"sketchbook" not in raw
        assert source_ids[0].encode() not in raw and bytes.fromhex(key) not in raw
    return {
        "source_records_appended": count,
        "sessions_reopened": sessions,
        "source_corrections": sessions,
        "cascade_checks": sessions,
        "source_deletions": sessions,
        "duplicate_replays_rejected": sessions,
        "records_verified_in_order_after_reopen_and_compaction": len(expected),
        "plaintext_sentinel_checks": "passed",
        "total_s": perf_counter() - start_time,
        "first_open_s": open_times[0],
        "last_open_s": open_times[-1],
        "final_bytes": path.stat().st_size,
        "compacted_bytes": compacted.stat().st_size,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--history-records",
        type=int,
        default=0,
        help="also simulate repeated review, feedback and withdrawal across sessions",
    )
    parser.add_argument("--sessions", type=int, default=16)
    parser.add_argument(
        "--compare-v1",
        action="store_true",
        help="also run the published 0.1 writer with one record per transaction",
    )
    args = parser.parse_args()
    if min(args.sizes) < 1 or len(set(args.sizes)) != len(args.sizes) or args.batch_size < 1:
        parser.error("Choose distinct positive record counts and a positive batch size.")
    if (
        args.sessions < 1
        or args.history_records < 0
        or (args.history_records and args.history_records < args.sessions * 3)
    ):
        parser.error("Choose at least three longitudinal records per session.")
    with tempfile.TemporaryDirectory() as folder_name:
        folder = Path(folder_name)
        implementations = [("segmented", Vault, args.batch_size)]
        report = {"os": platform.system(), "python": platform.python_version()}
        if args.compare_v1:
            legacy, digest = released_vault(folder)
            implementations.insert(0, ("released-0.1", legacy, 1))
            report["baseline"] = {"commit": _RELEASE, "vault_file_sha256": digest}
        report["measurements"] = [
            benchmark(n, folder, vt, label, batch)
            for n in args.sizes
            for label, vt, batch in implementations
        ]
        if args.history_records:
            report["longitudinal"] = longitudinal(folder, args.history_records, args.sessions)
        print(json.dumps(report, indent=2))
