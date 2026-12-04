"""Measure the local vault and model with reproducible synthetic experiences."""

import argparse
import json
import platform
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

from aitwin.capture import observation
from aitwin.model import PersonalModel
from aitwin.vault import Vault


def benchmark(size, folder):
    path = folder / f"{size}.vault"
    terms = ["forest", "harbour", "gallery", "park", "campus", "workshop"]
    start = perf_counter()
    with Vault.create(path, "synthetic scale measurement") as vault:
        opened = perf_counter()
        for i in range(size):
            vault.add(
                observation(
                    f"Observation {i} in the {terms[i % len(terms)]}.",
                    occurred_at="2026-01-01T12:00:00+00:00",
                    uses=["recall", "create"],
                    reaction="positive" if i % 5 == 0 else "unspecified",
                )
            )
    written = perf_counter()
    with Vault.open(path, "synthetic scale measurement") as vault:
        authenticated = perf_counter()
        records = vault.records()
    read = perf_counter()
    model = PersonalModel(records)
    fitted = perf_counter()
    latencies = []
    for word in terms * 4:
        before = perf_counter()
        model.recall(word)
        latencies.append((perf_counter() - before) * 1000)
    return {
        "records": size,
        "bytes": path.stat().st_size,
        "create_s": opened - start,
        "append_s": written - opened,
        "open_s": authenticated - written,
        "decode_s": read - authenticated,
        "fit_s": fitted - read,
        "median_recall_ms": statistics.median(latencies),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000])
    args = parser.parse_args()
    if min(args.sizes) < 1 or len(set(args.sizes)) != len(args.sizes):
        parser.error("Choose distinct positive record counts.")
    with tempfile.TemporaryDirectory() as folder:
        print(
            json.dumps(
                {
                    "os": platform.system(),
                    "python": platform.python_version(),
                    "measurements": [benchmark(n, Path(folder)) for n in args.sizes],
                },
                indent=2,
            )
        )
