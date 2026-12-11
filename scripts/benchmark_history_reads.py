"""Compare current authenticated bulk reads with v0.9.0 on synthetic vaults."""

import argparse
import io
import json
import os
import platform
import sqlite3
import subprocess
import sys
import tracemalloc
from contextlib import redirect_stdout
from hashlib import sha256
from importlib.metadata import version
from inspect import getfile
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from benchmark_semantic_reopen import PASSWORD, ROOT, fixture, git

from aitwin.cli import main as cli
from aitwin.vault import Vault


def measure(path, trace):
    with Vault.open(path, PASSWORD) as vault:
        if trace:
            tracemalloc.start()
        started = perf_counter()
        revision, rows = vault.records_with_revision()
        read_ms = (perf_counter() - started) * 1000
        if trace:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return {"read_peak_python_bytes": peak}

    digest = sha256(json.dumps([revision, rows], ensure_ascii=False).encode()).hexdigest()
    del rows
    output = io.StringIO()
    sys.stdin = io.StringIO(PASSWORD + "\n")
    started = perf_counter()
    with redirect_stdout(output):
        status = cli(
            ["--vault", str(path), "--password-stdin", "recall", "forest stream", "--limit", "5"]
        )
    cli_ms = (perf_counter() - started) * 1000
    assert status == 0
    result = json.loads(output.getvalue())
    assert result
    return {"read_ms": read_ms, "cli_ms": cli_ms, "snapshot": digest, "recall": result}


def worker(source, path, trace=False):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(source), env.get("PYTHONPATH"))))
    measured = json.loads(
        subprocess.check_output(
            [sys.executable, __file__, "--worker", path, str(int(trace))], env=env
        )
    )
    assert Path(measured.pop("vault_module")) == source / "aitwin/vault.py"
    return measured


def compare(folder, implementations, size, repeats):
    path = folder / f"history-{size}.vault"
    fixture(path, size)
    timings = {name: [] for name in implementations}
    reference = None
    for trial in range(repeats):
        names = list(implementations)
        if trial % 2:
            names.reverse()
        for name in names:
            measured = worker(implementations[name], path)
            content = [measured.pop("snapshot"), measured.pop("recall")]
            if reference is None:
                reference = content
            assert content == reference
            timings[name].append({key: round(value, 3) for key, value in measured.items()})
    return {
        "observations": size,
        "ordered_records_and_recall_match": True,
        "runs": {
            name: {
                "trials": timings[name],
                "median": {
                    key: round(median(trial[key] for trial in timings[name]), 3)
                    for key in timings[name][0]
                },
                **worker(source, path, trace=True),
            }
            for name, source in implementations.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[32768, 65536])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        path, trace = args.worker
        result = measure(Path(path), bool(int(trace)))
        print(json.dumps({**result, "vault_module": str(Path(getfile(Vault)).resolve())}))
        return
    if min(args.sizes) < 8 or args.repeats < 1:
        parser.error("Use eight or more observations and at least one repeat.")
    with TemporaryDirectory() as scratch:
        folder = Path(scratch)
        archive = folder / "release.zip"
        baseline = git("rev-parse", "v0.9.0^{commit}")
        git("archive", "--format=zip", f"--output={archive}", baseline, "src/aitwin")
        with ZipFile(archive) as zipped:
            zipped.extractall(folder)
        implementations = {"v0.9.0": folder / "src", "source": ROOT / "src"}
        cases = [compare(folder, implementations, size, args.repeats) for size in args.sizes]
    print(
        json.dumps(
            {
                "baseline_revision": baseline,
                "source_revision": git("rev-parse", "HEAD"),
                "source_has_uncommitted_changes": bool(git("status", "--porcelain", "--", "src")),
                "os": platform.system(),
                "python": platform.python_version(),
                "sqlite": sqlite3.sqlite_version,
                "dependencies": {
                    name: version(name) for name in ("cryptography", "scikit-learn")
                },
                "cases": cases,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
