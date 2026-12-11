"""Compare warmed image-brief selection against the v0.5.0 model on matching observations."""

import importlib.util
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from aitwin.capture import observation
from aitwin.model import PersonalModel


def baseline(folder):
    root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "v0.5.0^{commit}"], text=True
    ).strip()
    path = folder / "published_model.py"
    path.write_bytes(
        subprocess.check_output(
            ["git", "-C", str(root), "show", f"{revision}:src/aitwin/model.py"]
        )
    )
    spec = importlib.util.spec_from_file_location("aitwin._published_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PersonalModel, revision


def measure(models, count, negatives, samples=3):
    rows = [
        {
            "id": f"{i:06}",
            **observation(
                f"Bridge with marker {i % 17}.",
                occurred_at="2026-01-01T10:00:00Z",
                uses=["recall", "create"],
                reaction="negative" if i >= count - negatives else "unspecified",
            ),
        }
        for i in range(count)
    ]
    trials = {name: [] for name in models}
    fitted = {name: cls(rows) for name, cls in models.items()}
    reference = fitted["v0.5.0"].brief("bridge", limit=3)
    assert fitted["current"].brief("bridge", limit=3) == reference
    for index in range(samples):
        order = list(fitted)
        if index % 2:
            order.reverse()
        for name in order:
            start = perf_counter_ns()
            result = fitted[name].brief("bridge", limit=3)
            trials[name].append((perf_counter_ns() - start) / 1_000_000)
            assert result == reference
    return {
        "matching_observations": count,
        "negative_reactions": negatives,
        "raw_ms": trials,
        "median_ms": {name: median(values) for name, values in trials.items()},
        "returned_briefs_equal": True,
    }


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        old, revision = baseline(Path(directory))
        models = {"v0.5.0": old, "current": PersonalModel}
        cases = [
            measure(models, n, negatives)
            for n, negatives in [(8192, 0), (32768, 0), (32768, 1), (32768, 1024)]
        ]
    print(
        json.dumps(
            {
                "os": platform.system(),
                "python": platform.python_version(),
                "numpy": version("numpy"),
                "scikit_learn": version("scikit-learn"),
                "v0.5.0_commit": revision,
                "mode": "lexical",
                "scope": "Three warmed calls per case. Vault opening and fitting are excluded.",
                "cases": cases,
            },
            indent=2,
        )
    )
