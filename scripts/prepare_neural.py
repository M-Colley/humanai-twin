"""Provision or verify an immutable local caption or diffusion checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "research/checkpoints.json"


def verify(folder, manifest):
    for name, expected in manifest["files"].items():
        path = folder / name
        length = path.stat().st_size
        if length != expected["bytes"]:
            raise ValueError(f"Unexpected byte count for {name}.")
        with path.open("rb") as stream:
            if "sha256" in expected:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                reference = expected["sha256"]
            else:
                # Git hashes small configuration files with the canonical blob header.
                hasher = hashlib.sha1(f"blob {length}\0".encode(), usedforsecurity=False)
                hasher.update(stream.read())
                digest, reference = hasher.hexdigest(), expected["git_blob_sha1"]
        if digest != reference:
            raise ValueError(f"Checkpoint digest mismatch for {name}.")
    return len(manifest["files"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", choices=["caption", "klein"])
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--verify-only", action="store_true", help="verify the local directory offline"
    )
    args = p.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))[args.checkpoint]
    if not args.verify_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            manifest["repo"],
            revision=manifest["revision"],
            local_dir=args.folder,
            allow_patterns=list(manifest["files"]),
        )
    count = verify(args.folder, manifest)
    print(f"Verified {count} files at {manifest['repo']} revision {manifest['revision']}.")


if __name__ == "__main__":
    main()
