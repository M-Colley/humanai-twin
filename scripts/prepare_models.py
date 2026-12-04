"""Prepare verified optional HumanAI Twin model files with Python's standard library."""

import argparse
import hashlib
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

HF = "https://huggingface.co"
RAW = "https://raw.githubusercontent.com"
VISION = f"{HF}/onnxmodelzoo/squeezenet1.1-7/resolve/61e525224ad479521059f4586bcacf50ad3627ca"
SEMANTIC = (
    f"{HF}/sentence-transformers/all-MiniLM-L6-v2/resolve/"
    "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
)
TINY = f"{HF}/hf-internal-testing/tiny-flux-pipe/resolve/a98bc4ec6a80c47c477ed22d7e81c79872d9c723"
VOSK = "vosk-model-small-en-us-0.15"
VOSK_ZIP = f"speech/{VOSK}.zip"

# Each entry contains its destination-relative filename, SHA256, and pinned source URL.
GROUPS = {
    "vision": [
        (
            "vision/squeezenet1.1-7.onnx",
            "1eeff551a67ae8d565ca33b572fc4b66e3ef357b0eb2863bb9ff47a918cc4088",
            f"{VISION}/squeezenet1.1-7.onnx",
        ),
        (
            "vision/synset.txt",
            "acf75ef0abe89694b19056e0796401068b459c457baa30335f240c7692857355",
            f"{RAW}/onnx/models/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/"
            "validated/vision/classification/synset.txt",
        ),
    ],
    "speech": [
        (
            VOSK_ZIP,
            "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498",
            f"https://alphacephei.com/vosk/models/{VOSK}.zip",
        ),
    ],
    "semantic": [
        (
            "semantic/onnx/model.onnx",
            "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
            f"{SEMANTIC}/onnx/model.onnx",
        ),
        (
            "semantic/tokenizer.json",
            "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
            f"{SEMANTIC}/tokenizer.json",
        ),
    ],
    "fixtures": [
        (
            "fixtures/dog.jpg",
            "f3f87bb8ab3c26c7ecfd3ac60421d7f32b0503d1d6c5baf8bac42ed93d86351a",
            f"{RAW}/pytorch/hub/c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5/images/dog.jpg",
        ),
        (
            "fixtures/test.wav",
            "dcfea5712c43a43ba7ae8083afb39d36993e5a69c46e88b68aaa72b65cb615bb",
            f"{RAW}/alphacep/vosk-api/3be6700ffe40f9af15c988f1dea247ad4d16ec76/"
            "python/example/test.wav",
        ),
    ],
}
TINY_FILES = {
    "model_index.json": "24946df21ff25e210486b5f6b14208983a90c9c73f8d48cfa724c0e4e03f7201",
    "scheduler/scheduler_config.json": "b129cebacf8f851867ec5c7c4d3f4bf787e232525a53becf4df5a72278a788d5",
    "text_encoder/config.json": "52af0a00bea1fd4d38f2c8ba7cc0e50fd8e12efd2a57df012b99cc761ba48d10",
    "text_encoder/model.safetensors": "103860291b96610a23d9dda96f6a3c4e6c6dd67e5984a0d5e7c8e62769ac6412",
    "text_encoder_2/config.json": "1a45a7fb46521b0236747a9d0b69f063602f05d11d7b38b1b33bdfa40937182b",
    "text_encoder_2/model.safetensors": "a3ff1d3d80459481c9847d35de9a618835224139a4de455b40fcfe6f8544193b",
    "tokenizer/merges.txt": "38e3006b0c2382dc853454c0643ce3d6f62544c7d6ded433d8d15dab639f0b5b",
    "tokenizer/special_tokens_map.json": "2cdb3b8331a60c92fc1e55a13e9fd61fd2293c5a51275fdcccd62b780052530e",
    "tokenizer/tokenizer_config.json": "0e11b3caec102d6fd483777ff4212fe48c8f3f002f9d6b2ea3f5e20adb0935f7",
    "tokenizer/vocab.json": "f27915ca8a787e651ea25684f581739403b46354a9a5be29a5afad0112d60d46",
    "tokenizer_2/special_tokens_map.json": "7a1985a994c41886db38c719d2a3d2f40606663cc19d7c5d6a85d349320e06d2",
    "tokenizer_2/tokenizer.json": "10954ade72cfc04a29f222c077fff3b00866361de525ba4a90adc5a413444c14",
    "tokenizer_2/tokenizer_config.json": "1fd2e8e0b62f7ae08f4129c2f50fa895b13be270c159722e1ccc76ace0ce1572",
    "transformer/config.json": "30e559143f2425deb1b8bc8c050c99046aa56e648bfc5dbfe23c21bd7b8cf5d7",
    "transformer/diffusion_pytorch_model.safetensors": "036c2fa14e67535577781e8c6a3a06c6b08eec68cd345f803a6f6a3490fad17b",
    "vae/config.json": "468de45ca8cf28b03b32822bb1678987ee76e5c69193df3a96862b8e4d1ebf1c",
    "vae/diffusion_pytorch_model.safetensors": "89cdd1f3bc35f3137b689abf8317887a7345517f55e0835c7c76a73dfcfba030",
}
GROUPS["tiny-flux"] = [
    (f"tiny-flux/{name}", digest, f"{TINY}/{name}") for name, digest in TINY_FILES.items()
]


def local_path(root, name):
    """Accept manifest paths and regular archive members inside the chosen directory."""
    path = root
    for part in name.split("/"):
        if (
            not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", part)
            or part.endswith(".")
            or re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", part, re.I)
        ):
            raise ValueError(f"Unexpected model path: {name!r}")
        path = path / part
        if path.resolve() != path or path.is_symlink():
            raise ValueError(f"Refusing a redirected model path: {path}")
    return path


def verified(path, expected):
    if not path.exists():
        return False
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA256 mismatch at {path} (got {actual}, expected {expected})")
    return True


def install(source, dest, digest):
    """Only publish a verified file. Leave an existing destination intact."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
        prepared = Path(stage) / "prepared"
        with prepared.open("xb") as output:
            shutil.copyfileobj(source, output)
        verified(prepared, digest)
        try:
            os.link(prepared, dest)
        except FileExistsError:
            verified(dest, digest)
        except OSError:
            # Some removable or network filesystems do not support hard links.
            try:
                handle = dest.open("xb")
            except FileExistsError:
                verified(dest, digest)
                return
            try:
                with handle, prepared.open("rb") as data:
                    shutil.copyfileobj(data, handle)
            except BaseException:
                dest.unlink()
                raise


def prepare_file(root, cache, offline, name, digest, url):
    dest = local_path(root, name)
    if verified(dest, digest):
        return dest
    if cache is not None:
        cached = local_path(cache, name)
        if verified(cached, digest):
            with cached.open("rb") as source:
                install(source, dest, digest)
            return dest
    if offline:
        raise ValueError(f"Verified file missing offline: {name}")
    print(f"Downloading {name}", flush=True)
    request = Request(url, headers={"User-Agent": "HumanAI-Twin/model-preparation"})
    with urlopen(request, timeout=90) as source:
        install(source, dest, digest)
    return dest


def unpack_speech(root, archive):
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            if member.is_dir():
                continue
            if not member.filename.startswith(VOSK + "/") or stat.S_ISLNK(
                member.external_attr >> 16
            ):
                raise ValueError(f"Unexpected Vosk archive member: {member.filename!r}")
            dest = local_path(root, "speech/" + member.filename)
            with bundle.open(member) as data:
                digest = hashlib.file_digest(data, "sha256").hexdigest()
            if not verified(dest, digest):
                with bundle.open(member) as data:
                    install(data, dest, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, required=True, help="directory to prepare")
    parser.add_argument("--cache", type=Path, help="read-only verified copy with the same layout")
    parser.add_argument("--offline", action="store_true", help="use only existing local files")
    parser.add_argument("groups", nargs="+", choices=list(GROUPS))
    args = parser.parse_args()
    root = args.dest.expanduser().resolve()
    cache = args.cache.expanduser().resolve() if args.cache else None
    try:
        for group in dict.fromkeys(args.groups):
            for name, digest, url in GROUPS[group]:
                path = prepare_file(root, cache, args.offline, name, digest, url)
                if name == VOSK_ZIP:
                    unpack_speech(root, path)
            print(f"Verified {group} in {root / group}", flush=True)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"Model preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
