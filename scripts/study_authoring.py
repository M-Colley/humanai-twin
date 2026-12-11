"""Prepare, run, and score a blinded two-block local creative authoring study."""

import argparse
import getpass
import hashlib
import json
import platform
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

from aitwin.authoring_packet import match_ratings, merge_packets, pack_with_digests, read_packet
from aitwin.authoring_session import AuthoringSession
from aitwin.images import write_new, write_new_files
from aitwin.vault import Vault

_CONFIG_KEYS = {
    "briefs",
    "retrieval_cues",
    "context",
    "seed",
    "duration_seconds",
    "attempt_limit",
    "size",
    "limit",
}
_RELEASE_PROTOCOL = "humanai-authoring-release-v1"
_RELEASE_FIELDS = {
    "artifact",
    "sha256",
    "brief_index",
    "allocation_index",
    "period",
    "condition",
    "attempts_used",
    "survey",
}
_SURVEY_FIELDS = {"intention_fit", "csi"}
_MAX_JSON = 2 * 1024**2


def _unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("A study JSON file contains a duplicate field.")
    return value


def _read(path):
    with path.open("rb") as stream:
        raw = stream.read(_MAX_JSON + 1)
    if len(raw) > _MAX_JSON:
        raise ValueError("The study JSON file exceeds the size limit.")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_object)


def _json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _folder_identity(path):
    path = path.resolve(strict=True)
    files = sorted(
        item
        for item in path.rglob("*")
        if item.is_file()
        and not any(part.startswith(".") for part in item.relative_to(path).parts)
    )
    if not files:
        raise ValueError("Choose a directory containing local model files.")
    digest = hashlib.sha256()
    for item in files:
        digest.update(item.relative_to(path).as_posix().encode("utf-8") + b"\0")
        with item.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _apparatus(args):
    labels = ("numpy", "Pillow", "scipy", "scikit-learn")
    renderer = None
    state = {
        "runtime": platform.python_version(),
        "platform": [platform.system(), platform.machine()],
    }
    if args.semantic:
        labels += ("onnxruntime", "tokenizers")
        state["semantic"] = _folder_identity(args.semantic)
    if args.rehearsal:
        state["renderer"] = "procedural rehearsal"
    else:
        from aitwin.neural import KleinRenderer

        labels += ("diffusers", "torch", "transformers")
        state.update(renderer=_folder_identity(args.klein), device=args.device)
        renderer = KleinRenderer(args.klein, device=args.device)
    state["software"] = {name: version(name) for name in labels}
    fingerprint = hashlib.sha256(json.dumps(state, sort_keys=True).encode("utf-8")).hexdigest()
    return fingerprint, renderer


def _source_arguments(parser, *, create=False, render=False):
    parser.add_argument("--source", type=Path, required=True, help="participant's owner vault")
    parser.add_argument("--journal", type=Path, required=True, help="separate study vault")
    if create:
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument(
            "--index", type=int, required=True, help="private zero-based enrollment slot"
        )
    if render:
        mode = parser.add_mutually_exclusive_group(required=True)
        mode.add_argument("--klein", type=Path, help="local FLUX.2 Klein checkpoint directory")
        mode.add_argument(
            "--rehearsal", action="store_true", help="procedural software rehearsal"
        )
        parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
        parser.add_argument(
            "--semantic", type=Path, help="optional local semantic retrieval directory"
        )


@contextmanager
def _open_session(source_path, journal_path):
    if source_path.samefile(journal_path):
        raise ValueError("Choose separate encrypted owner and study vaults.")
    with Vault.open(source_path, getpass.getpass("Owner vault passphrase: ")) as source:
        with Vault.open(journal_path, getpass.getpass("Study vault passphrase: ")) as journal:
            yield AuthoringSession.open(source, journal)


def _prepare(args):
    config = _read(args.config)
    if not isinstance(config, dict) or config.keys() != _CONFIG_KEYS:
        raise ValueError("Supply the exact matched-authoring configuration fields.")
    apparatus, renderer = _apparatus(args)
    existing = args.journal.exists()
    if existing and args.source.samefile(args.journal):
        raise ValueError("Choose separate encrypted owner and study vaults.")
    with Vault.open(args.source, getpass.getpass("Owner vault passphrase: ")) as source:
        if existing:
            password = getpass.getpass("Empty study vault passphrase: ")
            journal = Vault.open(args.journal, password)
        else:
            password = getpass.getpass("New study vault passphrase: ")
            if password != getpass.getpass("Repeat new study vault passphrase: "):
                raise ValueError("The study vault passphrases differ.")
            journal = Vault.create(args.journal, password)
        with journal:
            session = AuthoringSession.prepare(
                source,
                journal,
                index=args.index,
                apparatus=apparatus,
                neural=renderer is not None,
                semantic_model=args.semantic,
                **config,
            )
            print(json.dumps({"readiness": session.readiness()}, indent=2))


def _release(args):
    if args.packet.resolve() == args.key.resolve():
        raise ValueError("Choose separate contribution ZIP and private key paths.")
    with (
        _open_session(args.source, args.journal) as session,
        session.approved_images(private=True) as images,
    ):
        if not images:
            raise ValueError("Choose which selected finals to release in your study window.")
        packet, digests = pack_with_digests(
            {name: image[name] for name in ("artifact", "brief", "png")} for image in images
        )
        rows = [
            {
                "artifact": image["artifact"],
                "sha256": digests[image["artifact"]],
                "brief_index": image["brief_index"],
                "allocation_index": image["allocation_index"],
                "period": image["period"],
                "condition": image["condition"],
                "attempts_used": image["attempts_used"],
                "survey": {name: image.get(name) for name in sorted(_SURVEY_FIELDS)},
            }
            for image in images
        ]
        key = {"protocol": _RELEASE_PROTOCOL, "items": rows}
        write_new_files(((args.key, _json_bytes(key)), (args.packet, packet)))


def _int_range(value, low, high):
    return type(value) is int and low <= value <= high


def _check_key_row(row, packet):
    if not isinstance(row, dict) or row.keys() != _RELEASE_FIELDS:
        raise ValueError("Unexpected fields in the private contribution key.")
    uid = row["artifact"]
    if not isinstance(uid, str) or uid not in packet or row["sha256"] != packet[uid]["sha256"]:
        raise ValueError("A private contribution key differs from the judge packet.")
    if (
        not _int_range(row["brief_index"], 0, 1)
        or not _int_range(row["allocation_index"], 0, 2**64 - 1)
        or not _int_range(row["period"], 1, 2)
        or row["condition"] not in ("feedback", "baseline")
        or not _int_range(row["attempts_used"], 1, 8)
    ):
        raise ValueError("Invalid private allocation or attempt count.")
    survey = row["survey"]
    if not isinstance(survey, dict) or survey.keys() != _SURVEY_FIELDS:
        raise ValueError("The private key needs only the summarized survey fields.")
    fit, csi = survey["intention_fit"], survey["csi"]
    if (fit is not None and not _int_range(fit, 1, 7)) or (
        csi is not None and (type(csi) not in (int, float) or not 0 <= csi <= 100)
    ):
        raise ValueError("Invalid intention fit or Creativity Support Index summary.")


def _decode(args):
    packet = read_packet(args.packet)
    ratings = _read(args.ratings)
    if not isinstance(ratings, list):
        raise ValueError("Supply a list of independent judge ratings.")
    scores = match_ratings(packet, ratings)
    exact = {}
    occupied = set()
    for path in args.keys:
        key = _read(path)
        if (
            not isinstance(key, dict)
            or key.keys() != {"protocol", "items"}
            or key["protocol"] != _RELEASE_PROTOCOL
            or not isinstance(key["items"], list)
            or not 1 <= len(key["items"]) <= 2
        ):
            raise ValueError("Supply a private contribution key from the owner release command.")
        for row in key["items"]:
            _check_key_row(row, packet)
        if len({row["allocation_index"] for row in key["items"]}) != 1:
            raise ValueError("One private contribution key belongs to one enrollment slot.")
        for row in key["items"]:
            uid = row["artifact"]
            slots = {
                (row["allocation_index"], name, row[name])
                for name in ("period", "brief_index", "condition")
            }
            if uid in exact or occupied & slots:
                raise ValueError(
                    "The private contribution keys repeat an artifact or allocation."
                )
            exact[uid] = row
            occupied.update(slots)
    if exact.keys() != packet.keys():
        raise ValueError("The private contribution keys must cover every judged artifact.")
    rows = [row | {"creativity": scores[uid]} for uid, row in sorted(exact.items())]
    write_new(args.output, _json_bytes(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    prepare = modes.add_parser("prepare", help="prepare a private matched allocation")
    _source_arguments(prepare, create=True, render=True)
    run = modes.add_parser("run", help="open or resume the participant authoring window")
    _source_arguments(run, render=True)
    csi = modes.add_parser("csi", help="record the published CSI ratings in a private journal")
    _source_arguments(csi)
    csi.add_argument("ratings", type=Path)
    release = modes.add_parser(
        "release", help="release the selected images from your owner vault"
    )
    _source_arguments(release)
    release.add_argument("packet", type=Path, help="new blinded owner contribution ZIP")
    release.add_argument("key", type=Path, help="new private facilitator key")
    pack = modes.add_parser("pack", help="assemble previously released owner contributions")
    pack.add_argument("packet", type=Path, help="new combined blinded judge ZIP")
    pack.add_argument("contributions", type=Path, nargs="+", help="released contribution ZIPs")
    judge = modes.add_parser("judge", help="record independent creativity ratings")
    judge.add_argument("packet", type=Path, help="blinded judge ZIP")
    judge.add_argument("ratings", type=Path, help="new complete judge ratings file")
    decode = modes.add_parser(
        "decode", help="join a judge rating set with private contribution keys"
    )
    decode.add_argument("packet", type=Path, help="combined blinded judge ZIP")
    decode.add_argument("ratings", type=Path, help="one complete blinded judge rating list")
    decode.add_argument("output", type=Path, help="new private condition-linked result file")
    decode.add_argument("keys", type=Path, nargs="+", help="private contribution keys")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            _prepare(args)
        elif args.command == "run":
            from aitwin.authoring_ui import run_authoring

            apparatus, renderer = _apparatus(args)
            with _open_session(args.source, args.journal) as session:
                session.warm_up(
                    apparatus=apparatus, renderer=renderer, semantic_model=args.semantic
                )
                run_authoring(
                    session, apparatus=apparatus, renderer=renderer, semantic_model=args.semantic
                )
        elif args.command == "csi":
            data = _read(args.ratings)
            if not isinstance(data, dict) or data.keys() != {
                "pairs",
                "first_ratings",
                "second_ratings",
            }:
                raise ValueError(
                    "Supply one factor-comparison list and both block rating fields."
                )
            with _open_session(args.source, args.journal) as session:
                session.record_csi(**data)
        elif args.command == "release":
            _release(args)
        elif args.command == "pack":
            write_new(args.packet, merge_packets(args.contributions))
        elif args.command == "judge":
            from aitwin.authoring_judge_ui import run_judging

            if not run_judging(args.packet, args.ratings):
                print("No complete judge ratings were saved.", file=sys.stderr)
                return 1
        else:
            _decode(args)
    except (BadZipFile, ImportError, OSError, RecursionError, RuntimeError, ValueError) as exc:
        print(f"Authoring study failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
