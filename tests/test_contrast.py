import argparse
import hashlib
import io
import json
import sys
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pytest
from PIL import Image

from aitwin import contrast, neural
from aitwin.capture import observation
from aitwin.preferences import comparison
from aitwin.vault import Vault, VaultError
from aitwin.visual_memory import GAZE_VISUAL_MEMORY, encode_visual
from aitwin.workflow import LiveTwin

OWNER = "private-owner-passphrase"
CUE = "print private-orchard-cue"
CONTEXT = "private-activity-for-orchard"


def arguments(output, *more, query=CUE):
    parser = argparse.ArgumentParser()
    contrast.add_arguments(parser)
    args = [
        "--output",
        str(output),
        "--context",
        CONTEXT,
        "--seed",
        "7",
        "--size",
        "64",
        "--limit",
        "2",
        *more,
    ]
    if query is not None:
        args.append(query)
    return parser.parse_args(args)


@pytest.fixture
def owner(tmp_path):
    path = tmp_path / "owner.vault"
    y, x = np.indices((64, 64))
    with Vault.create(path, OWNER) as vault:
        ids = []
        for axis in (x, y):
            pixels = np.uint8(axis // 4 % 2 * 255)
            features = {"visual_memory": encode_visual(Image.fromarray(pixels))}
            ids.append(
                vault.add(observation("private-orchard-cue", uses=["create"], features=features))
            )
        yield vault, path, ids


def teach(vault, ids):
    offer = LiveTwin(vault).current().assist(CUE, CONTEXT, visual=True, limit=2)
    return comparison(vault, offer, ids[0])


@pytest.mark.parametrize("swap", [0, 1])
def test_private_key_matches_neutral_packet(owner, tmp_path, monkeypatch, swap):
    vault, _, ids = owner
    decision = teach(vault, ids)
    before = vault.revision()
    calls = []

    def draw(upper_bound):
        calls.append(upper_bound)
        return swap

    monkeypatch.setattr(contrast.secrets, "randbelow", draw)
    base_render = contrast.render_visual

    def private_metadata(*args, **kwargs):
        image, trace = base_render(*args, **kwargs)
        image.info.update({"icc_profile": CUE.encode(), "private_label": decision})
        return image, trace

    monkeypatch.setattr(contrast, "render_visual", private_metadata)
    path = tmp_path / "pair.zip"
    result = contrast.run(arguments(path), vault)
    assert calls == [2]
    assert before == result["revision"] == vault.revision()
    assert result["context"] == CONTEXT and result["query"] == CUE
    assert result["seed"] == 7 and result["size"] == 64 and result["limit"] == 2
    assert json.loads(json.dumps(result, allow_nan=False))["revision"] == before
    conditions = ["personal", "baseline"] if swap else ["baseline", "personal"]
    seen = {}
    with ZipFile(path) as packet:
        assert packet.namelist() == ["A.png", "B.png"]
        assert packet.comment == result["trial_id"].encode("ascii")
        assert (
            len(packet.comment) == 32
            and bytes.fromhex(result["trial_id"]).hex() == result["trial_id"]
        )
        for member, condition in zip(packet.infolist(), conditions, strict=True):
            assert member.date_time == (1980, 1, 1, 0, 0, 0)
            assert member.compress_type == ZIP_STORED and member.extra == member.comment == b""
            data = packet.read(member)
            arm = result["images"][member.filename]
            assert arm["condition"] == condition
            assert arm["sha256"] == hashlib.sha256(data).hexdigest()
            assert set(arm["evidence_ids"]) == set(ids) == set(arm["weights"])
            assert arm["generation"]["weights"] == pytest.approx(arm["weights"])
            assert arm["generation"]["evidence_ids"] == arm["evidence_ids"]
            influences = {f["comparison_id"] for hit in arm["ranking"] for f in hit["feedback"]}
            assert influences == ({decision} if condition == "personal" else set())
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                assert image.format == "PNG" and image.size == (64, 64)
                assert image.info == {"Description": "Generated scene from HumanAI Twin"}
            seen[condition] = arm
    assert seen["personal"]["weights"][ids[0]] > seen["baseline"]["weights"][ids[0]]
    assert seen["personal"]["sha256"] != seen["baseline"]["sha256"]
    for private in (CUE, CONTEXT, decision, *ids, "personal", "baseline"):
        assert private.encode() not in path.read_bytes()


def test_equal_images_and_stderr_prompt(owner, tmp_path, monkeypatch, capsys):
    vault, _, _ = owner
    monkeypatch.setattr(sys, "stdin", io.StringIO(CUE + "\n"))
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    monkeypatch.setattr(contrast.secrets, "randbelow", lambda _bound: 0)
    result = contrast.run(arguments(first, query=None), vault)
    recorded = capsys.readouterr()
    assert recorded.out == "" and "cue" in recorded.err.casefold()
    assert result["images"]["A.png"]["sha256"] == result["images"]["B.png"]["sha256"]
    monkeypatch.setattr(contrast.secrets, "randbelow", lambda _bound: 1)
    other = contrast.run(arguments(second), vault)
    assert result["images"]["A.png"]["condition"] != other["images"]["A.png"]["condition"]
    assert result["trial_id"] != other["trial_id"]
    with ZipFile(first) as a, ZipFile(second) as b:
        assert a.comment != b.comment
        assert [a.read(name) for name in a.namelist()] == [b.read(name) for name in b.namelist()]


def test_gaze_comparison_keeps_the_neural_prompt_sources_and_weights_fixed(
    owner, tmp_path, monkeypatch
):
    vault, _, ids = owner
    y, x = np.indices((64, 64))
    for uid, axis, brightness in zip(ids, (y, x), (238, 170), strict=True):
        record = vault.get(uid)
        record["features"][GAZE_VISUAL_MEMORY] = encode_visual(
            Image.fromarray(np.uint8(axis // 4 % 2 * brightness))
        )
        vault.replace(uid, {k: v for k, v in record.items() if k != "id"})
    teach(vault, ids)
    revision, before = vault.records_with_revision()
    renders = []

    class LocalRenderer:
        def __init__(self, folder, *, device):
            assert folder == tmp_path and device == "cpu"
            assert not renders

        def generate(self, brief, records, **settings):
            assert all(GAZE_VISUAL_MEMORY not in row["features"] for row in records)
            image, guide, evidence, prompt = neural._conditions(brief, records, **settings)
            renders.append((evidence, prompt, settings))
            return image, {"model": "test local model", "guide": guide}

    monkeypatch.setattr(neural, "KleinRenderer", LocalRenderer)
    path = tmp_path / "pair.zip"
    key = contrast.run(arguments(path, "--factor", "gaze", "--klein-model", str(tmp_path)), vault)

    assert len(renders) == 2 and renders[0] == renders[1]
    assert len(renders[0][0]) == 2 and set(renders[0][0]) == set(ids)
    assert (key["factor"], key["selection"]) == ("gaze", "whole-frame relevance")
    assert key["revision"] == revision and vault.records_with_revision() == (revision, before)
    first, second = key["images"].values()
    assert {first["condition"], second["condition"]} == {"whole_frame", "gaze_region"}
    assert first["evidence_ids"] == second["evidence_ids"]
    assert first["weights"] == second["weights"]
    assert first["ranking"] == second["ranking"]
    assert all(not row["feedback"] for row in first["ranking"])
    assert first["sha256"] != second["sha256"]


def test_key_file_cli_retry_preserves_original_key_and_packet(
    owner, tmp_path, monkeypatch, capsys
):
    from aitwin.cli import main

    _, database, _ = owner
    packet_path = tmp_path / "pair.zip"
    key_path = tmp_path / "facilitator.json"

    def invoke(output, *extra):
        monkeypatch.setattr(sys, "stdin", io.StringIO(OWNER + "\n"))
        status = main(
            [
                "--password-stdin",
                "--vault",
                str(database),
                "contrast",
                CUE,
                "--context",
                CONTEXT,
                "--size",
                "64",
                "--output",
                str(output),
                *extra,
            ]
        )
        return status, capsys.readouterr()

    key_option = ("--key-file", str(key_path))
    status, capture = invoke(packet_path, *key_option)
    assert status == 0
    key_bytes, packet_bytes = key_path.read_bytes(), packet_path.read_bytes()
    key = json.loads(key_bytes)
    assert json.loads(capture.out) == {"trial_id": key["trial_id"], "status": "saved"}
    assert key["query"] == CUE and key["context"] == CONTEXT
    with ZipFile(io.BytesIO(packet_bytes)) as packet:
        assert packet.comment == key["trial_id"].encode("ascii")
        for name in packet.namelist():
            assert hashlib.sha256(packet.read(name)).hexdigest() == key["images"][name]["sha256"]

    default_packet = tmp_path / "default.zip"
    status, capture = invoke(default_packet)
    assert status == 0
    stdout_key = json.loads(capture.out)
    assert set(stdout_key) == set(key) and stdout_key["query"] == CUE
    with ZipFile(default_packet) as packet:
        assert packet.comment == stdout_key["trial_id"].encode("ascii")

    def unexpected_render(*args, **kwargs):
        pytest.fail("retried export reached source selection")

    monkeypatch.setattr(contrast, "paired_creation", unexpected_render)
    fresh_packet = tmp_path / "another.zip"
    fresh_key = tmp_path / "another.json"
    for destination, private_path in (
        (packet_path, key_path),
        (fresh_packet, key_path),
        (packet_path, fresh_key),
    ):
        status, capture = invoke(destination, "--key-file", str(private_path))
        assert status == 1 and capture.out == "" and capture.err
        assert packet_path.read_bytes() == packet_bytes and key_path.read_bytes() == key_bytes
        assert not fresh_packet.exists() and not fresh_key.exists()


def test_key_file_rejects_resolved_packet_alias_before_render(owner, tmp_path, monkeypatch):
    vault, _, _ = owner
    path = tmp_path / "pair.zip"
    directory = tmp_path / "study"
    directory.mkdir()
    alias = directory / ".." / path.name
    monkeypatch.setattr(contrast, "paired_creation", lambda *a, **kw: pytest.fail("rendered"))
    with pytest.raises(ValueError, match="separate paths"):
        contrast.run(arguments(path, "--key-file", str(alias)), vault)
    assert not path.exists()


@pytest.mark.parametrize("event", ["withdraw", "fail", "destination_race"])
def test_second_render_interrupted_never_publishes_partial_pair(
    owner, tmp_path, monkeypatch, event
):
    vault, database, ids = owner
    path = tmp_path / "pair.zip"
    key = tmp_path / "key.json"
    options = arguments(path, "--key-file", str(key))
    calls = []
    base_render = contrast.render_visual

    def interrupt(*args, **kwargs):
        assert not path.exists() and not key.exists()
        calls.append(kwargs["seed"])
        if len(calls) == 2:
            if event == "withdraw":
                with Vault.open(database, OWNER) as second:
                    assert second.forget(ids[0])
            elif event == "destination_race":
                path.write_bytes(b"earlier writer")
            else:
                raise ValueError("fixture model failure")
        return base_render(*args, **kwargs)

    monkeypatch.setattr(contrast, "render_visual", interrupt)
    error = {"withdraw": VaultError, "fail": ValueError, "destination_race": FileExistsError}
    with pytest.raises(error[event]):
        contrast.run(options, vault)
    assert calls == [7, 7]
    assert not key.exists()
    if event == "destination_race":
        assert path.read_bytes() == b"earlier writer"
        with pytest.raises(FileExistsError):
            contrast.run(options, vault)
        assert calls == [7, 7]
    else:
        assert not path.exists()
    assert set(tmp_path.iterdir()) == ({database, path} if path.exists() else {database})


def test_neural_arms_share_one_renderer_and_snapshot(owner, tmp_path, monkeypatch):
    vault, _, ids = owner
    teach(vault, ids)
    loads, calls = [], []

    class Probe:
        def __init__(self, model_dir, *, device):
            loads.append((model_dir, device))

        def generate(self, brief, records, *, weights, seed, size):
            calls.append((self, records, brief["query"], seed, size))
            return Image.new("RGB", (size, size)), {
                "model": "fixture",
                "weights": weights,
                "evidence_ids": brief["evidence_ids"],
            }

    monkeypatch.setattr("aitwin.neural.KleinRenderer", Probe)
    model = tmp_path / "klein"
    args = arguments(tmp_path / "pair.zip", "--klein-model", str(model), "--device", "cuda")
    result = contrast.run(args, vault)
    assert loads == [(model, "cuda")] and len(calls) == 2
    assert calls[0][0] is calls[1][0] and calls[0][1] is calls[1][1]
    assert calls[0][2:] == calls[1][2:] == (CUE, 7, 64)
    assert result["renderer"] == "fixture" and result["device"] == "cuda"


def test_cli_rechecks_before_printing_private_key(owner, tmp_path, monkeypatch, capsys):
    from aitwin.cli import main

    _, database, ids = owner
    output = tmp_path / "pair.zip"
    real_run = contrast.run

    def withdraw_after_authorized_export(args, vault):
        result = real_run(args, vault)
        assert output.is_file()
        with Vault.open(database, OWNER) as other:
            assert other.forget(ids[0])
        return result

    monkeypatch.setattr(contrast, "run", withdraw_after_authorized_export)
    monkeypatch.setattr(sys, "stdin", io.StringIO(OWNER + "\n"))
    code = main(
        [
            "--password-stdin",
            "--vault",
            str(database),
            "contrast",
            CUE,
            "--context",
            CONTEXT,
            "--size",
            "64",
            "--output",
            str(output),
        ]
    )
    capture = capsys.readouterr()
    assert code == 1 and "changed" in capture.err
    assert capture.out == "" and CUE not in capture.err and ids[0] not in capture.err
