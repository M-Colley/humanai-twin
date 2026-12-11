"""Check local owner release and credential-free facilitator publication."""

import importlib
import json
from itertools import combinations
from pathlib import Path

import pytest
from PIL import Image

from aitwin import authoring_session
from aitwin.authoring_packet import read_packet
from aitwin.authoring_protocol import CSI_FACTORS
from aitwin.images import generated_png_bytes
from aitwin.vault import Vault


@pytest.fixture(scope="function")
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("study_authoring")


def owner(tmp_path, index, approved):
    source = tmp_path / f"owner-{index}.vault"
    journal = tmp_path / f"study-{index}.vault"
    with Vault.create(source, "owner") as vault, Vault.create(journal, "journal") as records:
        session = authoring_session.AuthoringSession.prepare(
            vault,
            records,
            briefs=["Design an entrance.", "Design a path."],
            retrieval_cues=["gate", "path"],
            context="illustrating visits",
            index=index,
            seed=123,
            duration_seconds=300,
            attempt_limit=2,
            size=64,
            limit=2,
            apparatus="tests",
        )
        for period in (1, 2):
            session.start()
            session.render(f"private authored text {period}", apparatus="tests")
            session.finish(1, intention=f"private intention {period}")
            session.survey(intention_fit=3 + period)
        pairs = [(left, right, left) for left, right in combinations(CSI_FACTORS, 2)]
        ratings = {factor: [5, 5] for factor in CSI_FACTORS}
        session.record_csi(pairs, ratings, ratings)
        session.consent(approved)
    return ("--source", str(source), "--journal", str(journal))


@pytest.fixture
def render_and_unlock(study, monkeypatch):
    with Image.new("RGB", (64, 64), "blue") as image:
        png = generated_png_bytes(image)
    monkeypatch.setattr(
        authoring_session,
        "render_attempt",
        lambda *a, **kw: (png, {"trace": "private inference provenance"}),
    )
    monkeypatch.setattr(
        study.getpass, "getpass", lambda prompt: "owner" if "Owner" in prompt else "journal"
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_owner_contributions_to_blinded_judging_and_decode_without_credentials(
    study, tmp_path, monkeypatch, render_and_unlock
):
    one = owner(tmp_path, 7, [2])
    two = owner(tmp_path, 8, [1, 2])
    first, key1 = tmp_path / "first.zip", tmp_path / "first.json"
    second, key2 = tmp_path / "second.zip", tmp_path / "second.json"
    assert study.main(["release", *one, str(first), str(key1)]) == 0
    assert study.main(["release", *two, str(second), str(key2)]) == 0
    key_rows = [*read_json(key1)["items"], *read_json(key2)["items"]]
    assert {(row["allocation_index"], row["period"]) for row in key_rows} == {
        (7, 2),
        (8, 1),
        (8, 2),
    }
    assert {row["survey"]["intention_fit"] for row in key_rows} == {4, 5}
    assert {row["survey"]["csi"] for row in key_rows} == {50}
    public_bytes = first.read_bytes() + second.read_bytes()
    private_keys = key1.read_bytes() + key2.read_bytes()
    for forbidden in (
        b"private authored",
        b"private intention",
        b"private inference",
        b"csi_ratings",
        b"csi_pairs",
    ):
        assert forbidden not in public_bytes + private_keys
    for private in (b"allocation_index", b"condition", b"attempts_used", b"survey"):
        assert private not in public_bytes

    def no_access(*args, **kwargs):
        pytest.fail("Facilitator publication attempted to open an owner's vault.")

    monkeypatch.setattr(study, "_open_session", no_access)
    monkeypatch.setattr(study.getpass, "getpass", no_access)
    judge, ratings, decoded = (
        tmp_path / "judge.zip",
        tmp_path / "ratings.json",
        tmp_path / "decoded.json",
    )
    assert study.main(["pack", str(judge), str(second), str(first)]) == 0
    packet = read_packet(judge)
    assert packet == read_packet(first) | read_packet(second)
    assert list(packet) == sorted(packet)
    rows = [
        {"artifact": uid, "sha256": image["sha256"], "creativity": score}
        for score, (uid, image) in enumerate(packet.items(), start=4)
    ]
    ratings.write_text(json.dumps(rows), encoding="utf-8")
    args = ["decode", str(judge), str(ratings), str(decoded), str(key1), str(key2)]
    assert study.main(args) == 0
    decoded_rows = {row["artifact"]: row for row in read_json(decoded)}
    assert decoded_rows == {
        row["artifact"]: row | {"creativity": score["creativity"]}
        for row, score in zip(sorted(key_rows, key=lambda x: x["artifact"]), rows, strict=True)
    }


def test_release_rolls_back_second_write_and_refuses_aliased_output(
    study, tmp_path, render_and_unlock
):
    scope = owner(tmp_path, 12, [1])
    occupied = tmp_path / "existing.zip"
    occupied.write_bytes(b"keep these bytes")
    key = tmp_path / "private.json"
    assert study.main(["release", *scope, str(occupied), str(key)]) == 1
    assert occupied.read_bytes() == b"keep these bytes"
    assert not key.exists()
    assert study.main(["release", *scope, str(key), str(key)]) == 1
    assert not key.exists()


def test_release_requires_current_owner_approval(study, tmp_path, render_and_unlock):
    disallowed = owner(tmp_path, 16, [])
    stale = owner(tmp_path, 17, [1])
    with Vault.open(Path(stale[1]), "owner") as source:
        source.add({"description": "The owner changed their vault after approval."})
    packet, key = tmp_path / "contribute.zip", tmp_path / "facilitator.json"
    for scope in (disallowed, stale):
        assert study.main(["release", *scope, str(packet), str(key)]) == 1
        assert not packet.exists()
        assert not key.exists()


def test_decode_rejects_tampered_digest_and_nonminimal_key(study, tmp_path, render_and_unlock):
    scope = owner(tmp_path, 24, [1])
    contribution, key = tmp_path / "contribute.zip", tmp_path / "facilitator.json"
    assert study.main(["release", *scope, str(contribution), str(key)]) == 0
    ratings, decoded = tmp_path / "ratings.json", tmp_path / "decoded.json"
    released = read_json(key)
    uid, image = next(iter(read_packet(contribution).items()))
    ratings.write_text(
        json.dumps([{"artifact": uid, "sha256": image["sha256"], "creativity": 5}]),
        encoding="utf-8",
    )
    args = ["decode", str(contribution), str(ratings), str(decoded), str(key)]
    released["items"][0]["sha256"] = "0" * 64
    key.write_text(json.dumps(released), encoding="utf-8")
    assert study.main(args) == 1
    assert not decoded.exists()
    released["items"][0]["sha256"] = image["sha256"]
    released["items"][0]["survey"]["csi_ratings"] = {}
    key.write_text(json.dumps(released), encoding="utf-8")
    assert study.main(args) == 1
    assert not decoded.exists()
