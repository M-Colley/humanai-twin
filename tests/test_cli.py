import io
import json
import subprocess
import sys

from PIL import Image

from aitwin.capture import observation
from aitwin.cli import main


def test_notes_work_without_importing_scikit_learn(tmp_path):
    path = tmp_path / "inventory.vault"
    # A fresh interpreter also catches imports during command registration.
    entry = (
        "import sys; sys.modules['sklearn'] = None; from aitwin.cli import main; sys.exit(main())"
    )

    def run(*args):
        result = subprocess.run(
            [sys.executable, "-c", entry, "--vault", path, "--password-stdin", *args],
            input="synthetic passphrase\n",
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    assert "aitwin note" in run("note", "--help")
    run("init")
    tally = "On hand 16 restocked 8"
    saved = json.loads(run("note", tally, "--tag", "stock-count", "--use", "recall"))
    row = json.loads(run("show", saved["id"]))
    assert row["description"] == tally
    assert row["tags"] == ["stock-count"]
    assert row["uses"] == ["recall"]


def test_owner_workflow(tmp_path, monkeypatch, capsys):
    path = tmp_path / "local.vault"

    def run(*args, stdin=""):
        monkeypatch.setattr("sys.stdin", io.StringIO("synthetic-test\n" + stdin))
        result = main(["--password-stdin", "--vault", str(path), *args])
        return result, capsys.readouterr()

    assert run("init")[0] == 0
    result, output = run(
        "note",
        "The pine forest by the stream.",
        "--tag",
        "pine",
        "--use",
        "recall",
        "--use",
        "create",
    )
    assert result == 0
    uid = json.loads(output.out)["id"]
    assert json.loads(run("recall", "forest")[1].out)[0]["id"] == uid
    out = tmp_path / "generated.png"
    assert run("draw", "forest stream", "--output", str(out))[0] == 0
    with Image.open(out) as image:
        assert image.format == "PNG"
        assert image.info == {"Description": "Generated scene from HumanAI Twin"}
    assert run("edit", uid, "--use", "recall")[0] == 0
    assert json.loads(run("brief", "forest")[1].out)["evidence_ids"] == []
    assert run("backup", str(tmp_path / "portable.vault"))[0] == 0
    assert run("forget", uid)[0] == 0
    assert json.loads(run("list")[1].out) == []
    assert run("forget", uid)[0] == 1


def test_capture_review_can_decline(tmp_path, monkeypatch):
    from aitwin.vault import Vault

    path = tmp_path / "test.vault"
    with Vault.create(path, "credible synthetic password"):
        pass
    photo = tmp_path / "image.png"
    Image.new("RGB", (2, 2), "red").save(photo)
    monkeypatch.setattr("sys.stdin", io.StringIO("credible synthetic password\nn\n"))
    assert main(["--password-stdin", "--vault", str(path), "capture", "--image", str(photo)]) == 0
    with Vault.open(path, "credible synthetic password") as vault:
        assert vault.records() == []


def test_cli_removes_saved_gaze_region_alongside_sound_without_removing_full_frame(
    tmp_path, monkeypatch
):
    from aitwin.vault import Vault
    from aitwin.visual_memory import GAZE_VISUAL_MEMORY, encode_visual

    path = tmp_path / "owner.vault"
    full = encode_visual(Image.new("RGB", (8, 8), "green"))
    with Vault.create(path, "owner") as vault:
        identifier = vault.add(
            observation(
                "Forest clearing",
                uses=["create"],
                features={
                    "visual_memory": full,
                    GAZE_VISUAL_MEMORY: encode_visual(Image.new("RGB", (8, 8), "blue")),
                    "audio_memory": {"version": 1, "bands": [0, 20, 0, 0, 0, 0]},
                },
            )
        )
    monkeypatch.setattr("sys.stdin", io.StringIO("owner\n"))
    assert (
        main(
            [
                "--password-stdin",
                "--vault",
                str(path),
                "edit",
                identifier,
                "--clear-gaze-memory",
                "--clear-audio-memory",
            ]
        )
        == 0
    )
    with Vault.open(path, "owner") as vault:
        row = vault.get(identifier)
        assert row["features"] == {"visual_memory": full}
        assert row["uses"] == ["create"]


def test_recall_and_journey_cli_keep_host_clock_estimates_out_of_historical_fit(
    tmp_path, monkeypatch, capsys
):
    from aitwin.vault import Vault

    path = tmp_path / "clock.vault"
    with Vault.create(path, "synthetic-test") as vault:
        uid = vault.add(
            observation(
                "forest stream",
                modality="episode",
                encoder="aria-rgb-mic+owner",
                occurred_at="2026-01-01T12:00:00Z",
                uses=["recall"],
                features={
                    "aria_wall_time_basis": "first_rgb_host_receipt",
                    "aria_coverage_us": 100_000,
                },
            )
        )

    def run(*args):
        monkeypatch.setattr("sys.stdin", io.StringIO("synthetic-test\n"))
        assert main(["--password-stdin", "--vault", str(path), *args]) == 0
        return json.loads(capsys.readouterr().out)

    before = "2026-01-01T12:00:01Z"
    journey = ["journey", "forest", "--context", "field notes", "--purpose", "recall"]
    assert [row["id"] for row in run("recall", "forest")] == [uid]
    assert run(*journey)["assistance"]["evidence_ids"] == [uid]
    assert run("recall", "forest", "--before", before) == []
    assert run(*journey, "--before", before)["assistance"]["evidence_ids"] == []
