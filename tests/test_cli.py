import io
import json

from PIL import Image

from aitwin.cli import main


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
