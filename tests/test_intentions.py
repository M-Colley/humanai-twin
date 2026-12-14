"""Owner controls over future cues using private, revocable examples."""

from datetime import UTC, datetime, timedelta

import pytest
from PIL import Image

from aitwin import intentions as api
from aitwin.capture import observation
from aitwin.history import select_history
from aitwin.sensory_cue import SensoryCue
from aitwin.vault import Vault
from aitwin.visual_memory import encode_visual

SECRET = "Return the borrowed sketchbook."
ENV = {"version": 1, "bands": [20, 0, 0, 0, 0, 0]}
OTHER = {"version": 1, "bands": [0, 0, 0, 0, 0, 20]}


def visual(colour="green"):
    with Image.new("RGB", (12, 12), colour) as im:
        return encode_visual(im)


def source(colour="green", audio=ENV, uses=("recall",)):
    return observation(
        "In the studio",
        modality="episode",
        features={"visual_memory": visual(colour), "audio_memory": audio},
        uses=uses,
    )


@pytest.fixture
def vault(tmp_path):
    with Vault.create(tmp_path / "memory", "synthetic example key") as v:
        yield v


def add(vault, targets, **kwargs):
    args = {"text": SECRET, "mode": "paired", "targets": targets, **kwargs}
    plan = api.plan(vault, **args)
    return api.save(vault, confirm=plan["preview_id"], **args)


def test_same_actor_two_visits_independent_permissions_and_no_raw_input(tmp_path):
    path = tmp_path / "v"
    with Vault.create(path, "private research") as v:
        a = v.add(source())
        reminder = add(v, [a])
        assert select_history(v.records()) == [v.get(a)]
        assert v.get(reminder)["uses"] == []
    assert SECRET.encode() not in path.read_bytes()
    with Vault.open(path, "private research") as v:
        snapshot = v.records()
        with_sight = SensoryCue(image=visual())
        for cue in [with_sight, SensoryCue(audio=ENV), SensoryCue(image=visual(), audio=OTHER)]:
            assert not api.check(v, cue)["matches"]
        reply = api.check(v, SensoryCue(image=visual(), audio=ENV))
        (match,) = reply["matches"]
        assert (match["id"], match["text"], match["source_id"]) == (reminder, SECRET, a)
        assert match["score"] == pytest.approx(1)
        assert snapshot == v.records()
        assert api.finish(v, reminder, revision=reply["revision"])
        assert v.records() == [v.get(a)]
        assert not api.check(v, SensoryCue(image=visual(), audio=ENV))["matches"]


def test_disambiguate_similar_situations_and_do_not_mix_parts(vault):
    a, b, c = vault.add_many([source(), source("red", OTHER), source()])
    blocked = add(vault, [a, b], avoid=[c])
    sound = add(vault, [a], mode="audio")
    sight = add(vault, [a], mode="image")
    watch = api.Watcher(vault)
    assert not watch.check_draft({})["matches"]
    assert not watch.check_draft({"features": {"visual_memory": {}}})["matches"]
    matches = watch.check_draft(source())["matches"]
    assert {row["id"] for row in matches} == {sound, sight}
    assert {r["id"] for r in watch.check_draft(source("red", ENV))["matches"]} == {sound}
    assert {r["id"] for r in watch.check_draft(source("red", OTHER))["matches"]} == {blocked}


def test_expiry_is_half_open_and_finishing_cannot_remove_a_source(vault):
    target = vault.add(source())
    deadline = datetime.now(UTC) + timedelta(hours=2)
    item = add(vault, [target], expires_at=deadline.isoformat())
    watch = api.Watcher(vault)
    assert watch.check_draft(source(), now=deadline - timedelta(microseconds=1))["matches"]
    assert not watch.check_draft(source(), now=deadline)["matches"]
    assert api.inventory(vault, now=deadline)["reminders"][0]["status"] == "expired"
    with pytest.raises(ValueError):
        api.finish(vault, target, revision=vault.revision())
    with pytest.raises(ValueError):
        api.finish(vault, item, revision=None)
    for expiry in ["2020-01-01T12:00:00Z", "2099-01-01", True, "tomorrow"]:
        with pytest.raises(ValueError):
            add(vault, [target], expires_at=expiry)


@pytest.mark.parametrize("reason", ["edit", "recall", "create", "forget"])
@pytest.mark.parametrize("counterexample", [True, False])
def test_source_change_removes_the_entire_rule(vault, counterexample, reason):
    a, b = vault.add_many(
        [source(uses=("recall", "create")), source("red", OTHER, uses=("recall", "create"))]
    )
    uid = add(vault, [a], avoid=[b])
    watch = api.Watcher(vault)
    assert watch.check_draft(source())["matches"][0]["id"] == uid
    changed = b if counterexample else a
    if reason == "edit":
        vault.replace(changed, source("blue"))
    elif reason == "forget":
        vault.forget(changed)
    else:
        vault.withdraw([changed], revision=vault.revision(), use=reason)
    with pytest.raises(ValueError):
        watch.check_draft(source())
    assert api.inventory(vault)["reminders"] == []
    with pytest.raises(KeyError):
        vault.get(uid)


def test_confirmation_binds_scope_revision_and_message(vault):
    a, b = vault.add_many([source(), source("red")])
    opts = dict(targets=[a], mode="image", text=SECRET)
    preview = api.plan(vault, **opts)
    for adjustment in [
        dict(avoid=[b]),
        dict(targets=[b]),
        dict(mode="audio"),
        dict(text="A changed task"),
    ]:
        with pytest.raises(ValueError):
            api.save(vault, **(opts | adjustment), confirm=preview["preview_id"])
    vault.add(source())
    with pytest.raises(ValueError):
        api.save(vault, **opts, confirm=preview["preview_id"])
    assert api.inventory(vault)["reminders"] == []


def test_each_source_requires_consent_and_the_chosen_modality(vault):
    a, b, invalid = vault.add_many(
        [source(), source(uses=("create",)), observation("No sound", uses=["recall"])]
    )
    for targets, avoid in [
        (a, []),
        ([], []),
        ([a], [a]),
        ([b], []),
        ([a], [b]),
        ([invalid], []),
        ([a], [invalid]),
        ([a, a], []),
    ]:
        with pytest.raises(ValueError):
            add(vault, targets, avoid=avoid)
    for text in ["", None, "word\x1b[2J", "x" * 501]:
        with pytest.raises(ValueError):
            add(vault, [a], text=text)


def test_counterexample_edit_respects_previous_decision_and_rebinds_sources(vault):
    a, b, c = vault.add_many([source(), source("red"), source("red")])
    task = add(vault, [a, b])
    old = api.Watcher(vault)
    assert old.check_draft(source("red"))["matches"]
    args = dict(text=SECRET, mode="paired", targets=[a, b], avoid=[c], replace_id=task)
    preview = api.plan(vault, **args)
    assert preview["suppressed_targets"] == [b]
    assert preview["replace_id"] == task
    with pytest.raises(ValueError):
        api.save(vault, confirm=preview["preview_id"], **(args | dict(replace_id=None)))
    with pytest.raises(ValueError):
        api.plan(vault, **(args | dict(replace_id=a)))
    assert api.save(vault, confirm=preview["preview_id"], **args) == task
    assert not api.Watcher(vault).check_draft(source("red"))["matches"]
    with pytest.raises(ValueError):
        old.check_draft(source("red"))
    assert len(api.inventory(vault)["reminders"]) == 1
    with pytest.raises(ValueError):
        api.save(vault, confirm=preview["preview_id"], **args)
    with pytest.raises(ValueError):
        api.finish(vault, task, revision=preview["revision"])
    with pytest.raises(ValueError):
        add(vault, [a], replace_id=a)
    assert add(vault, [b], replace_id=task) == task
    vault.forget(a)
    vault.forget(c)
    assert api.Watcher(vault).check_draft(source("red"))["matches"]
    vault.forget(b)
    assert api.inventory(vault)["reminders"] == []


def test_interval_preview_includes_each_affected_reminder_once(vault):
    from aitwin.withdraw import apply_withdrawal, preview_withdrawal

    a, b = vault.add_many([source(), source("red")])
    task = add(vault, [a], avoid=[b])
    preview = preview_withdrawal(
        vault, since="2000-01-01T00:00:00Z", before="2100-01-01T00:00:00Z", use="recall"
    )
    assert preview["dependent_reminder_ids"] == [task]
    assert not preview["dependent_comparison_ids"]
    receipt = apply_withdrawal(vault, preview)
    assert receipt["removed_reminder_ids"] == [task]
    assert not receipt["removed_comparison_ids"]
    assert api.inventory(vault)["reminders"] == []


def test_only_linked_records_and_chosen_sources_are_loaded(vault, monkeypatch):
    a, b, *_ = vault.add_many(
        [source(), source("red"), *[observation("Unrelated entry") for _ in range(128)]]
    )
    tasks = [add(vault, [a], avoid=[b]) for _ in range(3)]
    read_ids = []
    read = vault._read

    def observed(*args):
        row = read(*args)
        read_ids.append(row["id"])
        return row

    monkeypatch.setattr(vault, "_read", observed)
    watch = api.Watcher(vault)
    assert sorted(read_ids) == sorted([*tasks, a, b])
    for _ in range(5):
        assert len(watch.check_draft(source())["matches"]) == 3
    assert len(read_ids) == 5


def test_rehearsal_explains_no_match_without_echoing_private_contents(vault):
    a, b = vault.add_many([source(), source("red")])
    task = add(vault, [a], avoid=[b])
    revision = vault.revision()
    for cue, label in [
        (SensoryCue(image=visual()), "missing_channel"),
        (SensoryCue(image=visual(), audio=OTHER), "below_threshold"),
        (SensoryCue(image=visual(), audio=ENV), "matched"),
    ]:
        trace = api.explain(vault, task, cue)
        assert trace["reason"] == label
        assert trace["revision"] == revision
        assert trace["would_alert"] == bool(api.check(vault, cue)["matches"])
        assert SECRET not in str(trace) and "studio" not in str(trace)
        assert trace["sources"][0]["id"] == a
        assert trace["sources"][1]["role"] == "exception"
    assert vault.revision() == revision
    same = vault.add(source())
    item = add(vault, [a], avoid=[same])
    trace = api.explain(vault, item, SensoryCue(image=visual(), audio=ENV))
    assert trace["reason"] == "competing_example" and not trace["would_alert"]
    assert trace["best_target"] == a and trace["best_exception"] == same
    assert trace["sources"][0]["channels"]["audio"]["passed"] is True
    with pytest.raises(ValueError):
        api.explain(vault, a, SensoryCue(audio=ENV))


def test_cli_redaction_and_private_explanation(tmp_path, monkeypatch, capsys):
    import io
    import json
    import sys

    from aitwin import cli

    db = tmp_path / "vault"
    with Vault.create(db, "disposable") as v:
        a = v.add(source())
    path = tmp_path / "image.png"
    with Image.new("RGB", (12, 12), "green") as im:
        im.save(path)

    def command(*args, task=False):
        monkeypatch.setattr(
            sys, "stdin", io.StringIO("disposable\n" + (SECRET + "\n" if task else ""))
        )
        assert cli.main(["--vault", str(db), "--password-stdin", *args]) == 0
        return json.loads(capsys.readouterr().out)

    opts = ["remind", "set", "--target", a, "--text-stdin", "--mode", "image"]
    preview = command(*opts, task=True)
    task = command(*opts, "--confirm", preview["preview_id"], task=True)["id"]
    assert SECRET not in str(command("list"))
    assert SECRET in str(command("remind", "list"))
    report = command("remind", "explain", task, "--image", str(path))
    assert report["would_alert"] and report["reason"] == "matched"
    assert SECRET not in str(report) and str(path) not in str(report)
