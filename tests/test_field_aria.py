"""Exercise device-time field scheduling, durable approval and confirmed shutdown."""

import argparse
import io
import json
import threading
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from aitwin import aria, cli, episodes, field, field_aria, history
from aitwin.vault import Vault

_FRAME = 9_000_000_000
_ANCHOR = datetime(2026, 1, 2, 9, tzinfo=UTC)


def _paired(offset):
    rgb_ns = _FRAME + offset
    return SimpleNamespace(
        rgb=np.zeros((16, 16, 3), dtype=np.uint8),
        pcm16=np.full(2400, 3200, dtype="<i2").tobytes(),
        rgb_ns=rgb_ns,
        audio_first_ns=rgb_ns + 50_000,
        audio_last_ns=rgb_ns + 149_987_500,
    )


class _Buffer:
    def __init__(self, *pairs):
        self.pairs = iter(pairs)

    def first_rgb(self, stop, deadline, *, finished):
        return _FRAME, _ANCHOR

    def sample(self, stop, deadline, *, not_before, finished):
        return next(self.pairs, None)


def test_reaction_windows_follow_live_host_receipts_and_skip_replay(tmp_path, monkeypatch):
    host_s = 100.0
    monkeypatch.setattr(field_aria.time, "perf_counter", lambda: host_s)
    first, second = _paired(0), _paired(200_000_000)
    first.rgb_received_host_s, second.rgb_received_host_s = 100.025, 100.24
    stream = SimpleNamespace(first_rgb_ns=_FRAME, finished=lambda: True)

    def run(source, second_completion=100.37):
        nonlocal host_s
        host_s = 100.0
        buffer = _Buffer(first, second)
        buffer.first_rgb_host_s = 100.02
        sample = buffer.sample
        completions = iter((100.17, second_completion, 100.58))

        def consume(*args, **kwargs):
            nonlocal host_s
            host_s = next(completions)
            return sample(*args, **kwargs)

        buffer.sample = consume
        plan = field.SessionPlan("paired", 0.6, 0.2, 0.15, aria=source)
        events = []
        field_aria._consume(plan, events.append, threading.Event(), stream, buffer)
        return [event[2] for event in events if event[0] in {"draft", "slot"}]

    live = field_aria.AriaSource(serial="fixture", rate=16000)
    live_timing = run(live)
    assert [row["_reaction_window"] for row in live_timing if row["status"] == "completed"] == [
        pytest.approx((100.025, 100.22)),
        pytest.approx((100.24, 100.42)),
    ]
    assert any(row["status"] == "missed" and "_reaction_window" not in row for row in live_timing)
    late_pair = [
        row for row in run(live, second_completion=100.45) if row["status"] == "completed"
    ]
    assert len(late_pair) == 2 and "_reaction_window" not in late_pair[1]
    replay = field_aria.AriaSource(replay=tmp_path / "synthetic.vrs", rate=16000, anchor=_ANCHOR)
    assert all("_reaction_window" not in row for row in run(replay))


def _inputs(*flags):
    parser = argparse.ArgumentParser()
    field.add_arguments(parser)
    return parser.parse_args(
        (
            "--mode",
            "paired",
            "--duration-seconds",
            ".2",
            "--interval-seconds",
            ".2",
            "--clip-seconds",
            ".15",
            *flags,
        )
    )


def _clocked_replay(tmp_path, *, end_ms=1000):
    replay = tmp_path / "calibrated.vrs"
    replay.write_bytes(b"fixture bound to its measured clock")
    clock = tmp_path / "calibrated.clock.json"
    anchors = []
    for offset_ms in (0, end_ms):
        earliest = _ANCHOR + timedelta(milliseconds=offset_ms)
        anchors.append(
            {
                "offset_ns": offset_ms * 1_000_000,
                "earliest": earliest.isoformat(),
                "latest": (earliest + timedelta(microseconds=20)).isoformat(),
            }
        )
    clock.write_text(
        json.dumps(
            {
                "version": 1,
                "recording_fingerprint": aria._source_identity(replay)[0].hex(),
                "max_drift_ppm": 0,
                "anchors": anchors,
            }
        ),
        encoding="utf-8",
    )
    source = field_aria.source_from_args(
        _inputs(
            "--aria-replay",
            str(replay),
            "--aria-clock-alignment",
            str(clock),
            "--aria-rate",
            "16000",
        )
    )
    return replay, source


def test_field_replay_schedule_preserves_device_time_and_original_approval(tmp_path):
    replay = tmp_path / "recording.vrs"
    replay.write_bytes(b"opaque replay fixture")
    args = _inputs(
        "--aria-replay",
        str(replay),
        "--aria-first-frame-at",
        _ANCHOR.isoformat(),
        "--aria-rate",
        "16000",
    )
    source = field_aria.source_from_args(args)
    plan = field.SessionPlan("paired", 0.8, 0.2, 0.15, aria=source)
    stream = SimpleNamespace(first_rgb_ns=_FRAME, finished=lambda: True)
    seen = []
    result = field_aria._consume(
        plan, seen.append, threading.Event(), stream, _Buffer(_paired(3), _paired(400_123_001))
    )
    assert result == "Aria source ended before a complete pair"
    assert [item[1] for item in seen if item[0] == "draft"] == [0, 2]
    slots = field._capture_report(plan.offsets())["slots"]
    for role, index, timing, *_ in seen[1:]:
        slots[index].update(timing)
    _, _, _, first = next(item for item in seen if item[0] == "draft")
    assert first["features"]["rgb_offset_ns"] == 3
    assert first["features"]["audio_last_offset_ns"] == 149_987_503

    with Vault.create(tmp_path / "owner.vault", "pass") as vault:
        identity = field_aria.prepare_replay(source, vault)
        old, created = aria._save_capture_span(
            vault, replay, *identity, {**first, "uses": ["recall"]}, 3, 149_987_503
        )
        report = {"slots": slots}
        save = field_aria.review_options(source, vault, report, identity)["save"]
        assert created and save({**first, "uses": ["create"]}, first) == old
        assert vault.get(old)["uses"] == ["recall"]
        current = vault.revision()
        replay.write_bytes(b"mutated fixture")
        with pytest.raises(ValueError, match="changed during review"):
            save(first, first)
        assert vault.revision() == current


def test_field_replay_with_protected_microphone_tail_skips_only_that_slot(tmp_path, monkeypatch):
    replay, source = _clocked_replay(tmp_path)
    plan = field.SessionPlan("paired", 0.6, 0.2, 0.15, aria=source)
    observed = []
    encode_pair = field_aria._encode_pair

    def ensure_safe(plan, pair, occurred_at, first_ns):
        observed.append(pair.rgb_ns - first_ns)
        return encode_pair(plan, pair, occurred_at, first_ns)

    monkeypatch.setattr(field_aria, "_encode_pair", ensure_safe)
    answers = iter(("START", "s"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    def collect(selected, **_options):
        assert selected.aria.replay_blocks == ((149_987_500, 149_987_500),)
        report = field._capture_report(selected.offsets())
        report["aria_source_status"] = "replay_stopped"
        drafts = []

        def receive(event):
            if event[0] == "ready":
                return
            _, slot, timing, *data = event
            report["slots"][slot].update(timing)
            drafts.extend(data)

        field_aria._consume(
            selected,
            receive,
            threading.Event(),
            SimpleNamespace(first_rgb_ns=_FRAME, finished=lambda: True),
            _Buffer(_paired(0), _paired(200_000_000), _paired(400_000_000)),
        )
        report["completed"] = len(drafts)
        return drafts, report

    monkeypatch.setattr(field, "collect", collect)
    with Vault.create(tmp_path / "owner.vault", "pass") as vault:
        identity = field_aria.prepare_replay(source, vault)
        tail = 149_987_500
        original, created = aria._save_capture_span(
            vault, replay, *identity, {"description": "A tail"}, tail, tail
        )
        assert created
        vault.withdraw([original], revision=vault.revision(), block_replay=True)
        report = field._run_session(_inputs("--episodes", "--use", "recall"), vault, plan, 3)
        (safe,) = report["saved_ids"]
        assert observed == [200_000_000, 400_000_000]
        assert report["slots"][0]["status"] == "replay_blocked"
        assert report["replay_blocked"] == 1 and report["slot_ids"] == {1: safe, 2: safe}
        assert [record["id"] for record in vault.records()] == [safe]


def test_field_replay_protection_during_capture_guards_pending_private_output(
    tmp_path, monkeypatch, capsys
):
    replay, source = _clocked_replay(tmp_path)
    plan = field.SessionPlan("paired", 0.2, 0.2, 0.15, aria=source)
    path = tmp_path / "owner.vault"

    def concurrent_protection(_selected, **_options):
        with Vault.open(path, "pass") as other:
            other.withdraw([original], revision=other.revision(), block_replay=True)
        return [], {"slots": [], "aria_source_status": "replay_stopped", "private": "SENSITIVE"}

    monkeypatch.setattr("builtins.input", lambda _: "START")
    monkeypatch.setattr(field, "collect", concurrent_protection)
    with Vault.create(path, "pass") as vault:
        identity = field_aria.prepare_replay(source, vault)
        original, created = aria._save_capture_span(
            vault, replay, *identity, {"description": "Prior audio"}, 1, 3
        )
        assert created
        with pytest.raises(ValueError, match="Replay blocks.*changed"):
            field._run_session(_inputs(), vault, plan, 1)
        assert vault.records() == []
    assert "SENSITIVE" not in capsys.readouterr().out


def test_grouped_coverage_includes_final_clip_after_features_cleared(tmp_path, monkeypatch):
    source = field_aria.AriaSource(serial="device", rate=16000)
    plan = field.SessionPlan("paired", 0.4, 0.2, 0.15, aria=source)
    seen = []
    field_aria._consume(
        plan,
        seen.append,
        threading.Event(),
        SimpleNamespace(finished=lambda: False),
        _Buffer(_paired(0), _paired(200_000_000)),
    )
    slots = [item[2] for item in seen if item[0] == "draft"]
    drafts = [item[3] for item in seen if item[0] == "draft"]
    vault_path = tmp_path / "owner.vault"
    answers = iter(("c", "s"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    with Vault.create(vault_path, "pass") as vault:
        approved = episodes.review(
            drafts,
            vault,
            default_uses=("recall",),
            **field_aria.review_options(source, vault, {"slots": slots}, None),
        )
        (uid,) = approved["saved_ids"]
        assert approved["slot_ids"] == {0: uid, 1: uid}
    monkeypatch.setattr("sys.stdin", io.StringIO("pass\n"))
    assert (
        cli.main(
            ["--vault", str(vault_path), "--password-stdin", "edit", uid, "--clear-features"]
        )
        == 0
    )
    with Vault.open(vault_path, "pass") as vault:
        durable = vault.get(uid)
        assert durable["features"] == {
            "aria_coverage_us": 349_988,
            "aria_wall_time_basis": "first_rgb_host_receipt",
        }
        targets, uncertain = history.withdrawal_scope(
            [durable],
            since="2026-01-02T09:00:00.300Z",
            before="2026-01-02T09:00:00.350Z",
            use="recall",
        )
        assert targets == [] and [match["id"] for match in uncertain] == [uid]
        assert uncertain[0]["last_sample_at"] == "2026-01-02T09:00:00.349988+00:00"


def test_calibrated_callback_group_keeps_full_audio_span(tmp_path, monkeypatch, capsys):
    _, source = _clocked_replay(tmp_path)
    plan = field.SessionPlan("paired", 0.4, 0.2, 0.15, aria=source)
    stream = SimpleNamespace(first_rgb_ns=_FRAME, finished=lambda: True)
    seen = []
    assert (
        field_aria._consume(
            plan,
            seen.append,
            threading.Event(),
            stream,
            _Buffer(_paired(0), _paired(200_000_000)),
        )
        == "finished schedule"
    )
    slots = [item[2] for item in seen if item[0] == "draft"]
    drafts = [item[3] for item in seen if item[0] == "draft"]
    assert [row["occurred_at"] for row in drafts] == [
        "2026-01-02T09:00:00.000010+00:00",
        "2026-01-02T09:00:00.200010+00:00",
    ]
    answers = iter(("START", "c", "s"))
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(
        field,
        "collect",
        lambda *_args, **_options: (
            drafts,
            {"slots": slots, "aria_source_status": "replay_stopped"},
        ),
    )
    with Vault.create(tmp_path / "owner.vault", "pass") as vault:
        approved = field._run_session(_inputs("--episodes", "--use", "recall"), vault, plan, 2)
        (uid,) = approved["saved_ids"]
        assert approved["slot_ids"] == {0: uid, 1: uid}
        record = vault.get(uid)
    assert record["occurred_at"] == "2026-01-02T09:00:00.000010+00:00"
    assert record["features"] == {
        "aria_wall_time_basis": "calibrated_device_anchor",
        "aria_wall_time_uncertainty_us": 11,
        "aria_coverage_us": 349_988,
    }
    displayed = capsys.readouterr().out
    for name, value in record["features"].items():
        assert displayed.count(f'"{name}": {json.dumps(value)}') == 2
    assert (
        displayed.count("Calibrated UTC capture end 2026-01-02T09:00:00.349998+00:00 ±11 µs") == 2
    )


def test_calibrated_callback_rejects_audio_tail_outside_anchors(tmp_path):
    _, source = _clocked_replay(tmp_path, end_ms=100)
    plan = field.SessionPlan("paired", 0.2, 0.2, 0.15, aria=source)
    stream = SimpleNamespace(first_rgb_ns=_FRAME, finished=lambda: True)
    seen = []
    result = field_aria._consume(
        plan, seen.append, threading.Event(), stream, _Buffer(_paired(0))
    )
    assert "bracket the full capture span" in result
    assert seen[-1] == ("slot", 0, {"status": "missed", "reason": result})
    assert all(event[0] != "draft" for event in seen)


def test_calibrated_callback_rejects_changed_recording_before_review(tmp_path, monkeypatch):
    replay, source = _clocked_replay(tmp_path)
    plan = field.SessionPlan("paired", 0.2, 0.2, 0.15, aria=source)

    def replace_recording(plan, **_options):
        assert plan.aria.replay_stamp == aria._source_identity(replay)[1]
        replay.write_bytes(b"changed during replay")
        return [], {"aria_source_status": "replay_stopped"}

    monkeypatch.setattr("builtins.input", lambda _: "START")
    monkeypatch.setattr(field, "collect", replace_recording)
    monkeypatch.setattr(
        field, "review", lambda *_args, **_kw: pytest.fail("Reviewed changed capture")
    )
    with Vault.create(tmp_path / "owner.vault", "pass") as vault:
        with pytest.raises(ValueError, match="changed during review"):
            field._run_session(None, vault, plan, 1)
        with pytest.raises(ValueError, match="different Aria recording"):
            field_aria.prepare_replay(source, vault)
        assert vault.records() == []


def _unconfirmed_worker(plan, sender, stop):
    sender.send(("aria_status", "live_starting"))
    sender.send(("aria_status", "live_started"))
    sender.send(("ready", time.perf_counter()))
    sender.send(
        ("draft", 0, {"status": "completed", "rgb_offset_ns": 5}, {"description": "Unsaved data"})
    )
    sender.send(("end", "worker could not verify device state"))
    sender.close()


def test_live_stop_uncertainty_retracts_pending_drafts():
    plan = field.SessionPlan(
        "paired", 0.2, 0.2, 0.15, aria=field_aria.AriaSource(serial="device")
    )
    drafts, report = field.collect(plan, worker=_unconfirmed_worker)
    assert drafts == []
    assert report["slots"][0]["status"] == "retracted"
    assert "rgb_offset_ns" not in report["slots"][0]
    assert report["aria_source_status"] == "live_stop_unconfirmed"


def test_unconfirmed_stop_skips_review(monkeypatch):
    plan = field.SessionPlan(
        "paired", 0.2, 0.2, 0.15, aria=field_aria.AriaSource(serial="device")
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: "START")
    monkeypatch.setattr(
        field,
        "collect",
        lambda *_args, **_kw: ([], {"aria_source_status": "live_stop_unconfirmed"}),
    )

    def do_not_review(*_args, **_kwargs):
        pytest.fail("The session entered review before confirming hardware stopped.")

    monkeypatch.setattr(field, "review", do_not_review)
    report = field._run_session(None, None, plan, 1)
    assert report["quit"] and report["saved_ids"] == []


@pytest.mark.parametrize(
    "flags",
    [
        ("--aria-cert-name", "existing"),
        ("--aria-serial", "device", "--aria-rate", "16000"),
        (
            "--aria-serial",
            "device",
            "--aria-profile",
            "RGB-mic",
            "--aria-cert-name",
            "cert",
            "--aria-rate",
            "16000",
            "--aria-first-frame-at",
            "2026-01-02T09:00:00Z",
        ),
        ("--aria-replay", "absent.vrs", "--aria-rate", "16000"),
    ],
)
def test_invalid_capture_configuration_stops_before_connect(flags):
    with pytest.raises(ValueError):
        field_aria.source_from_args(_inputs(*flags))
