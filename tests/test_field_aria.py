"""Exercise device-time field scheduling, durable approval and confirmed shutdown."""

import argparse
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from aitwin import aria, field, field_aria, history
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
        save = field_aria.approval(source, vault, report, identity)
        assert created and save({**first, "uses": ["create"]}, first) == old
        assert vault.get(old)["uses"] == ["recall"]
        current = vault.revision()
        replay.write_bytes(b"mutated fixture")
        with pytest.raises(ValueError, match="changed during review"):
            save(first, first)
        assert vault.revision() == current


def test_grouped_coverage_includes_final_clip_after_features_cleared(tmp_path):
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
    first = next(item[3] for item in seen if item[0] == "draft")
    original = {**first, "features": {"episode": {"first_slot": 0, "last_slot": 1}}}
    with Vault.create(tmp_path / "owner.vault", "pass") as vault:
        uid = field_aria.approval(source, vault, {"slots": slots}, None)(
            {**first, "features": {}, "uses": ["recall"]}, original
        )
        durable = vault.get(uid)
        assert durable["features"] == {"aria_coverage_us": 349_988}
        targets, uncertain = history.withdrawal_scope(
            [durable],
            since="2026-01-02T09:00:00.300Z",
            before="2026-01-02T09:00:00.350Z",
            use="recall",
        )
        assert [match["id"] for match in targets] == [uid] and uncertain == []


def _unconfirmed_worker(plan, sender, stop):
    sender.send(("aria_status", "live_starting"))
    sender.send(("aria_status", "live_started"))
    sender.send(("ready", time.perf_counter()))
    sender.send(("draft", 0, {"status": "completed"}, {"description": "Unsaved data"}))
    sender.send(("end", "worker could not verify device state"))
    sender.close()


def test_live_stop_uncertainty_retracts_pending_drafts():
    plan = field.SessionPlan(
        "paired", 0.2, 0.2, 0.15, aria=field_aria.AriaSource(serial="device")
    )
    drafts, report = field.collect(plan, worker=_unconfirmed_worker)
    assert drafts == []
    assert report["slots"][0]["status"] == "retracted"
    assert report["aria_source_status"] == "live_stop_unconfirmed"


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
