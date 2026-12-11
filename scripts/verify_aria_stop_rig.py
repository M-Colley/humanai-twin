"""Check a synthetic Aria bench session using independent indicator transitions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from aitwin.images import write_new

_PROTOCOL = "humanai-aria-stop-rig-v1"
_ACTIVE = {"capture_veto", "panel_loss"}
_IDLE = {"prestart_veto", "review_veto"}
_HOST_STATUS = (None, "live_not_started", "live_stopped", "live_stop_unconfirmed")


def _object(value, fields, label):
    if not isinstance(value, dict) or value.keys() != set(fields.split()):
        raise ValueError(f"Supply the documented fields for {label}.")
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Supply an integer of at least {minimum} for {label}.")
    return value


def _indicator(edges, trigger, end, stable, deadline, active_trial):
    if not active_trial:
        state = "unexpected_activity" if any(on for _, on in edges) else "idle"
        return {"indicator": state}

    active_since, active = next(edge for edge in reversed(edges) if edge[0] < trigger)
    if not active or trigger - active_since < stable:
        return {"indicator": "no_stable_activity"}

    falls = (
        (stamp, next_stamp)
        for (stamp, on), (next_stamp, _) in zip(edges, edges[1:])
        if stamp >= trigger and not on
    )
    if any(next_stamp - stamp >= stable for stamp, next_stamp in falls):
        return {"indicator": "returned_to_active"}

    last_stamp, last_on = edges[-1]
    if last_on or end - last_stamp < stable:
        # A later observation could still validate a fall from this last incomplete window.
        censor = end if last_on else end - stable
        return {"indicator": "censored", "censored_after_us": max(0, censor - trigger)}

    latency = last_stamp - trigger
    return {
        "indicator": "on_time" if latency <= deadline else "late",
        "indicator_off_latency_us": latency,
    }


def _trial(value, stable, deadline):
    trial = _object(
        value,
        "case start_us trigger_us finish_us indicator_edges panel_ack_us host vault",
        "a trial",
    )
    case = trial["case"]
    if case not in (*_ACTIVE, *_IDLE):
        raise ValueError("Choose capture_veto, panel_loss, prestart_veto or review_veto.")

    start, trigger, finish = (
        _integer(trial[name], name) for name in ("start_us", "trigger_us", "finish_us")
    )
    if not start < trigger < finish:
        raise ValueError(
            "Times must share one clock and increase from start to trigger to finish."
        )
    ack = trial["panel_ack_us"]
    if ack is not None and not trigger <= _integer(ack, "panel_ack_us") <= finish:
        raise ValueError("The panel acknowledgement must be inside the post-trigger observation.")

    edges = []
    edge_rows = trial["indicator_edges"]
    if not isinstance(edge_rows, list) or not edge_rows:
        raise ValueError(
            "Supply the indicator state at the start and every transition thereafter."
        )
    for row in edge_rows:
        edge = _object(row, "at_us on", "an indicator transition")
        stamp, on = _integer(edge["at_us"], "at_us"), edge["on"]
        if type(on) is not bool or stamp > finish:
            raise ValueError("Each indicator transition must contain an observed Boolean state.")
        if not edges and stamp != start:
            raise ValueError("The first indicator state must be observed at start_us.")
        if edges and (stamp <= edges[-1][0] or on is edges[-1][1]):
            raise ValueError("Indicator transitions must alternate and have increasing times.")
        edges.append((stamp, on))

    host = _object(trial["host"], "reason status streams_active recording_active", "host checks")
    if host["reason"] not in ("bystander veto", "other") or host["status"] not in _HOST_STATUS:
        raise ValueError("Record the documented host reason and Aria status categories.")
    device_checks = (host["streams_active"], host["recording_active"])
    if any(flag is not None and type(flag) is not bool for flag in device_checks):
        raise ValueError("Record the independent status checks as true, false or null.")

    vault = _object(trial["vault"], "new_records earlier_records_unchanged", "vault checks")
    added = _integer(vault["new_records"], "new_records")
    unchanged = vault["earlier_records_unchanged"]
    if type(unchanged) is not bool:
        raise ValueError("Record whether earlier records and their permissions stayed unchanged.")

    indicator = _indicator(edges, trigger, finish, stable, deadline, case in _ACTIVE)
    result = {
        "case": case,
        **indicator,
        "panel_ack_latency_us": None if ack is None else ack - trigger,
        "host_veto": host["reason"] == "bystander veto",
        "host_aria_status": host["status"],
        "device_idle_after_exit": None
        if None in device_checks and True not in device_checks
        else all(flag is False for flag in device_checks),
        "new_records": added,
        "earlier_records_unchanged": unchanged,
    }
    expected_host = (None, "live_not_started") if case == "prestart_veto" else ("live_stopped",)
    expected_indicator = "on_time" if case in _ACTIVE else "idle"
    result["passed"] = (
        indicator["indicator"] == expected_indicator
        and result["host_veto"]
        and host["status"] in expected_host
        and result["device_idle_after_exit"] is True
        and added == 0
        and unchanged
    )
    return result


def analyze(probe):
    observed = _object(probe, "protocol stable_us deadline_us trials", "the rig input")
    if observed["protocol"] != _PROTOCOL:
        raise ValueError("Choose the versioned Aria stop rig format.")
    stable = _integer(observed["stable_us"], "stable_us", minimum=1)
    deadline = _integer(observed["deadline_us"], "deadline_us", minimum=1)
    sources = observed["trials"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("Supply at least one observed trial.")
    trials = [_trial(trial, stable, deadline) for trial in sources]
    return {
        "protocol": _PROTOCOL,
        "stable_us": stable,
        "deadline_us": deadline,
        "indicator_outcomes": dict(Counter(row["indicator"] for row in trials)),
        "trials": trials,
        "passed": all(row["passed"] for row in trials),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument(
        "--output", type=Path, help="write a new metadata-only verification receipt"
    )
    args = parser.parse_args(argv)
    try:
        result = analyze(json.loads(args.observations.read_text(encoding="utf-8-sig")))
        body = json.dumps(result, indent=2) + "\n"
        if args.output is not None:
            write_new(args.output, body.encode("utf-8"))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(body, end="")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
