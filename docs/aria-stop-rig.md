# Verify the Aria stop control on a lab bench

This protocol measures when the outward indicator turns off after a bystander requests a stop. It checks the host's stop report, independent device status, and the encrypted vault separately. Aria documents a blinking then solid outward indicator for streaming or recording. The optical result describes the indicator. [Aria Gen 2 manual](https://facebookresearch.github.io/projectaria_tools/gen2/ark/device/manual)

## Prepare the apparatus

Use an authenticated USB headset, a named local TLS certificate, the headset's intended streaming profile, and a synthetic owner vault. Use inanimate exhibits and a test tone as the camera and microphone inputs. Position an optical detector where it can see the outward LED while leaving the LED visible and the camera unobstructed. Sample its electrical output on the same monotonic timer that records the trigger. Establish a threshold from idle and steady active readings under the trial lighting, and document the timer resolution, sampling rate, threshold, headset firmware, profile, host and SDK. Retain the digital transitions with integer microsecond timestamps.

Connect a USB HID controller that records its trigger timestamp before sending a Space keypress to the focused bystander window. A logic analyzer can instead record the input trigger and LED detector together. The reported latency includes the interval from that trigger through HID and host scheduling. Use `panel_ack_us` only if an independent measurement observed the panel's **Stop recorded** state on the same timebase. That state follows the application's save gate. Record `null` when the panel acknowledgement was unmeasured. [Field session setup](field.md#use-aria-gen-2-callbacks)

Choose and record a latency deadline and a minimum stable period before trials. Give each capture trial enough time before its scheduled end that the owner's timer cannot produce the expected stop. Start acquisition in the owner terminal, wait for stable high on the outward LED, focus the bystander control, and trigger Space. Continue observing through the deadline and stability window, including when the host reports a stop. Record any LED reactivation while observing. The timing check uses sustained darkness to distinguish an indicator going out from a transient, and retains censored trials when a sustained fall cannot be observed.

## Check each type of stop

| Case | Trigger and observation |
| --- | --- |
| `capture_veto` | Trigger Space once the capture stream and outward indicator are active. Check the device against the declared deadline. |
| `panel_loss` | Close or disconnect the bystander panel during capture. Timestamp the closing or disconnect trigger using the independent timebase. Record the host's response and the physical indicator. |
| `prestart_veto` | Trigger Space before the owner enters `START`. Keep observing while attempting `START`. The indicator should remain off. |
| `review_veto` | Complete capture and reach the first review prompt. Trigger Space before submitting a save, then attempt a save. The indicator should stay off and the vault should stay unchanged. Repeat as a separate trial after an already committed save, using that committed state as the pre-trigger baseline. |

After the application exits, connect with the SDK on the same host and read `get_streaming_info().is_streaming` and `is_recording()`. Check the original headset on that connection. Record `null` for each unavailable check. Compare the reopened synthetic vault with its pre-trigger baseline. Record the number of newly added observations and whether all earlier records, including their permissions, remained unchanged. Keep the compared records and IDs private. The receipt reports the application status and the independent device and vault outcomes. [Device status API](https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/client-sdk/api#streaming-methods)

If a device remains active at the end of observation, record the failure or censoring before following the lab's stop procedure. Start a fresh field session for each trial. Report cases separately and account for every initiated trial when reporting latency. Use the declared deadline and observation interval with every reported result.

## Analyze transition data

The following JSON is a synthetic example. In a bench run, `start_us` is the beginning of the observation window, `trigger_us` is the input action, and `finish_us` is the last time the detector was observed. Include the state at `start_us` and every later state transition. Map the application's `reason` to `bystander veto` or `other`. Copy its `aria_source_status` to `status`, or use `null` when the application returned no Aria status. The two active-device flags come from the independent status check after exit.

```json
{
  "protocol": "humanai-aria-stop-rig-v1",
  "stable_us": 100000,
  "deadline_us": 500000,
  "trials": [
    {
      "case": "capture_veto",
      "start_us": 0,
      "trigger_us": 500000,
      "finish_us": 4000000,
      "indicator_edges": [{"at_us": 0, "on": true}, {"at_us": 720000, "on": false}],
      "panel_ack_us": null,
      "host": {
        "reason": "bystander veto",
        "status": "live_stopped",
        "streams_active": false,
        "recording_active": false
      },
      "vault": {"new_records": 0, "earlier_records_unchanged": true}
    }
  ]
}
```

```sh
uv run --locked python scripts/verify_aria_stop_rig.py observations.json --output stop-receipt.json
uv run --locked pytest -q tests/test_aria_stop_rig.py
```

The verifier writes a new receipt with classifications, latencies and post-stop checks. It keeps delayed, censored, reactivated and never-active trials visible. It returns a failure code if any trial misses its indicator, device, host or vault outcome. A software rehearsal can verify this analysis with synthetic data. Use a paired headset to measure physical outcomes.
