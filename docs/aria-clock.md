# Assign measured wall times to Aria recordings

Aria RGB and microphone samples share a device clock. A UTC study cutoff also needs a mapping from that clock to wall time. An arrival time at the host includes transport and processing delay. An SDK latency estimate does not supply an error bound for UTC cutoff decisions. [Aria Gen 2 clock domains](https://facebookresearch.github.io/projectaria_tools/gen2/research-tools/dataset/pilot/tutorials/multi_sequences_timestamp_alignment) · [Client SDK time synchronization](https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/client-sdk/api#timesyncref)

## Measure reference events

Record at least two reference events on an independent wall clock. Locate each event on the recording's RGB or audio timeline. Enter its offset in nanoseconds from the first RGB frame of this VRS. Give the earliest and latest UTC times consistent with each measurement. Include uncertainty from the reference clock and from assigning the event to an Aria sample. The events must enclose the whole span you want to use, including the final microphone sample.

Specify a conservative bound on the rate error between the reference events in parts per million. Check it against independent observations under the intended conditions. Keep the clock source, drift bound, verification observations and measurement method with the study protocol. The fit rejects incompatible intervals and never extrapolates. The resulting uncertainty is conditional on the supplied intervals and drift bound.

This synthetic example gives a 20-microsecond interval for each reference event. The reader accepts timezone offsets and up to six fractional digits.

```json
[
  {"offset_ns": 0, "earliest": "2026-01-02T09:00:00Z", "latest": "2026-01-02T09:00:00.000020Z"},
  {"offset_ns": 10000000000, "earliest": "2026-01-02T09:00:10Z", "latest": "2026-01-02T09:00:10.000020Z"}
]
```

```sh
uv run --locked aitwin aria-clock fit recording.vrs --anchors reference-events.json --max-drift-ppm 30 --output alignment.json
```

Keep the alignment with the participant's study materials. It contains the recording fingerprint and the measured intervals. A byte-identical rename retains its fingerprint. Fitting uses the recording bytes and timing values and does not decode media.

## Apply the alignment to reviewed observations

Use the alignment at initial import or native replay. Review and approve each observation as usual. The owner can clear descriptive features while retaining the capture span and time uncertainty.

```sh
uv run --no-sync aitwin --vault owner.vault aria recording.vrs --clock-alignment alignment.json --interval-seconds 2 --max-frames 1 --use recall
uv run --no-sync aitwin --vault owner.vault session --aria-replay recording.vrs --aria-clock-alignment alignment.json --mode paired --duration-seconds 2 --interval-seconds 2 --clip-seconds 1 --aria-rate 48000 --aria-channel 0 --use recall
```

For an already approved VRS observation, preview the resulting capture span, its uncertainty, and the comparisons affected by retiming. Confirm the exact preview to apply it. The observation keeps its description, permissions and source identity. Retiming invalidates its dependent comparisons. A manual change with `edit --at` records an owner-edited time and clears the calibrated bound.

```sh
uv run --locked aitwin --vault owner.vault aria-clock apply OBSERVATION_ID --alignment alignment.json
uv run --locked aitwin --vault owner.vault aria-clock apply OBSERVATION_ID --alignment alignment.json --confirm PREVIEW_TOKEN
```

A bounded query requires the earliest plausible start to satisfy `--since` and the latest plausible end to satisfy `--before`. For interval withdrawal, a range that may cross a boundary appears under uncertain and requires explicit inclusion. Unbounded owner recall can use live captures with unmeasured wall times. [Field stop-rig procedure](aria-stop-rig.md)
